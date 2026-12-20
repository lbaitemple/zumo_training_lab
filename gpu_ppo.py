"""PyTorch implementation of PPO, with variable actor dimensions and NPZ compatibility."""
import math
import numpy as np
import torch
from torch import nn
from ppo import Actor

def mlp(sizes):
    layers=[]
    for i,(a,b) in enumerate(zip(sizes,sizes[1:])):
        layers.append(nn.Linear(a,b))
        if i<len(sizes)-2:layers.append(nn.Tanh())
    return nn.Sequential(*layers)

class TorchActor(nn.Module):
    def __init__(self,source:Actor):
        super().__init__()
        self.dims=source.net.dims
        self.net=mlp(self.dims)
        self.logstd=nn.Parameter(torch.from_numpy(source.logstd.copy()))
        with torch.no_grad():
            for i,layer in enumerate(self.linears()):
                layer.weight.copy_(torch.from_numpy(source.net.p[f"W{i}"].T))
                layer.bias.copy_(torch.from_numpy(source.net.p[f"b{i}"]))
    def linears(self):return [m for m in self.net if isinstance(m,nn.Linear)]
    def forward(self,x):return self.net(x)
    def numpy_actor(self):
        a=Actor(np.random.default_rng(0),self.dims)
        with torch.no_grad():
            for i,layer in enumerate(self.linears()):
                a.net.p[f"W{i}"][:]=layer.weight.detach().cpu().numpy().T
                a.net.p[f"b{i}"][:]=layer.bias.detach().cpu().numpy()
            a.logstd[:]=self.logstd.detach().cpu().numpy()
        return a

def logprob(mu,logstd,z):
    return (-.5*(((z-mu)*torch.exp(-logstd))**2+2*logstd+math.log(2*math.pi))).sum(dim=-1)

class GPU_PPO:
    def __init__(self,source,device,seed=42,lr=1e-4,critic_lr=3e-4,entropy=.005):
        torch.manual_seed(seed)
        self.device=torch.device(device)
        self.actor=TorchActor(source).to(self.device)
        self.critic=mlp([14+source.net.dims[0],64,64,1]).to(self.device)
        self.aopt=torch.optim.Adam(self.actor.parameters(),lr=lr)
        self.copt=torch.optim.Adam(self.critic.parameters(),lr=critic_lr)
        self.entropy=entropy
    def tensor(self,x):return torch.as_tensor(x,dtype=torch.float32,device=self.device)
    @torch.no_grad()
    def rollout(self,obs,global_obs):
        mu=self.actor(self.tensor(obs));z=mu+torch.exp(self.actor.logstd)*torch.randn_like(mu)
        lp=logprob(mu,self.actor.logstd,z)
        value=self.critic(self.tensor(global_obs)).squeeze(-1)
        return tuple(t.cpu().numpy() for t in (torch.tanh(z),z,lp,value))
    @torch.no_grad()
    def value(self,g):return self.critic(self.tensor(g)).squeeze(-1).cpu().numpy()
    def update(self,batch,epochs=6,minibatch=512):
        x,gx,z,old,adv,ret=(self.tensor(v) for v in batch)
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        stats=[]
        for _ in range(epochs):
            epoch=[]
            idx=torch.randperm(len(x),device=self.device)
            for b in idx.split(minibatch):
                mu=self.actor(x[b]);lp=logprob(mu,self.actor.logstd,z[b])
                ratio=torch.exp(torch.clamp(lp-old[b],-20,20))
                s1=ratio*adv[b];s2=ratio.clamp(.8,1.2)*adv[b]
                loss=-torch.minimum(s1,s2).mean()-self.entropy*self.actor.logstd.sum()
                self.aopt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(),.5);self.aopt.step()
                with torch.no_grad():self.actor.logstd.clamp_(-2.3,.3)
                v=self.critic(gx[b]).squeeze(-1);vl=.5*((v-ret[b])**2).mean()
                self.copt.zero_grad(set_to_none=True);vl.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(),.5);self.copt.step()
                kl=(old[b]-lp).mean().detach();frac=(torch.abs(ratio-1)>.2).float().mean().detach()
                epoch.append(torch.stack([loss.detach(),vl.detach(),kl,frac]))
            vals=torch.stack(epoch);stats.append(vals)
            if vals[:,2].mean().item()>.035:break
        return torch.cat(stats).mean(dim=0).cpu().numpy()
