"""Minimal NumPy PPO trainer: tanh MLPs, bounded Gaussian policy and Adam."""
import numpy as np
import math
from pathlib import Path

LOG2PI=math.log(2*math.pi)

class MLP:
    def __init__(self,dims,rng,actor=False):
        self.dims=tuple(dims)
        self.p={}
        for i,(a,b) in enumerate(zip(dims,dims[1:])):
            scale=np.sqrt(2/(a+b)) if i<len(dims)-2 else (.035 if actor else np.sqrt(2/(a+b)))
            self.p["W"+str(i)]=(rng.standard_normal((a,b))*scale).astype(np.float32)
            self.p["b"+str(i)]=np.zeros(b,np.float32)
    def forward(self,x,cache=False):
        h=np.asarray(x,dtype=np.float32)
        hs=[h]
        for i in range(len(self.dims)-1):
            h=h@self.p[f"W{i}"]+self.p[f"b{i}"]
            if i<len(self.dims)-2:h=np.tanh(h)
            hs.append(h)
        return (h,hs) if cache else h
    def backward(self,hs,dy):
        g={}
        for i in reversed(range(len(self.dims)-1)):
            g[f"W{i}"]=hs[i].T@dy
            g[f"b{i}"]=dy.sum(axis=0)
            dy=dy@self.p[f"W{i}"].T
            if i:dy*=1-hs[i]**2
        return g
    def clone(self):
        n=MLP(self.dims,np.random.default_rng(0))
        n.p={k:v.copy() for k,v in self.p.items()}
        return n

def logprob(mu,logstd,z):
    return (-.5*(((z-mu)*np.exp(-logstd))**2+2*logstd+LOG2PI)).sum(axis=-1)

class Actor:
    def __init__(self,rng=None,dims=(6,16,16,2)):
        rng=np.random.default_rng() if rng is None else rng
        if len(dims)!=4 or dims[0] not in (6,10) or dims[-1]!=2 or min(dims)<1:
            raise ValueError("actor needs 6 or 10 inputs, two hidden layers, two outputs")
        self.net=MLP(dims,rng,actor=True)
        self.logstd=np.full(2,-.60,np.float32)
    def sample(self,x,rng):
        mu=self.net.forward(x[..., :self.net.dims[0]])
        z=mu+np.exp(self.logstd)*rng.standard_normal(mu.shape).astype(np.float32)
        return np.tanh(z),z,logprob(mu,self.logstd,z)
    def act(self,x):
        return np.tanh(self.net.forward(np.asarray(x)[..., :self.net.dims[0]]))
    def clone(self):
        a=Actor(np.random.default_rng(0),self.net.dims);a.net=self.net.clone();a.logstd=self.logstd.copy();return a
    def params(self):return {**self.net.p,"logstd":self.logstd}
    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(path.name+".tmp")
        with tmp.open("wb") as f: np.savez(f,**self.params())
        tmp.replace(path)
    @classmethod
    def from_params(cls,params):
        dims=tuple(params[k].shape[0] for k in ("W0","W1","W2"))+(2,)
        a=cls(np.random.default_rng(0),dims)
        for k,v in a.params().items():
            arr=np.asarray(params[k])
            if arr.shape!=v.shape or not np.all(np.isfinite(arr)):raise ValueError(f"bad shape/values: {k}")
            v[:]=arr
        return a
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:return cls.from_params(f)
    def widen(self,dims,rng):
        """Embed old actor exactly; new paths have zero contribution initially."""
        if any(n<o for n,o in zip(dims,self.net.dims)):
            raise ValueError("cannot shrink a pretrained actor; use matching/larger dimensions")
        a=Actor(rng,dims)
        for i in range(3):
            w=self.net.p[f"W{i}"]; b=self.net.p[f"b{i}"]
            ni,no=w.shape
            a.net.p[f"W{i}"][:, :no]=0
            a.net.p[f"W{i}"][:ni,:no]=w
            a.net.p[f"b{i}"][:no]=b
        a.logstd[:]=self.logstd
        return a

class Adam:
    def __init__(self,params,lr,maxnorm=.5):
        self.params=params;self.lr=lr;self.maxnorm=maxnorm;self.t=0
        self.m={k:np.zeros_like(v) for k,v in params.items()}
        self.v={k:np.zeros_like(v) for k,v in params.items()}
    def step(self,grad):
        norm=np.sqrt(sum(float(np.sum(g.astype(np.float64)**2)) for g in grad.values()))
        scale=min(1.,self.maxnorm/(norm+1e-8));self.t+=1
        for k,p in self.params.items():
            g=grad[k]*scale
            self.m[k]=.9*self.m[k]+.1*g
            self.v[k]=.999*self.v[k]+.001*g*g
            p-=self.lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1e-8)

def actor_loss_grad(actor,x,z,old_logp,adv,clip=.2,ent=.001):
    # Squashed Gaussian actions a=tanh(z). For fixed sampled z the
    # log-Jacobian cancels from new/old likelihood ratio.
    mu,hs=actor.net.forward(x,cache=True)
    lp=logprob(mu,actor.logstd,z)
    ratio=np.exp(np.clip(lp-old_logp,-20.,20.))
    clipped=np.clip(ratio,1-clip,1+clip)
    loss=-np.mean(np.minimum(ratio*adv,clipped*adv))-ent*np.sum(actor.logstd)
    active=((adv>=0)&(ratio<=1+clip))|((adv<0)&(ratio>=1-clip))
    weight=-(adv*ratio*active)/len(x)
    diff=z-mu; invvar=np.exp(-2*actor.logstd)
    dmu=weight[:,None]*diff*invvar
    g=actor.net.backward(hs,dmu)
    g["logstd"]=np.sum(weight[:,None]*(diff*diff*invvar-1.),axis=0)-ent
    return float(loss),g,float(np.mean(old_logp-lp)),float(np.mean(np.abs(ratio-1.)>clip))

def gae(reward,done,values,bootstrap,gamma=.99,lam=.95):
    # reward,done,values: [horizon, environments]; bootstrap final values.
    adv=np.zeros_like(reward,dtype=np.float32)
    carry=np.zeros(reward.shape[1],dtype=np.float32)
    nxt=np.asarray(bootstrap,dtype=np.float32)
    for t in reversed(range(len(reward))):
        mask=1.-done[t]
        delta=reward[t]+gamma*nxt*mask-values[t]
        carry=delta+gamma*lam*mask*carry
        adv[t]=carry;nxt=values[t]
    return adv,adv+values

class PPO:
    def __init__(self,seed=42,actor=None):
        rng=np.random.default_rng(seed)
        self.actor=actor or Actor(rng)
        self.critic=MLP([20,64,64,1],rng)
        self.aopt=Adam(self.actor.params(),3e-4)
        self.copt=Adam(self.critic.p,1e-3)
    def update(self,batch,rng,epochs=6,minibatch=128):
        x,gx,z,old,adv,ret=batch
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        stats=[]
        for epoch in range(epochs):
            idx=rng.permutation(len(x))
            for start in range(0,len(x),minibatch):
                b=idx[start:start+minibatch]
                loss,gr,kl,frac=actor_loss_grad(self.actor,x[b],z[b],old[b],adv[b])
                self.aopt.step(gr)
                np.clip(self.actor.logstd,-2.3,.3,out=self.actor.logstd)
                v,hs=self.critic.forward(gx[b],cache=True)
                error=v[:,0]-ret[b]
                cg=self.critic.backward(hs,error[:,None]/len(b))
                self.copt.step(cg)
                stats.append([loss,float(.5*np.mean(error**2)),kl,frac])
            if np.mean(np.asarray(stats)[-max(1,math.ceil(len(x)/minibatch)): ,2])>.035:
                break
        return np.mean(stats,axis=0)
