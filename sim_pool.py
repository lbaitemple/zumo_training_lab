"""Spawn-safe MuJoCo CPU vector environments; no GPU context in workers."""
import multiprocessing as mp
import traceback
import numpy as np
from environment import Sumo

def _states(env,obs):
    return np.stack([env.global_observation(i,obs) for i in (0,1)])
def _worker(conn, seeds, randomize, extended, reward_version, reward_weights):
    try:
        envs=[Sumo(int(seed),randomize,extended,reward_version,reward_weights) for seed in seeds]
        while True:
            cmd,payload=conn.recv()
            if cmd=="close":break
            if cmd=="reset":
                obs=[];states=[]
                for i,e in enumerate(envs):
                    seed,easy=payload[i]
                    if seed is not None:e.rng=np.random.default_rng(seed)
                    o=e.reset(easy);obs.append(o);states.append(_states(e,o))
                conn.send(("ok",(np.array(obs),np.array(states))))
            elif cmd=="step":
                actions,easy,auto_reset=payload
                obs=[];states=[];rew=[];done=[];win=[];contact=[]
                for i,e in enumerate(envs):
                    # Evaluation may leave already-completed slots idle.
                    if actions[i] is None:
                        o=e.observations();r=np.zeros(2,np.float32);d=True;info={"winner":None,"contact":False}
                    else:
                        o,r,d,info=e.step(actions[i])
                    rew.append(r);done.append(d);win.append(-1 if info["winner"] is None else info["winner"]);contact.append(info["contact"])
                    if d and auto_reset:o=e.reset(easy)
                    obs.append(o);states.append(_states(e,o))
                conn.send(("ok",(np.array(obs),np.array(states),np.array(rew),np.array(done),np.array(win),np.array(contact))))
            else:raise ValueError(cmd)
    except EOFError:pass
    except Exception: 
        try:conn.send(("error",traceback.format_exc()))
        except Exception:pass
    finally:conn.close()

class SimPool:
    def __init__(self,n,workers,seed,randomize=True,extended=False,reward_version="v2",reward_weights=None):
        if n<1 or workers<1:raise ValueError("positive envs and workers")
        self.ctx=mp.get_context("spawn")
        self.procs=[];self.conns=[];self.slices=[]
        for indices in np.array_split(np.arange(n),min(workers,n)):
            lo=int(indices[0]);hi=int(indices[-1])+1
            parent,child=self.ctx.Pipe()
            proc=self.ctx.Process(target=_worker,args=(child,seed+indices,randomize,extended,reward_version,reward_weights),daemon=True)
            proc.start();child.close()
            self.procs.append(proc);self.conns.append(parent);self.slices.append(slice(lo,hi))
        self.n=n
    def _call(self,cmd,payloads):
        for conn,payload in zip(self.conns,payloads):conn.send((cmd,payload))
        rows=[]
        for conn in self.conns:
            try:status,result=conn.recv()
            except EOFError as exc:raise RuntimeError("simulation worker exited") from exc
            if status!="ok":raise RuntimeError(result)
            rows.append(result)
        return tuple(np.concatenate([r[k] for r in rows],axis=0) for k in range(len(rows[0])))
    def reset(self,seeds=None,easy=False):
        if seeds is None:seeds=[None]*self.n
        payload=[(seed,easy) for seed in seeds]
        return self._call("reset",[payload[s] for s in self.slices])
    def step(self,actions,easy=False,auto_reset=True):
        return self._call("step",[(actions[s],easy,auto_reset) for s in self.slices])
    def close(self):
        for c in self.conns:
            try:c.send(("close",None))
            except (OSError,EOFError):pass
        for p in self.procs:
            p.join(timeout=3)
            if p.is_alive():p.terminate();p.join()
        for c in self.conns:c.close()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
