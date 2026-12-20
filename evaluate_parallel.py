"""Parallel CPU MuJoCo held-out matches with genuine win-rate threshold."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from ppo import Actor
from environment import HORIZON,MATCH_SECONDS,DT,opponent_action
from sim_pool import SimPool
from reward_config import resolve_reward,DEFAULT_REWARD

ROOT=Path(__file__).resolve().parent

def evaluate_parallel(actor,mode,trials,seed,envs=16,workers=4,other=None,randomize=True,reward_version="v2",reward_weights=None):
    N=min(trials,envs);results=[]
    extended=max(actor.net.dims[0],other.net.dims[0] if other else 6)==10
    with SimPool(N,min(workers,N),seed,randomize,extended=extended,reward_version=reward_version,reward_weights=reward_weights) as pool:
        for first in range(0,trials,N):
            n=min(N,trials-first);ids=np.arange(first,first+N)
            obs,_=pool.reset([seed+int(j) for j in ids],easy=False)
            sides=ids%2;active=np.arange(N)<n
            rngs=[np.random.default_rng(seed+1000000+int(j)) for j in ids]
            returns=np.zeros(N);contacts=np.zeros(N,dtype=bool)
            for step in range(HORIZON):
                if not active.any():break
                motor=actor.act(obs[np.arange(N),sides])
                commands=[None]*N
                for i in np.flatnonzero(active):
                    a=np.zeros((2,2));a[sides[i]]=motor[i]
                    a[1-sides[i]]=opponent_action(mode,obs[i,1-sides[i]],rngs[i],other)
                    commands[i]=a
                obs,_,reward,done,winner,contact=pool.step(commands,auto_reset=False)
                returns[active]+=reward[np.arange(N),sides][active]
                contacts|=contact&active
                for i in np.flatnonzero(active&done):
                    outcome="draw" if winner[i]<0 else "win" if winner[i]==sides[i] else "loss"
                    results.append({"seed":int(seed+ids[i]),"side":int(sides[i]),"result":outcome,
                                    "return":float(returns[i]),"contact":bool(contacts[i]),"steps":step+1,"sim_time_seconds":(step+1)*DT})
                active&=~done
            if active.any():raise RuntimeError("match did not terminate at horizon")
    w=sum(r["result"]=="win" for r in results);l=sum(r["result"]=="loss" for r in results)
    return {"opponent":mode,"trials":trials,"wins":w,"losses":l,"draws":trials-w-l,
            "win_rate":w/trials,"mean_return":float(np.mean([r["return"] for r in results])),
            "contact_rate":float(np.mean([r["contact"] for r in results])),"match_seconds":MATCH_SECONDS,"control_dt":DT,"max_steps":HORIZON},results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--opponent",choices=["idle","random","forward","rule","policy","all"],default="random")
    p.add_argument("--opponent-checkpoint",type=Path)
    p.add_argument("--trials",type=int,default=200);p.add_argument("--seed",type=int,default=170000)
    p.add_argument("--envs",type=int,default=16);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--require-win-rate",type=float,default=None)
    p.add_argument("--out",type=Path,default=ROOT/"runs/heldout_evaluation.csv")
    p.add_argument("--no-randomization",action="store_true")
    p.add_argument("--reward",choices=("v1","v2"),default="v2")
    p.add_argument("--reward-weights",default="{}",help="JSON numeric V2 reward overrides")
    a=p.parse_args()
    if min(a.trials,a.envs,a.workers)<1 or a.seed<0:p.error("positive trials/envs/workers and nonnegative seed required")
    if a.require_win_rate is not None and not 0<=a.require_win_rate<=1:p.error("rate must be 0..1")
    if a.opponent=="policy" and not a.opponent_checkpoint:p.error("opponent checkpoint required")
    try:weights=resolve_reward(a.reward_weights)
    except (ValueError,TypeError) as e:p.error(str(e))
    if a.reward=="v1" and weights!=DEFAULT_REWARD:p.error("custom weights require reward v2")
    actor=Actor.load(a.checkpoint);other=Actor.load(a.opponent_checkpoint) if a.opponent_checkpoint else None
    modes=["idle","random","forward","rule"] if a.opponent=="all" else [a.opponent]
    rows=[];details=[]
    for i,mode in enumerate(modes):
        row,match=evaluate_parallel(actor,mode,a.trials,a.seed+max(1000,a.trials)*i,a.envs,a.workers,other,not a.no_randomization,a.reward,weights)
        rows.append(row);details.extend([{"opponent":mode,**r} for r in match]);print(row,flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    for path,data in [(a.out,rows),(a.out.with_name(a.out.stem+"_matches.csv"),details)]:
        with path.open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
    if a.require_win_rate is not None:
        met=all(r["win_rate"]>=a.require_win_rate for r in rows)
        status={"threshold":a.require_win_rate,"met":met,"seed":a.seed,"checkpoint":str(a.checkpoint),"reward":a.reward,"reward_weights":weights,"randomization":not a.no_randomization,"results":rows}
        a.out.with_suffix(".json").write_text(json.dumps(status,indent=2))
        print("TARGET MET" if met else "TARGET NOT MET — continue training or change strategy")
        if not met:raise SystemExit(2)
if __name__=="__main__":
    main()
