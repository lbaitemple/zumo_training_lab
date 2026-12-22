"""Zumo GPU V2: curriculum, expanded actor, full PPO update checkpoints."""
import argparse,csv,json,multiprocessing as mp,time,shutil
from pathlib import Path
import numpy as np
from ppo import Actor,gae
from environment import opponent_action,MATCH_SECONDS,DT,HORIZON
from sim_pool import SimPool
from evaluate_parallel import evaluate_parallel
from curriculum import STAGES,DEFAULT_STAGES,stage_at,pick,easy_reset
from reward_config import DEFAULT_REWARD,resolve_reward

ROOT=Path(__file__).resolve().parent
DEFAULTS=dict(obs=10,hidden=32,hidden_layers=None,seed=42,envs=32,workers=8,rollout=256,minibatch=512,
              epochs=6,lr=1e-4,critic_lr=3e-4,entropy=.005,phase="target",
              stage_steps=list(DEFAULT_STAGES),target_opponent="random",target_mix=.85,
              target_win_rate=.90,validation_trials=100,validation_seed=90000,
              validation_every=20,checkpoint_every=10,reward="v2",reward_weights=DEFAULT_REWARD,no_randomization=False)

def main():
    import torch
    from gpu_ppo import GPU_PPO
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cuda","cpu","mps","auto"),default="auto")
    p.add_argument("--steps",type=int,default=1000000,help="additional transitions this invocation")
    p.add_argument("--out",type=Path,default=None)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--init",type=Path,help="warm-start actor from existing NPZ")
    group.add_argument("--resume",type=Path,help="restore complete PPO training checkpoint (.pt); same config")
    for key in ("hidden","seed","envs","workers","rollout","minibatch","epochs","validation_trials","validation_seed","validation_every","checkpoint_every"):
        p.add_argument("--"+key.replace("_","-"),type=int)
    p.add_argument("--hidden-layers",type=int,nargs=2,metavar=("H1","H2"),
                   help="independent actor hidden widths (e.g. 4 4, 8 8, 16 16, 16 32); omit --init to train from scratch")
    p.add_argument("--obs",type=int,choices=(6,10))
    for key in ("lr","critic_lr","entropy","target_mix","target_win_rate"):
        p.add_argument("--"+key.replace("_","-"),type=float)
    p.add_argument("--phase",choices=("auto","target",*STAGES))
    p.add_argument("--stage-steps",type=int,nargs=4,metavar=("APPROACH","PURSUIT","PUSH","COMPETITION"))
    p.add_argument("--target-opponent",choices=("idle","random","forward","rule"))
    p.add_argument("--reward",choices=("v1","v2"))
    p.add_argument("--reward-weights",help="JSON numeric V2 reward overrides; changing reward requires --init")
    p.add_argument("--no-randomization",action="store_true",default=None)
    p.add_argument("--stop-at-target",action="store_true")
    a=p.parse_args()
    if a.hidden is not None and a.hidden_layers is not None:p.error("use either --hidden or --hidden-layers, not both")
    ck=None
    if a.resume:
        # Only tensors and primitive metadata are needed; do not unpickle arbitrary objects.
        ck=torch.load(a.resume,map_location="cpu",weights_only=True)
        if ck.get("format")!="zumo-v2-1":p.error("not a V2 training checkpoint; use --init for NPZ actors")
        if ck.get("match_seconds")!=MATCH_SECONDS or ck.get("control_dt")!=DT:p.error("checkpoint was trained for a different match duration; initialize from its .npz actor using --init and evaluate again")
    config={"match_seconds":MATCH_SECONDS,"control_dt":DT,"max_steps":HORIZON}
    for k,v in DEFAULTS.items():
        entered=getattr(a,k)
        saved=ck["config"].get(k,v) if ck else v
        if k=="reward_weights":
            try:
                saved=resolve_reward(saved)
                entered=resolve_reward(entered,saved) if entered is not None else None
            except (ValueError,TypeError) as e:p.error(str(e))
        # Target rate controls reporting/early stopping, not the PPO objective.
        if ck and k!="target_win_rate" and entered is not None and entered!=saved:p.error(f"--{k.replace('_','-')} differs from checkpoint; use --init to change training settings")
        config[k]=saved if entered is None else entered
        setattr(a,k,config[k])
    if a.reward=="v1" and a.reward_weights!=DEFAULT_REWARD:p.error("custom reward weights require reward v2")
    widths=a.hidden_layers if a.hidden_layers is not None else [a.hidden,a.hidden]
    if len(widths)!=2 or any(not isinstance(w,int) or not 1<=w<=128 for w in widths):p.error("actor hidden widths must be integers between 1 and 128")
    counts=[a.steps,a.hidden,a.envs,a.workers,a.rollout,a.minibatch,a.epochs,a.validation_trials,a.validation_every,a.checkpoint_every,*a.stage_steps]
    if min(counts)<1 or a.seed<0 or a.validation_seed<0:p.error("counts must be positive, seeds nonnegative")
    if not (0<=a.target_mix<=1 and 0<=a.target_win_rate<=1 and a.lr>0 and a.critic_lr>0 and a.entropy>=0):p.error("invalid mix/rate/learning rate/entropy")
    device="cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device
    if device=="cuda" and not torch.cuda.is_available():p.error("CUDA unavailable; install CUDA-enabled PyTorch or use --device cpu")
    if device=="mps" and not torch.backends.mps.is_available():p.error("MPS unavailable; use native Apple Silicon Python/PyTorch or --device cpu")
    if device=="cpu":torch.set_num_threads(1)
    out=a.out or (a.resume.parent if a.resume else ROOT/"runs/train")
    out=out.resolve()
    if out.exists() and any(out.iterdir()):
        if not a.resume or a.resume.resolve()!=out/"latest.pt":
            p.error("output is not empty; use a new --out, or resume this directory's latest.pt")
    out.mkdir(parents=True,exist_ok=True)
    (out/"checkpoints").mkdir(exist_ok=True)
    rng=np.random.default_rng(a.seed)
    dims=(a.obs,*widths,2)
    def pack(actor):return {k:torch.from_numpy(v.copy()) for k,v in actor.params().items()}
    def unpack(data):return Actor.from_params({k:v.cpu().numpy() for k,v in data.items()})
    if ck:source=unpack(ck["actor_npz"])
    elif a.init:
        try:source=Actor.load(a.init).widen(dims,rng)
        except ValueError as e:p.error(str(e)+"; omit --init for a new smaller actor, or use matching --obs and --hidden-layers")
    else:source=Actor(rng,dims)
    ag=GPU_PPO(source,device,a.seed,a.lr,a.critic_lr,a.entropy)
    total=update=0;best_rate=-1.;best_actor=None;best_row=None
    pool=[source.clone()]
    if ck:
        ag.actor.load_state_dict(ck["actor"])
        ag.critic.load_state_dict(ck["critic"])
        ag.aopt.load_state_dict(ck["actor_optimizer"])
        ag.copt.load_state_dict(ck["critic_optimizer"])
        rng.bit_generator.state=ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        if device=="cuda" and ck["cuda_rng"] is not None:torch.cuda.set_rng_state(ck["cuda_rng"])
        if device=="mps" and ck.get("mps_rng") is not None:torch.mps.set_rng_state(ck["mps_rng"])
        total=ck["steps"];update=ck["update"]
        best_rate=ck["best_rate"];best_row=ck["best_row"]
        best_actor=unpack(ck["best_actor"]) if ck["best_actor"] is not None else None
        pool=[unpack(x) for x in ck["pool"]]
    start_total=total;end=total+a.steps;start=time.monotonic()
    if not (out/"initial.npz").exists():source.save(out/"initial.npz")
    if best_actor is not None:
        best_actor.save(out/"best.npz")
        (out/"best_validation.json").write_text(json.dumps(best_row,indent=2))
    # A branched run should retain its parent's full best checkpoint, when available.
    if ck and best_actor is not None and not (out/"best.pt").exists():
        candidate=a.resume.parent/"best.pt"
        if candidate.is_file():
            prior_best=torch.load(candidate,map_location="cpu",weights_only=True)
            if prior_best.get("format")=="zumo-v2-1" and prior_best.get("steps")==best_row.get("steps"):
                candidate_actor=unpack(prior_best["actor_npz"])
                if all(np.array_equal(v,candidate_actor.params()[k]) for k,v in best_actor.params().items()):
                    shutil.copy2(candidate,out/"best.pt")
    (out/"config.json").write_text(json.dumps(config,indent=2))
    (out/"reward_weights.json").write_text(json.dumps(a.reward_weights,indent=2))
    import platform,sys,mujoco
    (out/"software.json").write_text(json.dumps({"python":sys.version,"platform":platform.platform(),
        "numpy":np.__version__,"mujoco":mujoco.__version__,"torch":torch.__version__,"device":device,
        "cuda_runtime":torch.version.cuda,"cuda_device":torch.cuda.get_device_name(0) if device=="cuda" else None},indent=2))
    print(f"Device {device}; actor {source.net.dims}; CPU physics, {a.envs} arenas / {min(a.workers,a.envs)} workers",flush=True)
    print(f"Transitions {total} -> {end}; phase {a.phase}; reward {a.reward}; target {a.target_opponent} {a.target_win_rate:.0%}",flush=True)
    print("Reward weights:",json.dumps(a.reward_weights,sort_keys=True),flush=True)
    print("Resume restores training state, starts new MuJoCo episodes." if ck else "Starting new PPO optimizer/critic.",flush=True)
    train_header=["update","steps","stage","wins","losses","draws","mean_match_return","policy_loss","value_loss","approx_kl","clip_fraction","steps_per_second"]
    val_header=["update","steps","opponent","trials","wins","losses","draws","win_rate","mean_return","contact_rate","match_seconds","control_dt","max_steps"]
    def log_file(name,header):
        path=out/name;new=not path.exists() or path.stat().st_size==0
        f=path.open("a",newline="");writer=csv.DictWriter(f,fieldnames=header)
        if new:writer.writeheader();f.flush()
        return f,writer
    tf,tw=log_file("training.csv",train_header)
    vf,vw=log_file("validation.csv",val_header)
    def snapshot(path):
        d=dict(format="zumo-v2-1",match_seconds=MATCH_SECONDS,control_dt=DT,config=config,steps=total,update=update,
               actor=ag.actor.state_dict(),critic=ag.critic.state_dict(),
               actor_optimizer=ag.aopt.state_dict(),critic_optimizer=ag.copt.state_dict(),
               actor_npz=pack(ag.actor.numpy_actor()),pool=[pack(x) for x in pool],
               numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
               cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None,
               mps_rng=torch.mps.get_rng_state() if device=="mps" else None,
               best_rate=best_rate,best_row=best_row,best_actor=pack(best_actor) if best_actor is not None else None)
        tmp=path.with_name(path.name+".tmp");torch.save(d,tmp);tmp.replace(path)
    def validate():
        nonlocal best_rate,best_actor,best_row
        current=ag.actor.numpy_actor()
        row,_=evaluate_parallel(current,a.target_opponent,a.validation_trials,a.validation_seed,min(a.envs,16),a.workers,randomize=not a.no_randomization,reward_version=a.reward,reward_weights=a.reward_weights)
        logged={"update":update,"steps":total,**row}
        vw.writerow(logged);vf.flush()
        print(f"VALIDATION {a.target_opponent}: {row['wins']}/{row['trials']} ({row['win_rate']:.1%}), draws {row['draws']}, contact {row['contact_rate']:.1%}",flush=True)
        if row["win_rate"]>best_rate:
            best_rate=row["win_rate"];best_actor=current.clone()
            best_row={"seed":a.validation_seed,**logged}
            current.save(out/"best.npz")
            (out/"best_validation.json").write_text(json.dumps(best_row,indent=2))
            snapshot(out/"best.pt")
        if row["win_rate"]>=a.target_win_rate:
            current.save(out/"target.npz")
            print("VALIDATION TARGET MET; independently test before making performance claim.",flush=True)
            return True
        return False
    def save_latest():
        ag.actor.numpy_actor().save(out/"latest.npz")
        snapshot(out/"latest.pt")
    def current_stage(t):return stage_at(a.phase,t,a.stage_steps)
    target_met=best_rate>=a.target_win_rate
    try:
        if not ck:
            target_met=validate();save_latest()
        else:
            if target_met and best_actor is not None:
                best_actor.save(out/"target.npz")
            elif (out/"target.npz").exists():
                (out/"target.npz").unlink()
            # Even an already-met new target produces a self-contained latest checkpoint.
            save_latest()
        if not (a.stop_at_target and target_met):
            # Distinct seeds on resumed calls; exact MuJoCo state is not checkpointed.
            simseed=a.seed*1000+update*100003
            with SimPool(a.envs,a.workers,simseed,not a.no_randomization,extended=a.obs==10,reward_version=a.reward,reward_weights=a.reward_weights) as sims:
                stage=current_stage(total)
                sides=np.arange(a.envs)%2;indices=np.arange(a.envs)
                opponents=[pick(stage,rng,pool,a.target_opponent,a.target_mix) for _ in sides]
                returns=np.zeros(a.envs)
                obs,gall=sims.reset(easy=easy_reset(stage))
                while total<end:
                    stage=current_stage(total)
                    T=min(a.rollout,max(1,(end-total+a.envs-1)//a.envs))
                    X=np.zeros((T,a.envs,a.obs),np.float32)
                    G=np.zeros((T,a.envs,14+a.obs),np.float32)
                    Z=np.zeros((T,a.envs,2),np.float32)
                    LP=np.zeros((T,a.envs),np.float32)
                    V=np.zeros_like(LP);R=np.zeros_like(LP);D=np.zeros_like(LP)
                    wins=losses=draws=0;finished=[]
                    for t in range(T):
                        X[t]=obs[indices,sides];G[t]=gall[indices,sides]
                        motor,z,lp,v=ag.rollout(X[t],G[t])
                        Z[t]=z;LP[t]=lp;V[t]=v
                        commands=np.zeros((a.envs,2,2));commands[indices,sides]=motor
                        for i in indices:
                            op=1-sides[i];mode,actor=opponents[i]
                            commands[i,op]=opponent_action(mode,obs[i,op],rng,actor)
                        upcoming=current_stage(total+t*a.envs)
                        obs,gall,reward,done,winner,_=sims.step(commands,easy=easy_reset(upcoming),auto_reset=True)
                        R[t]=reward[indices,sides];D[t]=done;returns+=R[t]
                        for i in np.flatnonzero(done):
                            if winner[i]<0:draws+=1
                            elif winner[i]==sides[i]:wins+=1
                            else:losses+=1
                            finished.append(float(returns[i]));returns[i]=0
                            sides[i]=1-sides[i]
                            opponents[i]=pick(upcoming,rng,pool,a.target_opponent,a.target_mix)
                    adv,ret=gae(R,D,V,ag.value(gall[indices,sides]))
                    batch=(X.reshape(-1,a.obs),G.reshape(-1,14+a.obs),Z.reshape(-1,2),LP.ravel(),adv.ravel(),ret.ravel())
                    pl,vl,kl,frac=ag.update(batch,epochs=a.epochs,minibatch=a.minibatch)
                    total+=T*a.envs;update+=1
                    rate=(total-start_total)/max(.001,time.monotonic()-start)
                    tw.writerow(dict(update=update,steps=total,stage=stage,wins=wins,losses=losses,draws=draws,
                                     mean_match_return=np.mean(finished) if finished else "",policy_loss=float(pl),value_loss=float(vl),
                                     approx_kl=float(kl),clip_fraction=float(frac),steps_per_second=round(rate,1)));tf.flush()
                    print(f"update {update} steps {total} [{stage}] W/L/D {wins}/{losses}/{draws} KL {kl:.4f} steps/s {rate:.1f}",flush=True)
                    if update%a.checkpoint_every==0 or total>=end:
                        current=ag.actor.numpy_actor()
                        current.save(out/"checkpoints"/f"actor_{total:09d}.npz")
                        pool.append(current)
                        if len(pool)>16:pool.pop(1)
                    if update%a.validation_every==0 or total>=end:
                        target_met=validate() or target_met
                    save_latest()
                    if a.stop_at_target and target_met:break
    except KeyboardInterrupt:
        print("Interrupted; latest.pt contains last completed update. Resume it.",flush=True)
        raise
    finally:
        tf.close();vf.close()
    meta={"device":device,"steps":total,"updates":update,"best_validation_win_rate":best_rate,
          "validation_target_met":target_met,"elapsed_seconds":round(time.monotonic()-start,2),"config":config}
    (out/"run.json").write_text(json.dumps(meta,indent=2))
    print(f"Best validation {best_rate:.1%}; {'TARGET MET' if target_met else 'TARGET NOT MET'}; independent evaluation required.",flush=True)
    print("Saved",out/"best.npz",out/"latest.pt",flush=True)

if __name__=="__main__":
    mp.freeze_support()
    main()
