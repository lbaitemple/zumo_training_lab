"""Replay a selected actual held-out evaluation match (not a cherry-picked rate)."""
from pathlib import Path
import argparse,csv,json,time
import numpy as np
from environment import Sumo,opponent_action,DT
from ppo import Actor
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--matches",type=Path,required=True,help="heldout_*_matches.csv from evaluate_parallel.py")
    p.add_argument("--pick",choices=["win","loss","draw","any"],default="win")
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--opponent-checkpoint",type=Path)
    p.add_argument("--no-randomization",action="store_true",help="must match evaluation setting")
    p.add_argument("--headless",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/"runs/match_replay.html")
    a=p.parse_args()
    with a.matches.open(newline="") as f:rows=[r for r in csv.DictReader(f) if a.pick=="any" or r["result"]==a.pick]
    if a.index<0 or a.index>=len(rows):p.error(f"only {len(rows)} matching rows")
    row=rows[a.index];seed=int(row["seed"]);side=int(row["side"]);mode=row["opponent"]
    if mode=="policy" and not a.opponent_checkpoint:p.error("same opponent checkpoint required")
    actor=Actor.load(a.checkpoint);other=Actor.load(a.opponent_checkpoint) if a.opponent_checkpoint else None
    env=Sumo(seed,not a.no_randomization,extended=max(actor.net.dims[0],other.net.dims[0] if other else 6)==10)
    env.rng=np.random.default_rng(seed)
    obs=env.reset();rng=np.random.default_rng(seed+1000000)
    frames=[];outcome="stopped";actual=None
    def tick():
        nonlocal obs,outcome,actual
        commands=np.zeros((2,2));commands[side]=actor.act(obs[side]);commands[1-side]=opponent_action(mode,obs[1-side],rng,other)
        obs,_,done,info=env.step(commands)
        frames.append({"p":env.poses().tolist(),"motor":info["applied"].tolist(),"obs":obs.tolist(),"contact":bool(info["contact"])})
        if done:
            w=info["winner"];actual="draw" if w is None else "win" if w==side else "loss"
            outcome=f"Evaluated actor {'A' if side==0 else 'B'}: {actual}; expected {row['result']}"
        return done
    if a.headless:
        while not tick():pass
    else:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(env.model,env.data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:]=[0,0,0];viewer.cam.distance=1.45;viewer.cam.elevation=-65;viewer.cam.azimuth=90
            while viewer.is_running():
                start=time.monotonic()
                with viewer.lock():done=tick()
                viewer.sync()
                if done:time.sleep(1);break
                time.sleep(max(0,DT-(time.monotonic()-start)))
    if frames:
        template=(ROOT/"replay_template.html").read_text()
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(template.replace("__FRAMES__",json.dumps(frames)).replace("__OUTCOME__",json.dumps(outcome)))
    print(f"Seed {seed}, learner {'A' if side==0 else 'B'}, opponent {mode}, {outcome}",flush=True)
    if actual is not None and actual!=row["result"]:raise SystemExit("Replay differs from CSV: check actor/opponent checkpoint, randomization, MuJoCo version/device differences.")
if __name__=="__main__":main()
