"""View a PPO match with MuJoCo, or write a standalone top-down replay."""
import argparse,json,time
from pathlib import Path
import numpy as np
from environment import Sumo,opponent_action,DT
from ppo import Actor
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=ROOT/"policies/seed.npz")
    p.add_argument("--opponent",choices=["idle","random","forward","rule","policy"],default="rule")
    p.add_argument("--opponent-checkpoint",type=Path)
    p.add_argument("--seed",type=int,default=70000)
    p.add_argument("--headless",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/"runs/replay.html")
    a=p.parse_args()
    if a.opponent=="policy" and not a.opponent_checkpoint:p.error("opponent-checkpoint required")
    actor=Actor.load(a.checkpoint);other=Actor.load(a.opponent_checkpoint) if a.opponent_checkpoint else None
    env=Sumo(a.seed,False,extended=max(actor.net.dims[0],other.net.dims[0] if other else 6)==10);obs=env.reset();rng=np.random.default_rng(a.seed+1)
    frames=[];outcome="stopped"
    def tick():
        nonlocal obs,outcome
        commanded=np.array([actor.act(obs[0]),opponent_action(a.opponent,obs[1],rng,other)])
        obs,r,done,info=env.step(commanded)
        frames.append({"p":env.poses().tolist(),"motor":info["applied"].tolist(),"obs":obs.tolist(),"contact":bool(info["contact"])})
        if done:outcome="Draw" if info["winner"] is None else "Zumo "+("A" if info["winner"]==0 else "B")+" wins"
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
                if done:
                    time.sleep(1);break
                time.sleep(max(0,DT-(time.monotonic()-start)))
    if frames:
        template=(ROOT/"replay_template.html").read_text()
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(template.replace("__FRAMES__",json.dumps(frames)).replace("__OUTCOME__",json.dumps(outcome)))
    print(outcome,"frames",len(frames),"; replay:",a.out)
if __name__=="__main__":main()
