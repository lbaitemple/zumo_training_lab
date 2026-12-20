"""Fixed-stage curriculum (absolute control transitions), or focused training."""
import numpy as np

STAGES=("approach","pursuit","push","competition","selfplay")
DEFAULT_STAGES=(500000,1000000,2000000,5000000)
MODES=("idle","random","forward","rule","policy")

def stage_at(phase,steps,durations=DEFAULT_STAGES):
    if phase!="auto":return phase
    for name,n in zip(STAGES,durations):
        if steps<n:return name
        steps-=n
    return "selfplay"

def pick(stage,rng,pool,target="random",mix=.85):
    # Frozen policy opponents are sampled per match, never per control tick.
    weights={
        "approach":(.85,.15,0,0,0),
        "pursuit":(.20,.65,.15,0,0),
        "push":(.20,.25,.50,.05,0),
        "competition":(.05,.25,.25,.35,.10),
        "selfplay":(.02,.18,.15,.20,.45),
        "target":(.10,.20,.25,.25,.20),
    }
    mode=target if stage=="target" and rng.random()<mix else str(rng.choice(MODES,p=weights[stage]))
    return (mode,pool[int(rng.integers(len(pool)))]) if mode=="policy" else (mode,None)

def easy_reset(stage):
    return stage in ("approach","push")
