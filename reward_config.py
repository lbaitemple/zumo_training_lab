"""Validated numeric reward configuration. No executable expressions."""
import json,math

# Explicit positive magnitudes: *_penalty terms are subtracted in shaping_v2.
DEFAULT_REWARD = {
    "win_bonus":20.0,"loss_penalty":20.0,"draw_penalty":5.0,
    "time_penalty":.025,"heading":.35,"approach":3.0,
    "push":15.0,"contact_bonus":.015,"boundary_progress":10.0,
    "edge_penalty":.06,"turn_penalty":.008,"stall_penalty":0.0,
}
PRESETS = {
    "default": {},
    # Experimental, not benchmark-optimized. Keep the original floor shield.
    "finishing": {"win_bonus":30.0,"loss_penalty":30.0,"draw_penalty":10.0,
                  "push":25.0,"contact_bonus":0.0,"stall_penalty":.03},
}
# Large terminal coefficients allowed, per-tick shaping remains clipped to [-1,1].
LIMITS={k:(0.,1000. if k in ("win_bonus","loss_penalty","draw_penalty") else 100.) for k in DEFAULT_REWARD}

def _unique(pairs):
    result={}
    for k,v in pairs:
        if k in result:raise ValueError(f"duplicate reward field: {k}")
        result[k]=v
    return result

def validate_overrides(value):
    if value is None or value=="":return {}
    if isinstance(value,str):
        value=json.loads(value,object_pairs_hook=_unique)
    if not isinstance(value,dict):raise ValueError("reward_weights must be a JSON object of numeric coefficients")
    answer={}
    for k,v in value.items():
        if k not in LIMITS:raise ValueError(f"unknown reward field {k!r}; allowed: {', '.join(LIMITS)}")
        lo,hi=LIMITS[k]
        if type(v) not in (int,float) or not lo<=v<=hi or not math.isfinite(v):
            raise ValueError(f"reward {k} must be a finite number in [{lo}, {hi}]")
        answer[k]=float(v)
    return answer

def resolve_reward(overrides=None,base=None):
    return {**DEFAULT_REWARD,**validate_overrides(base),**validate_overrides(overrides)}

def select_reward(profile="inherit",overrides=None,previous=None):
    if profile=="inherit":base=previous
    elif profile in PRESETS:base=PRESETS[profile]
    else:raise ValueError("unknown reward profile")
    return resolve_reward(overrides,base)
