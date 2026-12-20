"""Manual Actions experiment with configurable rewards and cross-run checkpoints."""
import argparse,os,subprocess,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reward_config import select_reward,resolve_reward,DEFAULT_REWARD

MODES=("seed","warmstart_best","warmstart_latest","resume_best","resume_latest")
ARTIFACTS=("zumo-cpu-experiment","zumo-gpu-experiment")

def run(*args,check=True):
    return subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=check).returncode

def bool_value(s):
    if s in ("true","1"):return True
    if s in ("false","0",""):return False
    raise ValueError("stop_at_target must be true or false")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    p.add_argument("--out",type=Path,default=ROOT/"runs/action")
    p.add_argument("--steps",type=int,default=8192)
    p.add_argument("--envs",type=int,default=4)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--trials",type=int,default=100)
    p.add_argument("--validation-trials",type=int,default=20)
    p.add_argument("--seed",type=int,default=490000)
    p.add_argument("--target",type=float,default=.90)
    p.add_argument("--opponent",choices=("idle","random","forward","rule"),default="random")
    p.add_argument("--phase",choices=("target","auto","selfplay"),default="target")
    p.add_argument("--reward-profile",choices=("inherit","default","finishing"),default="inherit")
    p.add_argument("--reward-weights",default="{}",help="JSON object of numeric coefficient overrides")
    p.add_argument("--checkpoint-mode",choices=MODES,default="seed")
    p.add_argument("--checkpoint-dir",type=Path,help="previous artifact root or its train directory")
    p.add_argument("--source-run-id",default="")
    p.add_argument("--source-artifact",choices=ARTIFACTS,default=ARTIFACTS[0])
    p.add_argument("--stop-at-target",action="store_true")
    # Workflow inputs enter as data through environment strings.
    for field in ("steps","envs","workers","trials","validation_trials","seed","target","opponent","phase",
                  "reward_profile","reward_weights","checkpoint_mode","checkpoint_dir","source_run_id","source_artifact"):
        val=os.environ.get("ZUMO_"+field.upper())
        if val is not None and (val!="" or field in ("source_run_id","reward_weights")):
            p.set_defaults(**{field:val})
    if "ZUMO_STOP_AT_TARGET" in os.environ:
        try:p.set_defaults(stop_at_target=bool_value(os.environ["ZUMO_STOP_AT_TARGET"].lower()))
        except ValueError as exc:p.error(str(exc))
    a=p.parse_args()
    max_steps=100000 if a.device=="cpu" else 50_000_000
    if not (1<=a.steps<=max_steps and 1<=a.envs<=128 and 1<=a.workers<=32 and
            1<=a.trials<=2000 and 1<=a.validation_trials<=1000 and a.seed>=0 and 0<=a.target<=1):
        p.error(f"invalid or excessive experiment settings (max {max_steps:,} steps on {a.device})")
    if a.opponent not in ("idle","random","forward","rule") or a.phase not in ("target","auto","selfplay"):
        p.error("invalid opponent/phase")
    if a.checkpoint_mode not in MODES or a.source_artifact not in ARTIFACTS:p.error("invalid checkpoint mode/artifact")
    if a.source_run_id and not a.source_run_id.isdecimal():p.error("source_run_id must be a numeric GitHub run ID")
    out=a.out.resolve();train=out/"train"
    if out.exists() and any(out.iterdir()):p.error("use a new output directory")
    previous={};source=ROOT/"policies/seed.npz"
    full_resume=a.checkpoint_mode.startswith("resume_")
    if a.checkpoint_mode=="seed":
        if a.source_run_id or a.checkpoint_dir:p.error("choose warmstart or resume to use a previous run")
    else:
        if not a.checkpoint_dir:p.error("previous artifact must be downloaded to --checkpoint-dir")
        parent=a.checkpoint_dir.resolve()
        if (parent/"train").is_dir():parent=parent/"train"
        tag=a.checkpoint_mode.rsplit("_",1)[1]
        source=parent/(tag+(".pt" if full_resume else ".npz"))
        if not source.is_file():p.error(f"selected checkpoint not found: {source}; choose an available best/latest checkpoint")
        if full_resume:
            import torch
            ck=torch.load(source,map_location="cpu",weights_only=True)
            if ck.get("format")!="zumo-v2-1":p.error("not a compatible V2 training checkpoint; warmstart an NPZ instead")
            previous=ck["config"]
        else:
            if not (parent/"config.json").is_file():p.error("prior train/config.json is missing; use the whole previous artifact")
            previous=json.loads((parent/"config.json").read_text())
    try:
        weights=select_reward(a.reward_profile,a.reward_weights,previous.get("reward_weights"))
    except (ValueError,TypeError) as exc:p.error(str(exc))
    reward_version="v2"
    if full_resume:
        if weights!=resolve_reward(previous.get("reward_weights")):
            p.error("reward changes require warmstart_best or warmstart_latest (fresh critic/optimizers)")
        reward_version=previous.get("reward","v2")
        # Retain the entire training configuration except the threshold, steps and device.
        # The independent test settings (trials and seed) remain editable.
        a.phase=previous["phase"];a.opponent=previous["target_opponent"]
        a.envs=previous["envs"];a.workers=previous["workers"]
        a.validation_trials=previous["validation_trials"]
        if not (1<=a.envs<=128 and 1<=a.workers<=32 and 1<=a.validation_trials<=1000):
            p.error("checkpoint simulation settings exceed workflow bounds; warmstart instead")
        print("Full resume: using previous phase, opponent, envs, workers, reward and validation configuration.",flush=True)
    val_seed=previous["validation_seed"] if full_resume else 90000
    if a.seed<val_seed+a.validation_trials and a.seed+a.trials>val_seed:
        p.error("independent test seeds overlap the training-validation seeds")
    weights_json=json.dumps(weights,separators=(",",":"))
    out.mkdir(parents=True)
    provenance={"checkpoint_mode":a.checkpoint_mode,"source_run_id":a.source_run_id or None,
                "source_artifact":a.source_artifact if a.source_run_id else None,
                "source_checkpoint":source.name,"reward_profile":a.reward_profile,
                "reward":reward_version,"reward_weights":weights,"target_win_rate":a.target,
                "phase":a.phase,"opponent":a.opponent,"additional_steps":a.steps,
                "validation_seed":val_seed,"validation_trials":a.validation_trials,
                "test_seed":a.seed,"test_trials":a.trials,"envs":a.envs,"workers":a.workers,
                "stop_at_target":a.stop_at_target}
    (out/"experiment.json").write_text(json.dumps(provenance,indent=2))
    (out/"reward_weights.json").write_text(json.dumps(weights,indent=2))
    train_args=["train.py","--device",a.device,"--steps",a.steps,
                "--target-win-rate",a.target,"--out",train]
    if full_resume:
        train_args+=["--resume",source]
    else:
        train_args+=["--init",source,"--phase",a.phase,"--envs",a.envs,"--workers",a.workers,
            "--rollout",256 if a.device=="cuda" else 128,"--minibatch",512 if a.device=="cuda" else 128,
            "--target-opponent",a.opponent,"--validation-trials",a.validation_trials,
            "--validation-every",20,"--reward","v2","--reward-weights",weights_json]
    if a.stop_at_target:train_args.append("--stop-at-target")
    run(*train_args)
    # Compare the actual starting actor (including warmstarts and full resumes).
    eval_args=["--opponent",a.opponent,"--trials",a.trials,"--seed",a.seed,"--envs",min(a.envs,16),
               "--workers",a.workers,"--reward",reward_version,"--reward-weights",weights_json]
    no_randomization=full_resume and previous.get("no_randomization",False)
    if no_randomization:eval_args.append("--no-randomization")
    run("evaluate.py","--checkpoint",train/"initial.npz",*eval_args,"--out",out/"baseline.csv")
    status=run("test.py","--checkpoint",train/"best.npz",*eval_args,"--require-win-rate",a.target,
               "--out",out/"test.csv",check=False)
    if status not in (0,2):raise SystemExit(status)
    result=json.loads((out/"test.json").read_text())["results"][0]
    run("scripts/score.py",out/"baseline.csv",out/"test.csv","--target",a.target)
    run("export.py","--checkpoint",train/"best.npz","--out",out/"export/zumo_actor.h")
    replay_args=["replay_match.py","--checkpoint",train/"best.npz","--matches",out/"test_matches.csv",
                 "--pick","any","--headless","--out",out/"replay.html"]
    if no_randomization:replay_args.append("--no-randomization")
    run(*replay_args)
    summary=(f"# Zumo competition test\n\nOpponent: {a.opponent}\n\n"
             f"Checkpoint mode: {a.checkpoint_mode}; parent run: {a.source_run_id or 'none / local'}\n\n"
             f"Reward profile: {a.reward_profile}\n\n"
             f"Wins / losses / draws: {result['wins']} / {result['losses']} / {result['draws']} ({a.trials} trials)\n\n"
             f"Win rate: **{result['win_rate']:.1%}**; target: **{a.target:.1%}**\n\n"
             f"**{'TARGET MET' if status==0 else 'TARGET NOT MET'}**\n\n"
             f"Reward coefficients:\n\n```json\n{json.dumps(weights,indent=2)}\n```\n\n"
             "Simulation only; download artifacts for checkpoint and complete results.")
    (out/"summary.md").write_text(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"],"a",encoding="utf-8") as f:f.write(summary+"\n")
    raise SystemExit(status)

if __name__=="__main__":main()
