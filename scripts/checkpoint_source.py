"""Check same-repository, completed trusted training run before downloading its artifact."""
import json,os,re,urllib.request,urllib.error

WORKFLOWS={"zumo-cpu-experiment":".github/workflows/train-cpu.yml",
           "zumo-gpu-experiment":".github/workflows/train-gpu.yml"}
MODES={"seed","warmstart_best","warmstart_latest","resume_best","resume_latest"}

def validate_metadata(data,repo,branch,artifact):
    if data.get("status")!="completed" or data.get("conclusion") not in ("success","failure"):
        raise ValueError("source must be a completed successful or failed training run (a failed win-rate gate is allowed)")
    if (data.get("repository") or {}).get("full_name","").casefold()!=repo.casefold():
        raise ValueError("source run is outside this repository")
    if (data.get("head_repository") or {}).get("full_name","").casefold()!=repo.casefold():
        raise ValueError("source run was not produced by this repository")
    if data.get("event")!="workflow_dispatch" or data.get("head_branch")!=branch:
        raise ValueError(f"source must be a manually dispatched training run on trusted branch {branch}")
    if data.get("path","").split("@",1)[0]!=WORKFLOWS[artifact]:
        raise ValueError("run ID and selected CPU/GPU artifact do not match")

def main():
    mode=os.environ.get("ZUMO_CHECKPOINT_MODE","seed")
    rid=os.environ.get("ZUMO_SOURCE_RUN_ID","").strip()
    artifact=os.environ.get("ZUMO_SOURCE_ARTIFACT","zumo-cpu-experiment")
    if mode not in MODES or artifact not in WORKFLOWS:raise SystemExit("invalid checkpoint mode or artifact")
    if mode=="seed":
        if rid:raise SystemExit("select warmstart/resume instead of seed when supplying a previous run ID")
        print("No previous checkpoint requested.");return
    if not re.fullmatch(r"[0-9]+",rid):raise SystemExit("source_run_id must be the numeric ID from the earlier Actions run URL")
    repo=os.environ["GITHUB_REPOSITORY"]
    branch=os.environ.get("ZUMO_TRUSTED_BRANCH","main")
    token=os.environ["ZUMO_ARTIFACT_TOKEN"]
    api=os.environ.get("GITHUB_API_URL","https://api.github.com").rstrip("/")
    req=urllib.request.Request(f"{api}/repos/{repo}/actions/runs/{rid}",headers={
        "Authorization":"Bearer "+token,"Accept":"application/vnd.github+json",
        "User-Agent":"zumo-checkpoint-source"})
    try:
        with urllib.request.urlopen(req,timeout=30) as f:data=json.load(f)
        validate_metadata(data,repo,branch,artifact)
    except (urllib.error.HTTPError,urllib.error.URLError,ValueError) as exc:
        raise SystemExit(f"Cannot use previous run {rid}: {exc}")
    print(f"Validated previous training run {rid}; downloading {artifact}.")

if __name__=="__main__":main()
