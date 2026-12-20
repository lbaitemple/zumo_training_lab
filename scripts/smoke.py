"""End-to-end CLI smoke test: train, resume, evaluate, export, replay."""
import argparse,csv,json,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def invoke(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)

def smoke(out,device):
    out=out.resolve()
    train=out/"train";ev=out/"evaluation.csv"
    invoke("scripts/verify.py","--device",device)
    invoke("train.py","--device",device,"--init","policies/seed.npz","--steps",512,"--envs",2,"--workers",2,
           "--rollout",64,"--minibatch",64,"--epochs",1,"--validation-trials",4,"--validation-every",2,
           "--checkpoint-every",2,"--out",train)
    invoke("train.py","--device",device,"--resume",train/"latest.pt","--steps",128)
    summary=json.loads((train/"run.json").read_text())
    assert summary["steps"]==640,summary
    for p in ("latest.pt","best.pt","latest.npz","best.npz","training.csv","validation.csv","software.json"):
        assert (train/p).is_file(),p
    invoke("evaluate.py","--checkpoint",train/"best.npz","--opponent","random","--trials",4,"--seed",570000,
           "--envs",2,"--workers",2,"--out",ev)
    with ev.open(newline="") as f:row=next(csv.DictReader(f))
    assert sum(int(row[x]) for x in ("wins","losses","draws"))==4,row
    invoke("export.py","--checkpoint",train/"best.npz","--out",out/"zumo_actor.h")
    invoke("replay_match.py","--checkpoint",train/"best.npz","--matches",out/"evaluation_matches.csv",
           "--pick","any","--headless","--out",out/"replay.html")
    assert (out/"replay.html").stat().st_size>1000
    print("PASS: training, resume, evaluation, export, replay; win-rate not gated in smoke test")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda","mps"),default="cpu")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.out:smoke(a.out,a.device)
    else:
        with tempfile.TemporaryDirectory() as d:smoke(Path(d),a.device)
if __name__=="__main__":main()
