"""Verify installed simulator and selected PyTorch backend (no viewer)."""
import argparse,json,platform,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,mujoco,numpy as np
from environment import Sumo

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda","mps"),default="cpu")
    a=p.parse_args()
    cuda=torch.cuda.is_available()
    mps=torch.backends.mps.is_available()
    print(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,
        mujoco=mujoco.__version__,torch=torch.__version__,cuda_available=cuda,mps_available=mps,
        cuda_runtime=torch.version.cuda,cuda_device=torch.cuda.get_device_name(0) if cuda else None),indent=2))
    if a.device=="cuda" and not cuda:p.error("CUDA unavailable. Install compatible CUDA-enabled torch in this same Python; or use CPU.")
    if a.device=="mps" and not mps:p.error("Metal/MPS unavailable; use CPU.")
    x=torch.ones((2,2),device=a.device);assert float((x@x).sum().cpu())==8.
    env=Sumo(0,False,extended=True)
    obs,reward,done,info=env.step(np.zeros((2,2)))
    assert obs.shape==(2,10) and np.isfinite(obs).all() and np.isfinite(reward).all()
    print("PASS: selected backend and MuJoCo physics")

if __name__=="__main__":main()
