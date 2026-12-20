"""Install in the active Python environment; verify the selected backend."""
import argparse,subprocess,sys,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def run(*args):
    subprocess.run([sys.executable,*args],check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda","mps"),default="cpu")
    p.add_argument("--torch-index-url",help="choose the compatible CUDA wheel index from pytorch.org")
    a=p.parse_args()
    run("-m","pip","install","-r",str(ROOT/"requirements.txt"))
    check=subprocess.run([sys.executable,"-c","import torch"],capture_output=True)
    if check.returncode:
        args=["-m","pip","install","torch"]
        if a.device=="cuda" and not a.torch_index_url:
            p.error("Specify --torch-index-url from the official PyTorch CUDA install selector (or install CUDA PyTorch first).")
        index=a.torch_index_url
        if a.device=="cpu" and platform.system()!="Darwin" and not index:index="https://download.pytorch.org/whl/cpu"
        if index:args.extend(["--index-url",index])
        run(*args)
    run(str(ROOT/"scripts/verify.py"),"--device",a.device)

if __name__=="__main__":main()
