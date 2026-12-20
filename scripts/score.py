"""Read evaluation CSV(s), show W/L/D, empirical win rate and Wilson interval."""
import argparse,csv,math
from pathlib import Path

def wilson(w,n,z=1.95996398454):
    p=w/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,center-half),min(1,center+half)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path,nargs="+")
    p.add_argument("--target",type=float,default=.90)
    a=p.parse_args()
    if not 0<=a.target<=1:p.error("target must be between 0 and 1")
    for path in a.csv:
        print(f"\n{path}")
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                w,l,d=(int(row[k]) for k in ("wins","losses","draws"))
                n=w+l+d
                if n!=int(row["trials"]) or n<1:raise ValueError("invalid match counts")
                lo,hi=wilson(w,n)
                print(f"{row['opponent']:>8} W/L/D {w}/{l}/{d} | wins {w/n:.1%} | "
                      f"95% Wilson CI {lo:.1%}–{hi:.1%} | contact {float(row['contact_rate']):.1%} | "
                      f"{'MET' if w/n>=a.target else 'NOT MET'}")
    print("\nCompare results only for matched evaluator settings; use unseen final-test seeds and count draws as nonwins.")

if __name__=="__main__":main()
