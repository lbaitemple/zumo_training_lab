"""Export V1 or V2 deterministic actor to portable C++ (AVR flash or ESP32)."""
from pathlib import Path
import argparse,json
import numpy as np
from ppo import Actor

def cpp_float(v):
    s=format(float(v),".9g")
    if not any(c in s for c in ".eE"):s+="."
    return s+"f"

def export(path,out):
    actor=Actor.load(path);p=actor.net.p;ni,h1,h2,no=actor.net.dims
    rows=["// Generated deterministic PPO actor. Floor L/C/R and IR L/F/R in [0,1].",
          "// 10-input model adds normalized track speeds L/R and previous commands L/R in [-1,1].",
          "// Continuous motor outputs [-1,1]. Calibrate sensors, safety shield and timing separately.",
          "#pragma once","#include <stdint.h>","#include <math.h>",
          "#ifdef __AVR__","#include <avr/pgmspace.h>",
          "#define ZUMO_FLASH PROGMEM","#define ZUMO_READ(p) pgm_read_float(p)",
          "#else","#define ZUMO_FLASH","#define ZUMO_READ(p) (*(p))","#endif",
          "namespace zumo_rl {",f"constexpr unsigned INPUTS={ni};"]
    for i in range(3):
        for k in (f"W{i}",f"b{i}"):
            flat=p[k].ravel()
            rows.append(f"static const float {k}[{len(flat)}] ZUMO_FLASH = {{"+", ".join(map(cpp_float,flat))+"};")
    rows += [f"inline void actor(const float obs[{ni}], float out[2]) {{",
             f"  float h1[{h1}],h2[{h2}];",
             f"  for(unsigned j=0;j<{h1};++j){{float v=ZUMO_READ(&b0[j]);",
             f"    for(unsigned i=0;i<{ni};++i)v+=obs[i]*ZUMO_READ(&W0[i*{h1}+j]); h1[j]=tanhf(v);}}",
             f"  for(unsigned j=0;j<{h2};++j){{float v=ZUMO_READ(&b1[j]);",
             f"    for(unsigned i=0;i<{h1};++i)v+=h1[i]*ZUMO_READ(&W1[i*{h2}+j]); h2[j]=tanhf(v);}}",
             f"  for(unsigned j=0;j<2;++j){{float v=ZUMO_READ(&b2[j]);",
             f"    for(unsigned i=0;i<{h2};++i)v+=h2[i]*ZUMO_READ(&W2[i*2+j]); out[j]=tanhf(v);}}",
             "}","}","#undef ZUMO_FLASH","#undef ZUMO_READ",
             f"inline void zumo_actor(const float obs[{ni}], float out[2]) {{zumo_rl::actor(obs,out);}}"]
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text("\n".join(rows)+"\n")
    rng=np.random.default_rng(123);x=rng.uniform(0,1,(8,ni)).astype(np.float32)
    if ni==10:x[:,6:]=rng.uniform(-1,1,(8,4))
    (out.parent/"actor_test_vectors.json").write_text(json.dumps({"dims":actor.net.dims,"inputs":x.tolist(),"outputs":actor.act(x).tolist()},indent=2))
    print("Exported",out,"parameters",sum(v.size for v in p.values()),"bytes",sum(v.nbytes for v in p.values()))

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args();export(a.checkpoint,a.out)
