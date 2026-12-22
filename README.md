> **Dashboard v6:** [compact actor guide](docs/ARCHITECTURE_V6.md) — train fresh 4 × 4, 8 × 8, 16 × 16 and 16 × 32 actors, or widen a trained actor while preserving its initial policy.

> **Dashboard v4:** browser training requires three consecutive 500-match passes on a frozen actor, default 90%. Training auto-continues after failures. See [qualification and update guide](docs/QUALIFICATION_V4.md).

# Browser-first Zumo Training Lab

Open the published GitHub Pages URL, or serve the prebuilt docs folder locally. Browser training is the default and does not require Python or PyTorch. See **[Browser quick start: upload, import, train and export](docs/BROWSER_QUICKSTART.md)**. Native training in the remaining sections is optional.

# Zumo MuJoCo RL — Train, test, deploy

A compact Physical AI teaching and research repository for two Zumo-style
sumo robots, modeled after the **install → baseline → PPO fine-tune → test →
export** lab sequence used in the Mini Pupper V4 training workshop. This is
an independent simulator/toolchain, not a Pololu product or a copy of the
Mini Pupper implementation.

**Training objective:** 90% empirical wins in a named, independently seeded
simulator benchmark. The included seed is not a 90%-verified champion.
The simulation has an approximate planar differential-track model; real-world
motor/sensor calibration and hardware safety still need validation.

| Component | Design |
|---|---|
| Simulator | MuJoCo rigid-body chassis contacts, CPU workers |
| Actor | 10 → 32 → 32 → 2 by default; continuous left/right motor commands |
| Critic | 24 → 64 → 64 → 1, centralized privileged state |
| Training | PyTorch PPO, curriculum, frozen historical opponent pool |
| Devices | NVIDIA CUDA, CPU, experimental Apple Metal/MPS |
| Evaluation | deterministic actor; independent seeds; wins/losses/draws |
| Robot export | portable float C++ inference + test vectors, AVR flash support |

## 1. Install and verify

Python 3.12 recommended. If you already have a working Python environment
from V2, reuse it; run the verification command in that exact interpreter.

**Windows PowerShell, NVIDIA GPU**:

```powershell
cd "$HOME\Downloads\Zumo_MuJoCo_RL_GitHub"
python -m pip install -r requirements.txt
python scripts/verify.py --device cuda
```

If CUDA is unavailable, install the CUDA PyTorch wheel from the
[official PyTorch install selector](https://pytorch.org/get-started/locally/)
using `python -m pip` in the same environment. The CUDA number in
`nvidia-smi` is driver support, not proof that the installed torch has CUDA.
For a new venv, use `py -3.12 -m venv .venv` if the Python launcher is available,
then use `.\.venv\Scripts\python.exe` for every Python command. For a CPU-only
install, use that Python to run `scripts/install.py --device cpu`.

**Mac M3 Max or Linux CPU**:

```bash
cd Zumo_Browser_Training_Lab
python3.12 -m venv .venv
source .venv/bin/activate
python scripts/install.py --device cpu
python scripts/verify.py --device cpu
```

Optional experimental Apple GPU: `python scripts/verify.py --device mps`,
then `python scripts/smoke.py --device mps`. If both pass, use
`--device mps` in training. MPS is not tested here; CPU is the reliable
starting choice for these tiny networks. MuJoCo physics remains CPU-only.
`--device auto` uses CUDA if available, otherwise CPU; choose MPS explicitly.

## 2. Run software checks and baseline evaluation

```bash
python -m unittest discover -s tests -v
python scripts/smoke.py --device cpu --out runs/smoke
python evaluate.py --checkpoint policies/seed.npz --opponent random --trials 100 --seed 390000 --out runs/baseline.csv
```

The smoke test trains, resumes, evaluates, exports and replays a short match;
it does not require 90% wins. It is a software check, not a performance claim.
To see the baseline in MuJoCo (on macOS use `mjpython` from the installed venv
for the GUI viewer):

```bash
python demo.py --checkpoint policies/seed.npz --opponent random --headless --out runs/baseline.html
```

Open the HTML file in your browser, or omit `--headless` on supported viewers.

## 3. Fine-tune PPO

Use the included seed or replace it with **your own actual previous best.npz**
(e.g. from the earlier RTX 4090 V2 or a compatible Mac checkpoint). If the
checkpoint has 6 or 10 input features, two hidden layers and two outputs in
the V1/V2 NPZ format, the trainer can reuse and widen the actor. It will reject
incompatible shapes or weight-preserving shrinking. To train a new compact
actor from scratch, omit `--init` and set independent hidden widths:

```bash
python train.py --device cpu --hidden-layers 4 4 --steps 1000000 --out runs/actor_4x4
python train.py --device cpu --hidden-layers 8 8 --steps 1000000 --out runs/actor_8x8
python train.py --device cpu --hidden-layers 16 16 --steps 1000000 --out runs/actor_16x16
python train.py --device cpu --hidden-layers 16 32 --steps 1000000 --out runs/actor_16x32
```

To fine-tune an exported compact NPZ without widening, use matching
`--obs` and `--hidden-layers H1 H2` with `--init path/to/actor.npz`.
The original `--hidden N` flag remains valid for two equal-width layers.
The Mac workflow tab can generate these commands.

**Windows RTX 4090** (single-line command works in PowerShell):

```powershell
python train.py --device cuda --init policies/seed.npz --phase target --steps 5000000 --envs 32 --workers 8 --target-opponent random --target-win-rate 0.90 --validation-trials 200 --stop-at-target --out runs/rtx4090
```

**Mac M3 Max**, using CPU for initial training:

```bash
python train.py --device cpu --init policies/seed.npz --phase target --steps 1000000 --envs 16 --workers 8 --target-opponent random --validation-trials 100 --out runs/m3
```

For the Mac use `--device mps` only after verifying and smoke-testing MPS.
Use `--phase auto --steps 15000000` for the full five-stage curriculum.
Use a fresh output directory, and omit `--stop-at-target` if you want all stages.
Train.py is an alias for the same trainer as train_gpu.py. The update count is
based on environment/control transitions, not gradient epochs.

For **true continuation** (same settings, additional transitions; omit
`--init`):

```bash
python train.py --device cuda --resume runs/rtx4090/latest.pt --steps 5000000 --stop-at-target
```

Use the appropriate device and path on Mac. Full checkpoints restore actor,
critic, optimizers, curriculum counters, random generator states and opponent
pool; new simulation episodes start on resume. To change the reward,
learning rate, network or curriculum, warm-start with `--init` and a new
directory (fresh PPO critic and optimizer). Do not unpickle untrusted .pt files.

## 4. Test the trained actor

Training's repeated validation selects `best.npz`. Use a separate seed for
the final test. If a publicly shared benchmark becomes part of tuning, change
the seed for your final assessment.

```bash
python test.py --checkpoint runs/rtx4090/best.npz --opponent random --trials 500 --seed 490000 --require-win-rate 0.90 --out runs/rtx4090/test_random.csv
python scripts/score.py runs/rtx4090/test_random.csv
```

450 or more wins out of 500 meets the empirical 90% goal. Draws are nonwins.
Exit code 2 means **TARGET NOT MET**; metrics are still written. It is not
a Python crash. `evaluate.py` is the non-gating evaluator; `test.py` applies
the 90% threshold by default. Test against several baselines:

```bash
python evaluate.py --checkpoint runs/rtx4090/best.npz --opponent all --trials 100 --seed 590000 --out runs/rtx4090/test_all.csv
```

Compare paired baseline vs trained results using the same opponent and seed,
but don't use the final test as an optimization target:

```bash
python evaluate.py --checkpoint policies/seed.npz --opponent random --trials 100 --seed 390000 --out runs/baseline.csv
python evaluate.py --checkpoint runs/rtx4090/best.npz --opponent random --trials 100 --seed 390000 --out runs/rtx4090/benchmark.csv
python scripts/score.py runs/baseline.csv runs/rtx4090/benchmark.csv
```

## 5. Replay and export

```bash
python replay_match.py --checkpoint runs/rtx4090/best.npz --matches runs/rtx4090/test_random_matches.csv --pick win --headless --out runs/rtx4090/win.html
python replay_match.py --checkpoint runs/rtx4090/best.npz --matches runs/rtx4090/test_random_matches.csv --pick draw --headless --out runs/rtx4090/draw.html
python export.py --checkpoint runs/rtx4090/best.npz --out runs/rtx4090/export/zumo_actor.h
```

A replay only exists if that outcome occurs; choose `--pick any` when unsure.
Keep the same checkpoint, simulator version and randomization settings. The
header is just inference, not firmware. Calibrate the real sensors/encoders
and motors and implement safety control before deployment to your Zumo 32U4.

## 6. GitHub Actions
The updated Run workflow form allows editing reward coefficients, choosing
the win-rate target and restoring checkpoints from another Actions run.
See [docs/ACTIONS_CONTROLS.md](docs/ACTIONS_CONTROLS.md) for field descriptions
and examples. Use warmstart when changing rewards; use full resume for the
same objective. The finishing preset is experimental.


After pushing the repository (including hidden .github/workflows):

| Workflow in Actions tab | Purpose |
|---|---|
| Zumo CI - software tests | Automatic push/PR tests on Ubuntu, Windows, macOS. No win-rate requirement. |
| Train and test - hosted CPU | Manual, small experiment on GitHub CPU: training plus independent paired baseline/test and threshold gate. |
| Train and test - private RTX 4090 runner | Manual on your dedicated private Windows GPU runner, if configured; same benchmark and gate. |

Actions uploads checkpoints, training and validation CSVs, baseline/test CSVs,
test JSON, summary, inference header and replay HTML. A failed performance gate
is intentionally reported as a failed job, but the artifacts are still
uploaded after an ordinary threshold failure. Runner interruption/timeouts may
prevent upload. Hosted-runner minutes/storage can count toward your plan quota.
The CPU workflow caps training at 100,000 transitions; use your workstation or
a dedicated GPU runner for serious training. Running Actions locally is not
required: the exact same commands work from the cloned project.

See [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md) for publishing, GitHub Actions
and private runner setup. See [docs/LECTURE_LAB.md](docs/LECTURE_LAB.md) for the
ordered student lab. [docs/RESEARCH_GUIDE.md](docs/RESEARCH_GUIDE.md) documents
the architecture and rewards.

## Files and data

- policies/seed.npz — small example actor; see its provenance.
- models/sumo.xml — MuJoCo physical plant.
- environment.py — observation, motor mapping, reward, terminal conditions.
- ppo.py / gpu_ppo.py — deterministic actor and PPO/GAE.
- curriculum.py / sim_pool.py — opponent stages and physics worker processes.
- train.py / evaluate.py / test.py — primary lab interfaces.
- tests/ and scripts/smoke.py — software verification.
- runs/ and artifacts/ — ignored generated outputs; keep checkpoints private
  or publish selected/reviewed outputs as releases or Actions artifacts.

No upstream Mini Pupper assets are copied. Decide the license and repository
visibility before public release. This package has not been published to
GitHub yet. A short CPU run in the prior V2 version attained 79/100 held-out
random-opponent wins, not 90%; do not claim V2 is already a 90%-winning policy.

For repository-specific checks, see [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Interactive GitHub Pages training lab (Mac M3 + browser)

This version also includes the complete browser application and its prebuilt
static site. See [Browser and Mac M3 lab guide](docs/BROWSER_LAB.md).

- Open locally: from the repository root run `python3 -m http.server 8000 --directory docs`
  and visit http://localhost:8000/ .
- Publish the repository, then in **Settings → Pages** choose **Deploy from a branch**,
  **main**, **/docs**. No JS build is needed to publish the included site.
- The browser app uses MuJoCo WebAssembly, a CPU physics worker and TensorFlow.js PPO
  (CPU or optional WebGPU). For longer training use the Mac native command generator.
- Import/export portable actor NPZ files. A browser checkpoint JSON retains actor,
  critic, reward configuration and counters; it restarts Adam. The native .pt
  checkpoint restores the native trainer's full state, and remains Python-only.
- Browser and native evaluations use different RNG implementations and must each be
  independently tested. A validation snapshot is not proof of target wins.

**Match rule update:** 2:30 maximum (150 simulated seconds, 1,500 control
steps). Ring-outs terminate early; timeout is a draw. The browser Reward
monitor records the actual reward and signed components every displayed-arena
step, with cumulative return, step inspection and CSV download. Retrain and
independently evaluate prior actors under the new horizon; previous 20-second
validation records are not comparable. Legacy JSON preserves the actor only
for this horizon change; native old checkpoints must be warm-started via NPZ.
