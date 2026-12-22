# Zumo RL Training Lab · Browser-first

**[Quick start: publish, import, train and export](BROWSER_QUICKSTART.md)** also covers exact GitHub upload commands and the new tested-policy ZIP export.

**[Compact actor architecture selector](ARCHITECTURE_V6.md):** select 4 × 4, 8 × 8, 16 × 16, or 16 × 32 before training.

## 1. Open the lab

The site is prebuilt under `docs/lab/`. The repository root contains the Python
training and evaluation code. On a Mac, after unzipping:

```bash
cd ~/Downloads/zumo_training_lab-main
python3 -m http.server 8000 --directory docs
```

Open **http://localhost:8000/** (not file://). Use Chrome or Edge for WebGPU if
available; CPU works without WebGPU. The site is static and does not send your
checkpoints or reward edits to a training server. The browser does not have
permission to launch your Mac terminal. The Mac tab generates commands for you
to run locally.

## 2. Browser workflow

1. Press **Play match** or **Step**. The learner and opponent are represented
   in a circular arena. The overhead visualization uses actual MuJoCo state,
   sensor values and continuous motor commands.
2. Choose an opponent: random, idle, forward, rule, or the fixed bundled seed
   actor. The browser opponent is fixed (not simultaneous two-policy learning).
3. Set the desired winning rate, such as 90%. The goal is empirical
   wins / completed matches, with draws included in the denominator.
4. Select Balanced or Finish matches, or edit each numeric coefficient. The
   finishing preset is a hypothesis for reducing draws, not a verified solution.
   Reward changes preserve the actor and initialize a new critic and Adam.
5. Select CPU or Auto/WebGPU; choose transitions, arenas, PPO epochs and learning
   rate. Arenas are stepped sequentially in a background worker. The browser is the primary training workflow; native M3 training is optional for larger experiments.
6. Press **Train / continue**. Each validation round runs exactly 500 matches
   using a separate seed block. The same frozen actor must pass three
   consecutive rounds at the selected target (450/500 each at 90%).
   Failure resets the streak and resumes PPO. Training blocks automatically
   repeat until qualification or manual Pause. Changing the reward, opponent,
   or target resets qualification. Pausing retains committed PPO updates.
7. Choose independent test settings, for example 500 matches, seed 490000.
   Run the test. Report wins, losses, draws, contact and Wilson 95% interval.
   For repeated experiments use a fresh, unseen final-test seed (e.g. 590000).
   A 90% empirical win rate is not a guarantee of 90% real-world success.
8. Download latest.npz, best.npz (best single-round candidate), or
   champion.npz (three-round qualified actor). Use the independent test of that exact actor. Download
   Browser checkpoint (.json) to retain actor, critic, reward settings and
   counters. Adam moments and RNG state are not serialized; a loaded browser
   checkpoint is a continuation with a fresh optimizer and fresh qualification streak, not a bitwise resume.
   The site does not automatically persist files: download before closing. After any completed independent test, click Export tested policy (.zip) to save the exact tested actor, performance report, C++ header and Arduino inference self-test.

Browser observation: three floor sensors, three simulated IR directions,
two estimated track velocities, two previous commands. The bundled actor
is 10 → 32 → 32 → 2 with tanh hidden layers and two continuous motor actions
in [-1,1]. The critic observes 24 inputs including privileged robot pose
and velocities. Six-input legacy actor archives can be loaded. Browser
NPZ support is for the Zumo format W0,b0,W1,b1,W2,b2,logstd, float32, row-major.
NPZ does not store reward, critic or optimizer. The simulation is approximate:
planar chassis model, randomized gain/traction/latency/observation noise,
shielded forward motion near the rim; physical hardware is not validated.
Browser PRNG, version and optimizer differ from native Python, so results
are not expected to match seed-for-seed. Use independent native tests for
a policy intended for native deployment.

## 3. Native M3 / M3 Max

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python scripts/install.py --device cpu
python scripts/verify.py --device cpu
python scripts/smoke.py --device cpu
```

For experimental Metal optimization, run the verification and smoke test with
`--device mps`. Physics remains CPU-based. The actual Apple hardware has not
been tested by this release; benchmark CPU versus MPS on your machine.

### Start from your earlier policy and change reward weights:

```bash
python train.py \
  --device mps \
  --init artifacts/run_m3_v3/latest.npz \
  --steps 1000000 --envs 16 --workers 8 \
  --phase target --target-opponent random --target-win-rate 0.90 \
  --reward v2 --reward-weights '{"win_bonus":30,"loss_penalty":30,"draw_penalty":10,"push":25,"contact_bonus":0,"stall_penalty":0.03}' \
  --validation-trials 100 --out runs/m3_v4 --stop-at-target
```

Use `--device cpu` if MPS fails. Replace the input checkpoint with your actual
file path (including a browser-exported actor) and use an unused output folder.
A new critic and optimizer are initialized because rewards have changed.
Full resume, preserving the saved training setup:

```bash
python train.py --device mps --resume runs/m3_v4/latest.pt \
  --steps 1000000 --target-win-rate 0.90 --out runs/m3_v4
```

Native full resume expects a compatible V2 .pt checkpoint. Only load trusted
checkpoints. Do not pass modified training settings to --resume; use --init
with an actor NPZ instead. The target is a reporting / early-stop threshold,
not an automatic change to the reward function.

```bash
python test.py --checkpoint runs/m3_v4/best.npz \
  --opponent random --trials 500 --seed 590000 \
  --require-win-rate 0.90 --out runs/m3_v4/test_random.csv
```

Exit code 2 means the requested target was not met—not a Python crash.
Inspect the exported CSV in the Mac tab; for matching mean-return comparisons
pass the same reward coefficients to the evaluator. For a deterministic replay:
```bash
python demo.py --checkpoint runs/m3_v4/best.npz --opponent random \
  --headless --out runs/m3_v4/replay.html
open runs/m3_v4/replay.html
```

## 4. Publish with GitHub Pages

To publish a new repository using GitHub CLI (if installed and authenticated):

```bash
git init -b main
git add .
git commit -m "Add Zumo browser and Mac M3 training lab"
gh repo create zumo-training-lab --public --source=. --remote=origin --push
```

A public repository is visible to everyone; check that there are no private
files/weights before publishing. For existing repository `zumo_mujoco`, copy
`docs/index.html`, `docs/.nojekyll`, `docs/lab/`, `docs/BROWSER_LAB.md` and
the `web/` source folder (excluding node_modules) into the existing checkout.
Review the bundled Python updates separately before replacing modified files.
Check in the browser seed NPZ exceptions in .gitignore. Then commit/push.
Enable **Settings → Pages → Deploy from a branch → main → /docs**.
The URL depends on the repository name: for lbaitemple/zumo-training-lab,
https://lbaitemple.github.io/zumo-training-lab/ once deployed.

## 5. Rebuild after JavaScript changes

Node 20.19+ or 22.12+; newer supported versions also work.
```bash
cd web
npm ci
npm run build
cd ..
git add web docs/lab
git commit -m "Update interactive training lab"
git push
```

The Vite build uses relative asset URLs for project GitHub Pages and prepackages
the single-thread WASM. No external CDN or cross-origin isolation header is
required. GitHub Actions training can still be configured in the existing
workflow; see ACTIONS_CONTROLS.md. The website itself does not dispatch those
jobs or run the native program.

## Third-party packages

- MuJoCo 4.2.0 / @mujoco/mujoco (Apache-2.0): https://github.com/google-deepmind/mujoco
- TensorFlow.js 4.22.0 and WebGPU backend (Apache-2.0): https://github.com/tensorflow/tfjs
- fflate 0.8.4 (MIT): https://github.com/101arrowz/fflate
- Vite 7.3.1 (MIT; build-only): https://github.com/vitejs/vite

See package-lock.json and bundled third-party notices for dependency versions.
