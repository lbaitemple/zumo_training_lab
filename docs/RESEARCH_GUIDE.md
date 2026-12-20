# Zumo MuJoCo PPO GPU V2

A separate, backward-compatible upgrade to the experimental Zumo 32U4 sumo
simulation. Two robots, planar MuJoCo rigid-body collisions, continuous left and
right motor commands, PPO actor/centralized critic, randomized CPU physics,
batched CUDA inference and gradient updates. The goal is **at least 90% wins
against a named fixed opponent on an independent test set**, not a guarantee.

## Windows 11 / RTX 4090: first run

Unzip into Downloads. There is one top-level project folder. If you already
have NumPy, MuJoCo and CUDA-enabled PyTorch in your Python environment, reuse it.

```powershell
cd "$HOME\Downloads\Zumo_MuJoCo_RL_GitHub"
Get-ChildItem train_gpu.py
python -m pip install -r requirements-gpu.txt
python -c "import numpy,mujoco,torch; print('CUDA:',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If torch is missing or CUDA prints False, use the official PyTorch install
selector (https://pytorch.org/get-started/locally/) to install a CUDA-enabled
Windows/Pip wheel in this same Python. The CUDA version printed by nvidia-smi
describes driver support, not whether PyTorch has CUDA. Use `python -m pip`
rather than an unrelated pip. The simulator itself uses CPU processes.
Python 3.12 is a good choice. If using an existing venv from V1, use that
venv's full Scripts\python.exe path for all commands instead of python.

### 1. Warm-start from YOUR previous best weights (recommended)

Check which weights actually exist:

```powershell
Get-ChildItem "$HOME\Downloads\Zumo_MuJoCo_PPO_GPU\artifacts" -Recurse -Filter best.npz
```

Replace the path below with your actual best.npz, for example rtx4090_run3.

```powershell
python train_gpu.py `
  --device cuda `
  --init "$HOME\Downloads\Zumo_MuJoCo_PPO_GPU\artifacts\rtx4090_run3\best.npz" `
  --phase target `
  --obs 10 --hidden 32 `
  --steps 5000000 `
  --envs 32 --workers 8 `
  --rollout 256 --minibatch 512 `
  --target-opponent random --target-mix 0.85 `
  --target-win-rate 0.90 --validation-trials 200 `
  --stop-at-target --out artifacts/v2_run1
```

If you don't have your own weight file, use
`--init policies/seed.npz` instead. The old example actor ships
with this repository and is not a 90%-verified policy. V1 example weights are NOT your personal
training results. Omit --init to train from scratch. Use --obs 6 --hidden 16
to keep the old actor size, or --reward v1 for legacy shaping (not an exact
reproduction of all old training hyperparameters; evaluation uses V2 rewards).
Widening an existing actor preserves initial deterministic motor outputs within
floating-point tolerance. It adds random hidden features with zero initial
contribution to existing outputs; all weights are then trainable. Shrinking an
NPZ actor is deliberately rejected. The critic starts fresh for --init because
the reward/observations may have changed.

### 2. True PPO checkpoint continuation

If you stop or do not meet the target, continue from the last completed update
using a trusted V2 .pt checkpoint. --steps is ADDITIONAL transitions.

```powershell
python train_gpu.py --device cuda --resume artifacts/v2_run1/latest.pt --steps 5000000 --stop-at-target
```

Same output directory and config are automatically reused, logs append. Do not
repeat --init. The .pt contains actor, critic, both Adam optimizer states,
counters, training configuration, validation-best actor, frozen opponent
pool, and random-number-generator states. MuJoCo episode state and in-flight
rollouts are not stored; resuming begins new matches with fresh sim seeds,
not a bit-for-bit continuation. CUDA and CPU states cannot promise identical
training trajectories. latest.pt is atomically replaced after each completed
update. For a new branching run from the validation-best full checkpoint:

```powershell
python train_gpu.py --device cuda --resume artifacts/v2_run1/best.pt --steps 5000000 --out artifacts/v2_branch --stop-at-target
```

Use a new directory when branching. best.pt is saved when validation improves.
If continuing into a different output and no new best occurs, the inherited
best.npz is retained, though a local best.pt may not exist yet. To change
configuration (learning rate, target, architecture, reward or curriculum), use
--init with the best NPZ and a new output; that resets critic and optimizer.

### 3. Full curriculum instead of random-only focus

```powershell
python train_gpu.py `
  --device cuda --init artifacts/v2_run1/best.npz `
  --phase auto --steps 15000000 `
  --envs 32 --workers 8 --rollout 256 --minibatch 512 `
  --target-opponent random --target-win-rate 0.90 `
  --validation-trials 200 --out artifacts/v2_curriculum
```

The phase progression is based on cumulative environment transitions, and
continues across .pt resume. Each match samples a fixed opponent, with a limited
population of historical frozen actor snapshots (up to 16). This is single
learner vs frozen opponent self-play, not simultaneous independent PPO agents.
Both sides are trained in alternating seat assignments. These are opponent and
reset curricula, not separately trained skill networks.

| Stage | Transitions | Training opponent mix |
|---|---:|---|
| approach | 500,000 | 85% idle / 15% random; easy head-to-head reset |
| pursuit | 1,000,000 | 20% idle / 65% random / 15% forward |
| push | 2,000,000 | 20% idle / 25% random / 50% forward / 5% rule; easy reset |
| competition | 5,000,000 | 5% idle / 25% random / 25% forward / 35% rule / 10% snapshots |
| selfplay | remaining | 2% idle / 18% random / 15% forward / 20% rule / 45% snapshots |

`--phase target --target-opponent random --target-mix .85` selects the target
85% of matches plus a mixed opponent distribution in the remaining 15%
(which can also select the target). The effective random opponent probability
is 88%. `--phase selfplay` emphasizes frozen policies right away. Other phases
can be selected individually. `--stage-steps 10000 20000 30000 50000` can shorten
the automatic curriculum for demonstrations. The automatic schedule is an
initial design, not optimized scientifically. A validation check occurs
before the first update so the initial policy is retained if training regresses.
Use --stop-at-target only if you want to terminate the curriculum early.

### 4. Independent evaluation and demonstration

```powershell
python evaluate_parallel.py `
  --checkpoint artifacts/v2_run1/best.npz `
  --opponent random --trials 500 --seed 490000 `
  --envs 16 --workers 8 --require-win-rate 0.90 `
  --out artifacts/v2_run1/test_random.csv
```

450/500 wins are necessary to meet the empirical 90% threshold. Draws count
against the win rate. The training-validation seeds default to 90000–90199
for 200 matches, so 490000 is separate. Do not re-tune repeatedly against this
test set; use a fresh seed set for a final evaluation. 450/500 is a point
estimate, not proof of a true underlying win probability above 90%.
If target not met, exit code 2 is intentional, not a software error.

```powershell
python evaluate_parallel.py --checkpoint artifacts/v2_run1/best.npz --opponent all --trials 100 --seed 390000 --out artifacts/v2_run1/test_all.csv
python demo.py --checkpoint artifacts/v2_run1/best.npz --opponent random
```

"all" reports separate idle, random, forward and rule-based results. A 90%
random-opponent result does not imply 90% against stronger players. To replay
a real evaluated match (requires that same checkpoint, opponent and domain
randomization; use --pick loss or draw to analyze failure):

```powershell
python replay_match.py --checkpoint artifacts/v2_run1/best.npz --matches artifacts/v2_run1/test_random_matches.csv --pick win --headless --out artifacts/v2_run1/win.html
Start-Process artifacts/v2_run1/win.html
```

Without --headless, launch MuJoCo viewer. demo.py --headless also generates
an HTML replay. demo.py uses no domain randomization (unlike evaluation by
default). Use replay_match.py for the actual randomized test match.

### 5. Export learned motor policy

```powershell
python export.py --checkpoint artifacts/v2_run1/best.npz --out artifacts/v2_run1/zumo_actor.h
```

Produces portable C++ float inference, storing weights in AVR PROGMEM when
compiled on AVR and standard const arrays otherwise; includes test vectors.
6-16-16-2 has 418 deterministic parameters (1,672 bytes), 10-32-32-2 has
1,474 (5,896 bytes), excluding two training-only log std parameters. This
is weight storage, not total program or SRAM usage. The larger actor requires
calibrated encoder speed and previous-command inputs and may exceed practical
32U4 timing or firmware space. Do not flash this header alone; connect and
calibrate sensors, motors and timing, include safety logic, benchmark runtime,
and consider an ESP32-S3 if required. It does not include a complete hardware
firmware or quantization.

## Observation and architecture

- 0–2: floor reflectance L/C/R (0 dark, 1 boundary)
- 3–5: simulated opponent proximity L/F/R (0 none, 1 near)
- 6–7: track speed estimates L/R from rigid-body velocities, normalised by
  MAX_SPEED=.30 m/s and clipped to [-1,1] (idealized encoders).
- 8–9: previous commanded motors L/R, [-1,1], before safety override/delay.
- Actor: 10 → 32 → 32 → 2, tanh hidden and bounded continuous output.
  Optional six inputs and configurable hidden width. During PPO the actor
  samples a Gaussian latent action, followed by tanh. Evaluation uses tanh
  of the mean, with no stochastic exploration.
- Critic: 24 → 64 → 64 → 1 for 10 inputs. Includes privileged two-robot
  pose/velocity state, not required during deployment.
- Default control tick 0.10 s, MuJoCo integrator tick 0.005 s, match time limit
  1,500 ticks (150 simulated seconds). Observation/actuation randomization
  includes motor gains, traction, sensor noise and occasional one-tick delay.
  Floor shield overrides positive mean motion on white boundary, BUT cannot
  guarantee safety. Motor model approximates differential-track traction.
  The arena and robot geometry are not calibrated to the physical robot.

## V2 reward

Terminal +20 win, -20 loss, -5 draw at simultaneous exit; a timeout adds -5
to the last shaped step. Signed progress rewards reduce out-and-back loops.
Nonterminal terms (per control step; sum clipped to [-1,1]):

| Term | Coefficient |
|---|---|
| Time penalty | -0.025 |
| Change in heading cosine toward opponent | +0.35 |
| Decrease in separation (meters), scaled by heading | +3 |
| Opponent radial outward displacement during forward-facing contact | +15 |
| Forward-facing sustained contact bonus | +0.015 |
| Increase in own radial distance beyond 0.30 m (signed) | -10 |
| Own radius > 0.40 m | -0.06 |
| Differential track command magnitude | -0.008 |

These are initial coefficients scaled for this simulation, not a proven
optimum. Win rate (not shaped reward) selects the best model. Review contact
rate, draws and replay before tuning: high draws plus high contacts suggests
a pushing stalemate; low contact indicates search/approach problems.

## Logs and testing

- training.csv: phase, match outcomes, PPO losses/KL, throughput.
- validation.csv: repeated fixed-seed evaluation, win rate, draws, contact rate.
- best.npz: best validation actor (deployment/evaluation).
- latest.npz: last completed update actor.
- latest.pt / best.pt: trusted V2 training checkpoints.
- target.npz: actor that met validation threshold (if created).
- config.json / run.json: settings and training summary.
- checkpoints/: historical actor NPZs.

Run tests and a short smoke test:

```powershell
python -m unittest discover -s tests -v
python train_gpu.py --device cuda --init policies/seed.npz --steps 4096 --envs 4 --workers 2 --rollout 64 --minibatch 128 --validation-trials 8 --out artifacts/quick_test
```

Run with --device cpu if CUDA is unavailable. Only inference and PPO gradients
are on GPU; physics, observations and historical opponent inference are CPU.
Use nvidia-smi -l 1 for GPU monitoring. Increase envs/workers only after
checking actual CPU/RAM capacity and measured throughput. GPU utilization can
be low with this small model and CPU simulation bottleneck.

## Verification status

See V2_TEST_RESULTS.md for the actual CPU test results. Seven tests passed; the short training example retained the initial best (73.3% fixed validation, 79/100 independent random-opponent matches). No 90% result or Windows/CUDA/hardware verification is claimed.
