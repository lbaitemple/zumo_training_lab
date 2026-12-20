# GitHub Actions reward editor and checkpoint continuation

Open your existing Zumo GitHub repository → **Actions** → **Train and test - hosted CPU** (or the private RTX 4090 workflow) → **Run workflow**. This is the native Actions form, not a separate GitHub Pages website. The fields appear after the updated workflows are pushed to the default branch.

## Workflow fields

| Field | Meaning |
|---|---|
| steps | Additional environment transitions (CPU max 100,000) |
| phase | target, auto, or selfplay; inherited from checkpoint on full resume |
| opponent | Benchmark/training target; inherited on full resume |
| target | Desired empirical win rate as a decimal, e.g. 0.90 or 0.95 |
| trials / seed | Independent performance test count / seed |
| validation_trials | Training-validation match count; inherited on full resume |
| reward_profile | inherit, default, finishing |
| reward_weights | Optional JSON object of numeric coefficient overrides |
| checkpoint_mode | seed, warmstart_best, warmstart_latest, resume_best, resume_latest |
| source_run_id | Numeric Actions run ID from an earlier training run URL; blank for seed |
| source_artifact | zumo-cpu-experiment or zumo-gpu-experiment, matching the previous workflow |
| stop_at_target | End training once the best validation meets target; independent test still runs |

GPU workflow also has parallel arenas and CPU worker counts; these are inherited on full resume.

## Edit the reward function without touching Python

The configurable reward is the V2 objective. The "inherit" profile starts with the prior run's coefficients when loading a checkpoint, or the original V2 defaults for a seed run. "default" resets to the original coefficients; "finishing" is a proposed preset with more emphasis on pushing and fewer draws. Enter JSON overrides on top of the selected profile. Leave `{}` for no overrides.

Example to try against the many-draw problem:

```json
{"push": 25, "draw_penalty": 10, "contact_bonus": 0, "stall_penalty": 0.03}
```

The preset `finishing` uses these four changes plus win_bonus=30 and loss_penalty=30. It is experimental; no win-rate improvement has been demonstrated.

All configurable fields are positive/nonnegative magnitudes; penalty fields are subtracted. Unknown keys, strings, booleans, non-finite values, duplicated fields and negative magnitudes are rejected. Terminal magnitudes range 0–1000; per-step magnitudes range 0–100. Nonterminal shaping still clips to [-1,1] before the timeout penalty. These bounds are for numeric validation, not a guarantee that every coefficient is scientifically sensible.

| Field | Original V2 | What it does |
|---|---:|---|
| win_bonus | 20 | Reward winning ring-out |
| loss_penalty | 20 | Penalty losing ring-out |
| draw_penalty | 5 | Penalty for simultaneous exit or time-limit draw |
| time_penalty | 0.025 | Penalty per nonterminal control step |
| heading | 0.35 | Reward change in facing alignment |
| approach | 3 | Signed distance progress toward opponent |
| push | 15 | Signed outward opponent displacement during forward contact |
| contact_bonus | 0.015 | Small bonus while pushing in contact |
| boundary_progress | 10 | Penalty for approaching own outer boundary (signed change; safe retreat gives positive progress) |
| edge_penalty | 0.06 | Extra penalty near ring boundary |
| turn_penalty | 0.008 | Penalty on motor differential |
| stall_penalty | 0 | Additional penalty for forward contact with opponent radial progress < 1 mm per control step |

Terminal win/loss rewards are independent of shaping. A timeout includes the final shaped step minus draw_penalty. Win/loss/draw definitions, robot geometry, motor model, boundary safety shield, and arena size are unchanged by reward edits. This release sets the match limit to 150 simulated seconds. The evaluator selects a winner from physical match outcomes, not accumulated reward. These knobs cannot relabel a draw as a win.

## Continue from the previous training run

A previous run may have *failed* because its test was below target. The artifact step still uploads results on an ordinary gate failure.

1. Open the previous Actions run page; note the numeric ID after `/actions/runs/` in the browser URL. For example, a URL ending `/actions/runs/123456789` has run ID `123456789`. This is an illustrative ID, not a real run.
2. Confirm the old run has an unexpired artifact named `zumo-cpu-experiment` or `zumo-gpu-experiment`. It contains a train/ directory with the NPZ/PT files and config.json.
3. Start a new manual workflow and select its run ID and matching artifact. No manual checkpoint download/upload is necessary.
4. Choose the checkpoint mode. Previous artifacts are read using a read-only GitHub Actions token. The source must be a completed manual training workflow on the same repository's trusted default branch; failed win-rate gates are accepted. Cross-repository/fork/PR sources are rejected. Artifacts from the earlier V2 repository are compatible because this upgrade migrates missing reward coefficients to defaults.

| Mode | Starts from | PPO optimizer/critic | Use when |
|---|---|---|---|
| seed | bundled seed.npz | fresh | First run |
| warmstart_best | parent's best.npz | fresh | **Changing reward, opponent or curriculum**, or prefer best validated actor |
| warmstart_latest | parent's latest.npz | fresh | Fine-tune last actor with new settings |
| resume_best | parent's best.pt | restored | Resume the update selected by validation |
| resume_latest | parent's latest.pt | restored | **Continue same training objective** from last completed update |

A full resume restores actor, critic, both optimizers, counters, opponent pool and RNG state but begins new simulator episodes. Full resume inherits training settings (phase, opponent, envs, workers, validation trials and reward). It still allows changing desired win rate, additional step budget, independent test seed/trials and whether to stop early. If you change reward coefficients while selecting full resume, it stops with an explanatory error; use warmstart_best instead so the critic is trained for the new objective. Full best PT is copied into a new experiment if the parent provides a matching best checkpoint; if absent, use warmstart_best or resume_latest. Missing/expired artifacts cannot be restored from a run ID.

## Recommended first experiment for your 79% result

| Input | Value |
|---|---|
| steps | 100000 (hosted CPU) |
| phase / opponent | target / random |
| target | 0.90 |
| trials / seed | 500 / 590000 (choose an unseen seed range) |
| validation_trials | 100 |
| reward_profile | finishing |
| reward_weights | {} (or a numeric JSON object) |
| checkpoint_mode | warmstart_best |
| source_run_id | your prior run ID |
| source_artifact | zumo-cpu-experiment |
| stop_at_target | true or false |

A 90% target means at least 450 wins out of 500. Draws are nonwins. Early stopping uses validation on a separate seed set; it can still fail the independent test. Do not repeatedly tune on the same final test seeds. A larger reward or longer training run is not a guarantee of success.

To continue with the same rewards instead, select `resume_latest`, `inherit`, `{}`, and the previous run. You may raise/lower target. If the last network regressed and the best.pt exists, `resume_best` begins from that validated best update instead.

## CLI equivalent (already authenticated)

Example, replace RUN_ID with the actual numeric run ID:

```bash
gh workflow run train-cpu.yml -f steps=100000 -f target=0.90 -f trials=500 -f seed=590000 -f reward_profile=finishing -f checkpoint_mode=warmstart_best -f source_run_id=RUN_ID -f source_artifact=zumo-cpu-experiment
```

Alternatively, for a full resume:

```bash
gh workflow run train-cpu.yml -f steps=100000 -f target=0.95 -f checkpoint_mode=resume_latest -f source_run_id=RUN_ID -f source_artifact=zumo-cpu-experiment -f reward_profile=inherit
```

Local trainer supports the same weight configuration without GitHub:

```bash
python train.py --device cuda --init old_run/best.npz --reward-weights '{"push":25,"draw_penalty":10,"contact_bonus":0,"stall_penalty":0.03}' --target-win-rate 0.90 --steps 1000000 --out runs/finishing
python train.py --device cuda --resume runs/finishing/latest.pt --steps 1000000 --target-win-rate 0.95
```

## Artifacts and traceability

Each experiment records the source run ID/checkpoint, reward profile and full coefficients, desired rate, test and validation seeds, and relevant configuration in experiment.json and reward_weights.json. The trainer also saves reward_weights.json plus config.json and .pt checkpoint metadata. The baseline is the actual starting actor (rather than always the bundled seed); the test actor is the best validation actor. Both use the same evaluation reward coefficients and independent match seeds.

The Actions artifact remains available for 14 days under the current workflow policy; download valuable checkpoints for longer retention. Ordinary target failure exits with status 2 but still saves results. A workflow timeout, cancellation or download/installation error may prevent artifact creation. GitHub Actions does not access your computer's GPU unless the dedicated private runner has been configured.

References: [cross-run artifact downloads](https://docs.github.com/en/actions/tutorials/store-and-share-data), [manual workflow inputs](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax).


## Local verification for this update

Linux CPU, Python 3.12, PyTorch 2.16.0+cpu, MuJoCo 4.2.0:

- 11 automated tests passed, including reward defaults/inheritance, changed push/stall reward, timeout reward versus unchanged draw result, and source-run metadata validation.
- Restored a pre-update V2 checkpoint with no reward coefficient metadata; cumulative transitions advanced 128 → 256, including optimizer/critic state.
- Warm-started from old best.npz with finishing profile and push=27; effective configuration was stored consistently in the trainer, checkpoint and test outputs.
- Subsequent full resume retained custom coefficients and advanced 128 → 256; raising/changing numerical reward during full resume was correctly rejected.
- Updated target and early-stop handling verified, including output checkpoint preservation when the validation target was already met.
- A tiny seed run intentionally failed its 100% win-rate criterion (2/4 wins), returned code 2, and produced artifacts, reward config, header and replay. These tiny runs are software tests, not training-performance evidence.
- Both updated workflow YAML files parsed, and the patch applied to a clean copy of the earlier GitHub-ready repository. The actual GitHub API download step, macOS and CUDA execution have not been run remotely in this session.
