# V2 verification results

Executed in a Linux CPU-only environment with Python 3.12, NumPy 2.3.5,
MuJoCo 4.2.0 and PyTorch 2.16.0+cpu. CUDA/Windows and real Zumo hardware were
not available for validation.

## Automated tests

Seven unit/integration tests passed: V1-to-V2 actor widening and NPZ round-trip,
extended observation compatibility, CPU Torch actor and PPO update, spawned
MuJoCo worker shapes, stage selection, serial-parallel actor/evaluation
compatibility on paired seeds, dynamic C++ export. The CUDA update branch is
only executed if a CUDA device is present. The example C++ header was compiled
on the host and compared to eight Python test vectors; maximum absolute
inference error was about 5.25e-7. No AVR/ESP32 build or motor test was done.

## CPU training and resume example

The included example is intentionally short, not a finished competition policy.

- Initial actor: bundled V1 GPU example best actor, widened to 10–32–32–2.
- Trained 32,768 transitions, then resumed latest.pt for 2,048 more (34,816
  cumulative). Both optimizers/critic were restored and counters continued.
- Fixed validation: 30 matches versus random opponent; seed 90000.
- A separate smoke test exercised all five curriculum stages using tiny
  128-transition stage lengths, with two-match validations for code coverage.
  A two-match result is NOT evidence of competition performance; the smoke
  checkpoint is not included.

| Checkpoint | Validation wins | Draws | Losses |
|---|---:|---:|---:|
| Widened initial actor | 22/30 (73.3%) | 7 | 1 |
| 8,192 transitions | 20/30 (66.7%) | 9 | 1 |
| 16,384 transitions | 20/30 (66.7%) | 9 | 1 |
| 24,576 transitions | 22/30 (73.3%) | 8 | 0 |
| 32,768 transitions | 20/30 (66.7%) | 8 | 2 |
| 34,816 transitions, resumed | 17/30 (56.7%) | 13 | 0 |

The initial widened actor remained the selected best (ties retain earlier
checkpoint). **This short V2 test did NOT improve the best validation win rate.**
It is not evidence that a long run will reach 90%.

## Held-out evaluation (best actor)

Random opponent, 100 matches, seed range 290000–290099: 79 wins, 1 loss,
20 draws, 100% contact rate. 79% win rate: **target not met**. Evaluation
exited with status 2 as intended. Both win and draw match replays were
regenerated and verified to match their CSV labels.

Example failure: replay seed 290001, learner B, reached the 200-step timeout.
In the second half of this one match, the learner had contact on 76% of
ticks, and its front floor sensors reported white boundary (>0.65) on 29%
of ticks; reverse applied motor command occurred on 29% of ticks. The
opponent's maximum center radius was 0.491 m (exit threshold 0.50 m).
This suggests a near-edge pushing stalemate in this particular match,
not failure to find the opponent. Examine a wider sample of draws before
changing the reward or shield. Retain boundary safety; an option for future
research is to teach approach from another angle near the edge.

Logs, checkpoint files, portable actor header, held-out CSV and HTML replays
are under artifacts/cpu_example/. The selected best.npz is a widened V1
actor, not a newly improved V2 actor; latest.npz is the final trained V2
actor. Use your personal V1 best.npz as --init on Windows.


This document describes the preceding V2 distribution. The GitHub-ready repository includes the example seed only, not those prior run artifacts. Generate new runs locally or via Actions.
