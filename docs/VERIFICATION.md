# Local verification of GitHub-ready repository

Executed on Linux with Python 3.12.16, MuJoCo 4.2.0, NumPy 2.3.5 and
PyTorch 2.16.0+cpu.

- Seven unit/integration tests passed, including actor widening, MuJoCo
  observations and worker process, actor/PPO conversion and update, stage
  selection, evaluation accounting, and C++ header export.
- The end-to-end smoke CLI trained 512 transitions, resumed the full
  checkpoint for 128 more (640 cumulative), evaluated four matches, produced
  a C++ header, and generated a matched HTML replay. Outcome counts were
  checked. This was not a performance benchmark.
- The manual Actions experiment entry point was run locally with 128
  transitions, 2 arenas, 2 workers and four independent test matches.
  It evaluated the baseline and trained best on matched seeds, exported
  and generated a replay. Both policies won 2/4, lost 0/4, drew 2/4;
  its deliberately strict 100% performance target returned status 2,
  while preserving test.json, CSVs, checkpoints and summary.md. This
  small experiment is not evidence of improvement or final win rate.
- All three workflow YAML files parsed as mappings, with the intended
  triggers and jobs. A Git staging check confirmed hidden workflow files
  and seed.npz were included while runs/ and checkpoints were ignored.

The GitHub runner jobs have not been executed remotely. Windows, Apple
Metal/MPS and Nvidia CUDA execution were not tested in this CPU-only session.
Real-hardware inference timing and sensor calibration are also unverified.
Use GitHub CI after upload to validate the cross-platform paths.
