# Zumo Physical AI — Short student lecture / hands-on commands

**Goal:** understand policy learning and compare a pre-trained seed actor to a
new PPO policy. This is a classroom MuJoCo sumo lab; high win rate takes extra
training and is not promised for a short lab.

## Lecture: state, action, reward, policy

- State observed by actor: three floor sensors, three IR proximity values,
  two idealized track speed estimates, two previous motor commands.
- Action: two continuous normalized motor commands in [-1, 1].
- Actor: 10–32–32–2. Critic: centralized 24–64–64–1. The critic helps PPO
  estimate future returns; it is not deployed to the robot.
- Reward: +20 win, -20 loss, -5 draw (timeout includes final shaped step),
  signed approach/heading/pushing progress, boundary and idle penalties.
  Look in environment.py's `Sumo.shaping_v2` and `Sumo.step`.
- Physics: control step 0.1 s; MuJoCo physics step 0.005 s. CPU simulation;
  optional GPU acceleration for actor/critic computations.
- Curriculum: approach → pursuit → push → competition → historical self-play.
  This changes opponent mix and starting conditions, not five independent actors.
- Domain randomization: varied traction, motor gains, sensor noise and delay.

## Lab commands (from the repository root)

1. Install the environment per README, then verify:

   ```bash
   python scripts/verify.py --device cpu
   python -m unittest discover -s tests -v
   ```

2. Evaluate the example seed before training (100 matches):

   ```bash
   python evaluate.py --checkpoint policies/seed.npz --opponent random --trials 100 --seed 390000 --out runs/lab/baseline.csv
   ```

3. See that policy's behavior:

   ```bash
   python demo.py --checkpoint policies/seed.npz --headless --opponent random --out runs/lab/baseline.html
   ```

4. Fine-tune a very short teaching experiment, CPU. For an NVIDIA workstation
   use `--device cuda` after verification. Use `--device mps` only on a verified
   and smoke-tested Apple Silicon installation.

   ```bash
   python train.py --device cpu --init policies/seed.npz --steps 8192 --envs 4 --workers 2 --rollout 128 --minibatch 128 --validation-trials 20 --out runs/lab/trained
   ```

5. Evaluate the best model on the matched comparison benchmark:

   ```bash
   python evaluate.py --checkpoint runs/lab/trained/best.npz --opponent random --trials 100 --seed 390000 --out runs/lab/trained/benchmark.csv
   python scripts/score.py runs/lab/baseline.csv runs/lab/trained/benchmark.csv
   ```

6. Run a separate 500-match performance test:

   ```bash
   python test.py --checkpoint runs/lab/trained/best.npz --opponent random --trials 500 --seed 490000 --out runs/lab/trained/final.csv
   ```

   At least 450 wins are needed. Draws count as nonwins. Exit code 2 means
   the target is not met, not that the simulation failed.

7. Inspect a real evaluated match:

   ```bash
   python replay_match.py --checkpoint runs/lab/trained/best.npz --matches runs/lab/trained/final_matches.csv --pick any --headless --out runs/lab/trained/replay.html
   ```

8. Resume training for additional steps:

   ```bash
   python train.py --device cpu --resume runs/lab/trained/latest.pt --steps 8192
   ```

9. Export the chosen actor and compare against test vectors:

   ```bash
   python export.py --checkpoint runs/lab/trained/best.npz --out runs/lab/trained/export/zumo_actor.h
   ```

   This exports inference only; no actual robot firmware, physical
   calibration or hardware safety verification is included.

## Discussion

1. Compare win rate and contact rate. What does a 100% contact rate with
   many draws suggest?
2. Alter the signed radial progress coefficient in Sumo.shaping_v2
   experimentally. Why might larger rewards cause unsafe boundary behavior?
3. With the new reward, warm-start the best actor via `--init` and a new
   output rather than resuming a critic trained on the old reward. Compare
   on a matched benchmark, keeping a separate held-out final seed set.
4. Why is a 90% result versus random opponents not a 90% result versus an
   equally skilled robot?
