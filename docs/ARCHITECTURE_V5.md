# Dashboard v5 — widen a pretrained actor in the browser

> Historical v5 instructions. The current [Dashboard v6 compact actor guide](ARCHITECTURE_V6.md) supports fresh smaller actors as well.

1. Pause training and save the current actor (.npz) or browser checkpoint.
2. Import the existing checkpoint if it is not already loaded, then click
   Actor size near the top of the browser page.
3. Enter the desired first and second hidden widths independently: each
   can be widened up to 128. For an imported 16 × 16 policy, try 32 × 32.
4. Click Widen & keep weights and confirm. The architecture badge and
   parameter count update. The network's input count (6 or 10) and two
   continuous output commands do not change.
5. Click Train / continue. PPO starts with the expanded actor, keeps
   critic weights, and resets Adam. Total transition counts are retained;
   old best validation, qualification streak, and independent test state
   are cleared. The 3 × 500-match validation protocol from v4 is unchanged.
6. Export the latest, best, or qualified champion NPZ as appropriate.

Widening copies the original weight matrices and biases into the expanded
network. New hidden features receive random incoming weights, while their
connections into old paths or output commands initially have zero weight.
The original actor's function and exploration log-standard-deviations
are preserved before training. PPO gradients can activate the newly added
paths. Width reduction is intentionally rejected rather than silently
discarding neurons; load a smaller checkpoint if necessary.

For a 10-input actor, 16 × 16 contains 482 inference parameters, 32 × 32
contains 1,474, 32 × 64 contains 2,594, 64 × 64 contains 4,994, and
128 × 128 contains 18,178. Multiply by four to estimate float32 storage,
excluding code, critic, and optimizer. Larger models may not fit Zumo 32U4
firmware and may take longer to execute; check target flash, RAM, timing,
and sensor calibration. Larger networks do not guarantee better wins.

## Update the existing GitHub repository

From your existing local clone:

```bash
mkdir -p ~/Downloads/zumo-v5
unzip -o ~/Downloads/Zumo_Browser_Training_Lab_V5.zip -d ~/Downloads/zumo-v5
rsync -av ~/Downloads/zumo-v5/Zumo_Browser_Training_Lab/docs/ docs/
rsync -av ~/Downloads/zumo-v5/Zumo_Browser_Training_Lab/web/ web/
grep -q 'Dashboard v5' docs/lab/index.html && echo 'v5 installed'
git add docs web
git add -f docs/lab/assets/seed-*.npz
git commit -m "Add function-preserving actor widening"
git push origin main
```

Open https://lbaitemple.github.io/zumo_mujoco/lab/ and hard refresh.

## Verification

Production Vite build passed. Widening unit test checked 2,000 observations
across 6- and 10-input 16 × 16 actors, widening either or both layers
through 128, exact deterministic actions and pre-tanh means, logstd
retention, NPZ and JSON round trips, invalid widths, and a real PPO
update that activated the new paths. Worker integration tested
qualification reset and export after widening, with controlled match
outcomes. Genuine MuJoCo WASM smoke test widened 32 × 32 to 48 × 64:
four independent matches on matching seeds returned identical wins,
losses, draws, contacts and mean return before and after the change.
A full 90% qualification run and physical robot deployment were not
performed. The native Python training workflow remains unchanged.

```bash
cd web
npm ci
node test/widen.test.mjs
node test/qualification.test.mjs
node test/worker-qualification.mjs
node smoke-node.mjs
npm run build
```
