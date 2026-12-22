# Dashboard v6 — compact actor network experiments

## Browser (prebuilt, no npm required)

1. From the extracted repository directory, run:
   ```bash
   python3 -m http.server 8000 --directory docs
   ```
   Open http://localhost:8000/ in Chrome or Edge.
2. Pause any running training and download the current actor NPZ or browser checkpoint JSON if you want to keep it.
3. At **Actor network architecture**, choose a preset (4 × 4, 8 × 8, 16 × 16, 16 × 32, 32 × 32, or 64 × 64). Both widths can also be edited directly to any integer from 1 to 128.
4. Click **Start fresh with selected size**, confirm, and check the current architecture badge.
5. Set the rewards and opponent and click **Train / continue**. The same 150-second simulated match, PPO implementation and three-round qualification protocol are used.
6. Save the NPZ and/or browser JSON under a distinct folder or filename for each architecture. Loading either file restores its architecture automatically. JSON additionally retains critic, training settings and counters; the optimizer and qualification streak restart on import.
7. Run independent test and export the tested policy as before.

## Actor and critic sizes

For the standard 10-input / 2-output actor, including biases but excluding the two learned exploration log standard deviations:

| Hidden widths | Full actor architecture | Inference parameters | Float32 bytes |
|---|---|---:|---:|
| 4 × 4 | 10 → 4 → 4 → 2 | 74 | 296 |
| 8 × 8 | 10 → 8 → 8 → 2 | 178 | 712 |
| 16 × 16 | 10 → 16 → 16 → 2 | 482 | 1,928 |
| 16 × 32 | 10 → 16 → 32 → 2 | 786 | 3,144 |
| 32 × 32 | 10 → 32 → 32 → 2 | 1,474 | 5,896 |

The critic stays 24 → 64 → 64 → 1 for a 10-input actor (20 → 64 → 64 → 1 for an imported 6-input actor). The critic is used during PPO training, not deployed for deterministic inference. The actor preserves the current observation count and two motor outputs. The parameter count is weights plus biases only, not the full firmware memory requirement.

**Start fresh with selected size** creates randomly initialized actor and critic weights and a new optimizer. It resets transition/update/episode counts, validation history, champion and independent test state. It retains reward selections and the frozen seed opponent. Use this for fair architecture comparisons rather than silently discarding trained neurons.

**Widen & keep weights** retains the original deterministic function and critic, resets Adam and qualification/test state, and retains total training transitions. Both new widths must be at least their current widths, and at least one must increase. Capacity changes do not guarantee a better winning rate. The bundled seed remains 10 → 32 → 32 → 2.

## Native Python

Use the Mac workflow tab's **Train fresh actor** mode and **Actor hidden layers** selector, or run from the repository root (after the usual native installation):

```bash
python train.py --device cpu --hidden-layers 4 4 --steps 1000000 --out runs/actor_4x4
python train.py --device cpu --hidden-layers 8 8 --steps 1000000 --out runs/actor_8x8
python train.py --device cpu --hidden-layers 16 16 --steps 1000000 --out runs/actor_16x16
python train.py --device cpu --hidden-layers 16 32 --steps 1000000 --out runs/actor_16x32
```

The old symmetric `--hidden N` option still works. For fine-tuning a compact NPZ, explicitly specify matching hidden widths and observation count (e.g. `--init path/to/actor.npz --obs 10 --hidden-layers 4 4`); only matching or larger dimensions can retain weights. Full PT checkpoints keep their architecture on resume.

## GitHub Pages

Replace the corresponding files in your repository with this ZIP's contents, including the complete `docs/lab/` folder and `web/` source. Remove obsolete generated asset files to keep the deployed folder synchronized. Commit the changes and push to the Pages branch. Hard-refresh the browser; the header reads Dashboard v6. The included build does not need to be regenerated. Developers can rebuild with `cd web && npm ci && npm run build`.

## Verification

- TensorFlow.js CPU PPO update and exact NPZ/JSON parameter round trips for all four compact architectures and both input counts.
- Existing widening, validation-qualification and worker tests; worker fresh-size resets and JSON restore.
- Genuine MuJoCo WASM worker smoke test: all four sizes initialized, stepped and reloaded from NPZ, in addition to original widening regression.
- NumPy NPZ round trips and C++ header generation for each compact size and both input counts.
- Production Vite build and headless Chromium test of the prebuilt dashboard: all four presets, exact parameter counts, fresh actor creation, live simulation step, and native command generation.
- No full 90% qualification training, WebGPU-specific optimization, physical robot deployment or native PyTorch training performance test was performed in this revision.
