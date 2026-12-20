# Dashboard v4 — 500 matches × 3 consecutive passes

The browser laboratory defaults to 90% wins. A round is complete only after
500 matches (at most 150 simulated seconds each). At 90%, 450 wins are
required per round; losses and draws are non-wins. An incomplete round
does not qualify. Passing rounds keep the actor frozen. The next round
uses a non-overlapping 500-seed block. Any failing round resets the streak
and the trainer resumes PPO with the current actor; the next scheduled
validation attempts qualification from round one.

The transition budget is a block size, not a total training limit.
Training repeats blocks automatically until qualification, Pause, or an
error. PPO is not guaranteed to converge; adjust rewards if progress
stalls. The desired percentage remains editable; changing it, the
opponent, or rewards requires a new qualification. The dashboard shows three
pass cards, current round and match count, actual W/L/D, and an orange
target line. CSV export includes seed, validation round, consecutive passes,
and training transitions. The graph uses validation round on the x-axis,
so multiple rounds on the same frozen weights remain visible.

After qualification, the Best / champion button saves the exact qualified
actor as champion.npz. Before qualification it saves the highest
single-round candidate as best.npz. Save latest.npz or a browser JSON
checkpoint after pausing. Reloading a checkpoint keeps the actor but
requires fresh qualification; JSON also restores compatible critic and
training counters. Final test defaults to 500 matches with separate seeds
outside the reserved qualification range. Qualification is an empirical
simulator benchmark, not a guarantee of real-world performance.

## Update the existing GitHub repository

From the root of your existing clone of https://github.com/lbaitemple/zumo_mujoco:

```bash
mkdir -p ~/Downloads/zumo-v4
unzip -o ~/Downloads/Zumo_Browser_Training_Lab_V4.zip -d ~/Downloads/zumo-v4
rsync -av ~/Downloads/zumo-v4/Zumo_Browser_Training_Lab/docs/ docs/
rsync -av ~/Downloads/zumo-v4/Zumo_Browser_Training_Lab/web/ web/
grep -q 'Dashboard v4' docs/lab/index.html && echo 'v4 installed'
git add docs web
git add -f docs/lab/assets/seed-*.npz
git commit -m "Require 3 consecutive 500-match validation passes"
git push origin main
```

Use GitHub Pages from main /docs. Open
https://lbaitemple.github.io/zumo_mujoco/lab/ and hard refresh.
If push returns 403, authenticate in GitHub CLI as the repository owner
and run gh auth setup-git.

## Verification

- Production Vite build succeeded.
- Qualification unit tests: exact 450 threshold, partial round, failed
  streak, duplicate seed blocks, 3 passes, separate independent-test range.
- Worker integration tests used a controlled physics test double with
  full 500-match rounds and real TensorFlow.js PPO updates. Sequence
  450, 449, 449, 450, 451, 460 wins caused streaks 1, 0, 0, 1, 2, 3.
  PPO continued beyond the first 32-transition block, then stopped;
  the three final rounds had identical actor weights and transition count.
- Genuine MuJoCo WASM smoke test: partial validation paused after 2 of
  500 matches, 4-match independent test completed, actor and JSON
  checkpoint export/import passed. This is not a qualification result.
- Full three-round real MuJoCo training was not completed in this test.

Run tests from web/:
```bash
npm ci
node test/qualification.test.mjs
node test/worker-qualification.mjs
node smoke-node.mjs
npm run build
```

The native Python workflow is unchanged by this browser update.
