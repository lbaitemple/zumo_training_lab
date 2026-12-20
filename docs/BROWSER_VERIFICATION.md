# Browser verification
Build completed with Vite. Local Chromium served the actual static site and
loaded the packaged MuJoCo 4.2.0 WASM and seed. CPU smoke:
- Initialized simulation, match step produced a real reward and sensor data.
- Two arenas, 32 steps each, one PPO update, 64 committed transitions.
- Completed 2-match baseline and post-update validation.
- Independent 4-match random-opponent test finished (1 win, 0 losses, 3 draws).
  This is a tiny software test, **not** evidence of target performance.
- Downloaded NPZ and JSON; reloaded JSON; native Python Actor.load accepted
  the browser NPZ (10,32,32,2).
- Mac command generator produced init/train/test commands.
- All 11 existing native Python unit tests passed.
- No physical Zumo, Apple M3, or hardware WebGPU device was tested here.

Reproduce browser engine CPU smoke after npm ci using `node smoke-node.mjs`
from web/. This uses the same worker code with a Node adapter for static assets.
The UI was also checked in a headless Chromium browser. Screenshots show the
actual lab; they are not evidence of a performance target.

## Browser-first import/export update
The rebuilt static site was tested again in local headless Chromium. The
browser completed a 64-transition CPU PPO update and a 4-match independent
test, exported a tested ZIP, saved JSON, restored settings from JSON, and
re-imported tested_actor.npz. The ZIP contained all eight expected entries
and passed the archive integrity check. Its evaluation correctly reported
TARGET NOT MET (one win, zero losses, three draws in this short smoke test).
The extracted header was compiled with desktop g++ and passed all eight
numerical test vectors; the NPZ also loaded in the native Python Actor.
This validates file interchange and desktop numerical inference, not an
Arduino upload, real-world robot behavior or Mac GPU acceleration.

## 150-second horizon and reward monitor update
- The rebuilt static GitHub Pages lab was exercised in headless Chromium.
- Imported a zero-output 10-input NPZ, selected an idle opponent, and completed
  an actual MuJoCo independent simulation at the 150-second limit. Timer
  displayed 2:30.0 / 2:30.0, outcome DRAW, and exactly 1,500 contiguous
  per-step CSV rows; final row was step 1500, 150.0 s.
- Verified every row's signed component sum (including clipping adjustment)
  matched its actual PPO reward and cumulative reward matched the running
  sum. For the stationary example with default coefficients: time penalty
  -0.025/step, final terminal -5, final step reward -5.025, total return -42.5.
- Verified step inspector (step 1000 and 1500), all-term chart, CSV download,
  exported tested ZIP metadata (150 s / 1500 steps), and 64-transition PPO
  update. Retained training arena trace after validation (32 contiguous steps).
- Verified current checkpoint contains 150-second metadata and older-duration
  JSON resets critic/counters/validation while retaining its actor.
- All 12 Python unit tests passed, including full-duration native idle match.
  Tests validate simulator behavior, not 90%-win performance or physical Zumo.

## Dashboard v3 update
Both chart canvases fit in the initial 1440 × 900 Chromium viewport without
scrolling. Responsive mobile check at 390 px passed (no horizontal overflow).
Browser smoke with an idle-policy fixture versus idle opponent:
- Validate now measured two complete timeout draws, 0% latest/best, 90.0 pp
  gap and TARGET NOT MET; the live reward graph retained 1,500 steps and
  terminal reward -5.025.
- Changing opponent hid noncomparable historical results until revalidation.
- Train / continue committed 64 transitions and appended completed validation
  points at 0 and 64 transitions. Exported curve CSV had correct trial counts.
- Independent test completed and dashboard displayed separate 0/2 result
  (TARGET NOT MET, 90% target). Training trace remained available for inspection.
These are software checks of the graph, not a claim that a 90% policy exists.
A separate positive-branch smoke test used the actual bundled seed actor
against random over eight fixed-validation matches. All eight won under
the new 150-second match limit. With a 1% smoke-test target, automatic
stopping left the transition count at zero and labeled the validation as
met. The dashboard then recomputed the desired line when set back to 90%.
This small fixed validation is not an independent benchmark.

### Real baseline example with 90% target
Bundled actor, no retraining, random motor-command opponent, 150-second
match limit and 100 ms control interval, browser MuJoCo CPU physics:
- Fixed validation (seed 90000): 18 wins, 2 losses, 0 draws in 20 matches =
  90.0%, correctly labeled VALIDATION TARGET MET.
- Separate independent test (seed 590000): 89 wins out of 100 = 89.0%,
  correctly labeled TARGET NOT MET (Wilson 95% interval 81.4%–93.7%).
  See docs/examples/bundled_actor_browser_test.csv and the dashboard screenshot.
This illustrates why reaching the validation target does not establish
independent test success. Repeat with larger, fresh-seed tests after training.
