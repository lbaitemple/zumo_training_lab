# Zumo RL Training Lab — browser-only quick start

The **Browser training** tab is the main workflow. GitHub Pages simply serves the
prebuilt JavaScript and MuJoCo WASM; the simulation and PPO updates happen on
your Mac/PC browser. Python, PyTorch and an external training server are not
required to use the published page.

## A. Upload the website files to GitHub

Extract the delivered ZIP. Its root folder is `Zumo_Browser_Training_Lab`.
For a new repository called `zumo-training-lab`, open Terminal:

```bash
cd ~/Downloads/Zumo_Browser_Training_Lab
git init -b main
git add .
git commit -m "Zumo browser training lab"
gh repo create zumo-training-lab --public --source=. --remote=origin --push
```

The last command requires GitHub CLI installed and authenticated. If the
repository **already exists**, do not create it again. For example, clone it
outside the extracted folder and copy the static site:

```bash
cd ~/Downloads
git clone https://github.com/lbaitemple/zumo-training-lab.git zumo-training-lab-repo
cd zumo-training-lab-repo
mkdir -p docs
cp -R ../Zumo_Browser_Training_Lab/docs/. docs/
git add docs
git add -f docs/lab/assets/seed-*.npz
git commit -m "Update browser Zumo training lab"
git push
```

If the checkout already exists, use it rather than cloning again. Substitute
your actual account, repo and extracted folder names. Review changes before
committing; copying `docs/index.html` replaces that repository's Pages entry
point. To preserve an existing landing page, instead copy only `docs/lab/`
and link to `lab/` from the existing landing page. If using a source-based
development workflow also copy `web/` (excluding node_modules). The prebuilt
docs folder alone is enough to run the website.

Alternatively, use GitHub's web upload to upload the extracted **docs/** folder
and its contents, including docs/.nojekyll. Do not upload the ZIP itself as the
website or omit WASM/JS files. Use a new repo if other documentation must not
be replaced.

On GitHub choose **Settings → Pages → Deploy from a branch → main → /docs → Save**.
Visit https://lbaitemple.github.io/zumo-training-lab/ once deployment finishes,
assuming that is your actual repository name. A public GitHub repository is
visible to everyone; do not commit private policies or training checkpoints.

## B. Open the lab and import your previous trained network

1. Visit the GitHub Pages URL from Chrome on the Mac M3. The browser tab is
   selected by default.
2. Click **Import previous policy** (top of browser page).
3. In the Finder file chooser, locate the policy on your Mac, such as:
   `artifacts/run_m3_v3/latest.npz`, `best.npz`, or `champion.npz`.
   Choose an actual existing file. No Git upload is needed.
4. The lab validates the float32 arrays and architecture. A 6-input or 10-input
   Zumo actor with two hidden layers and two continuous motor outputs is
   supported. The message **Loaded: filename** confirms the successful import.
5. A native NPZ restores actor weights only. Actor optimizer and critic start
   fresh. Native .pt is not supported in the browser. If you previously saved
   a browser JSON checkpoint, import that instead to restore the browser's
   actor, critic and counters; Adam optimizer moments and RNG restart.

## C. Train and test in the browser

| Setting | Suggested first experiment |
|---|---|
| Opponent | Random |
| Reward | Finish matches |
| Desired win rate | 90% |
| Neural optimizer | Auto (WebGPU → CPU) |
| Transitions per block | 32,768 |
| Arenas | 4 |
| Rollout length | 64 |
| PPO epochs | 3 |
| Learning rate | 0.00015 |
| Validation matches per round | 500 (fixed) |
| Required consecutive passes | 3 (fixed) |
| Validate every N updates | 32 |

Press **Train / continue**. GPU support depends on your browser and hardware;
the status badge shows the selected optimizer backend. CPU physics uses
MuJoCo WASM; GPU acceleration is optional. Keep the browser tab open and
disable automatic sleep during a long training session. Training repeats PPO blocks automatically until the same frozen actor passes
three consecutive 500-match rounds, or you pause.
Pause before changing settings; editing rewards preserves actor weights
but resets the critic and Adam. For a final independent test, choose the
best validation actor, 500 matches and a previously unused seed, e.g. 590000.
Click **Run independent test** and check the displayed W/L/D and win rate.
Do not treat the validation result as an independent result.

## D. Download and load files again

After pausing or completing training, click **Save / export**.

| File | How to use |
|---|---|
| zumo_checkpoint.json | Save browser actor, critic, rewards, settings, counters and validation history. Import through the browser lab to continue. |
| latest.npz | Most recent actor weights only. |
| best.npz | Best single-round candidate before qualification. |
| champion.npz | Exact actor qualified in three consecutive 500-match rounds. |
| browser_test.csv | Evaluation report for the last test. |
| zumo_policy_export.zip | Exact policy snapshot from the last **completed independent test**; report plus C++/Arduino inference files. |

The browser downloads to your Downloads folder or another location you
select. Check that the files exist before closing. A browser JSON is not a
bitwise optimizer resume: optimizer moments and RNG state restart. Qualification is rerun after import. For an
exported tested ZIP, unzip, then load `tested_actor.npz` using the same
Import previous policy button. The tested bundle retains its original test
result even if you later train or import another policy; a failed target
remains labeled TARGET NOT MET. Save a fresh checkpoint if you want the
current session rather than the exact tested actor.

## E. Optional export to a physical Zumo 32U4

After a completed independent test, export the tested policy ZIP. It
contains `zumo_actor.h`, test vectors, `evaluation.csv`, `evaluation.json`
and `ZumoActorSelfTest/ZumoActorSelfTest.ino`. For an inference-only check:

1. Extract ZIP. Open the sketch in Arduino IDE, select correct Pololu Zumo 32U4
   board and port (install board support as needed).
2. With motors disabled, compile and upload. The sketch never actuates motors.
3. Open Serial Monitor at 115200 baud. It should print ACTOR TEST PASS.
4. Integrate the header only after verifying sensor normalization, IR and
   floor calibration, encoder speed estimates, motor polarity, policy timing
   and a separate boundary safety shield. Begin with low-speed, supervised
   testing in a contained arena, with an accessible stop.

Default architecture fits much more readily than large imported networks;
verify flash/SRAM and execution budget for the actual controller. No physical
Zumo testing has been performed. The exported sketch is a numerical inference
test, **not a complete autonomous control firmware**. Browser results do not
guarantee real-robot performance.

## Optional local viewing (no GitHub required)

If Python is installed, the prebuilt website can be served without installing
any RL libraries:

```bash
cd ~/Downloads/Zumo_Browser_Training_Lab
python3 -m http.server 8000 --directory docs
```

Open http://localhost:8000. Do not open the HTML via file://.

## F. Match duration and per-step reward graphs

The maximum duration is **2 minutes 30 seconds (150 simulated seconds)**.
At the unchanged 100 ms policy interval, a full match is 1,500 control steps.
Ring-outs terminate early. No winner at the time limit is a draw. Training,
validation, independent testing and the optional Python simulator use this
limit. Playback 1× targets real time; training and testing run as fast as the
computer permits. The elapsed timer represents simulated time, not wall time.

The Browser Training page has a **Reward curves** shortcut. The reward monitor
records every control step for the displayed match (training arena 1,
validation or independent test). It shows instantaneous reward, cumulative
undiscounted return, and selectable individual reward terms or all terms.
Select current or last completed match; select elapsed time, full 150 s, or
last 10 s. Click a chart or move Inspect step to read actual numerical
components. Follow latest returns to live values. Download step rewards CSV
exports every recorded step in the selected match, including the terminal
reward and clipping adjustment. Reward coefficients themselves are *not*
the per-step signed contributions. The clipping adjustment is the difference
between the raw shaped sum and its clipped value; thus the displayed signed
components sum to the actual PPO reward. The time penalty still applies on
each step; a longer match can accrue a larger penalty.

**Previous weights:** NPZ remains compatible. The older 20-second win rates
must not be compared directly with 150-second evaluation. Loading a legacy
browser JSON imports its actor but resets the critic, counters and best
validation selection. Native full resume requires a 150-second checkpoint;
use --init with a previous NPZ actor otherwise. New browser checkpoints and
evaluation exports identify the match duration.

## G. Dashboard v6: see reward and the 90% target immediately

Browser training now opens with **Live reward graph** and **Winning-rate
progress** side by side, above the arena and training settings. Look for the
small **Dashboard v6** build label beside the Browser training heading.

- **Play match** draws the deterministic current actor's actual instantaneous
  reward. **Train / continue** runs validation, then PPO; the reward graph
  continues drawing every recorded step of the displayed arena/match. The
  full signed-term and cumulative curves remain accessible via **All reward
  components**. Values are actual simulator signals, not reward coefficients.
- Set **Target = 90%**. Validation is fixed at 500 completed matches per
  round. Each round requires at least 450 wins; draws count as non-wins.
  Click **Validate now** for a qualification attempt without PPO, or **Train /
  continue** for automatic training after a failure.
- The cyan graph shows measured validation rate per completed validation
  round, green shows the best single-round rate, and the orange line shows
  the target. The three round cards show the consecutive passes for the same
  actor. Each pending round gets a new, non-overlapping 500-seed block.
- All three passing rounds use identical actor weights. A failure resets the
  streak to zero and training resumes automatically, even when one training
  block ends. Pausing retains fully committed weights; a partial round never
  counts. Reward, opponent or target changes require requalification.
- Once all three rounds pass, training stops and the current actor can be
  exported as champion.npz. Before qualification, the best single-round
  actor can be exported as best.npz. Independent testing is still separate.
- Run an independent test with an unused seed and preferably 500 matches.
  Choose the best actor in Test settings. The dashboard labels the last test
  separately as TARGET MET, TARGET NOT MET or PARTIAL. A validation
  result is not proof of independent success. A test report is for its
  evaluated snapshot, not any later update.
- **Save curve CSV** saves completed validation rate, best rate and counts
  versus transitions. **Download step rewards CSV** in Reward Monitor saves
  the selected per-step trace.

### If you do not see the graphs on GitHub Pages

You may still be viewing a previously deployed build. Extract the latest
archive, then in your actual GitHub local checkout (replace the shown directory
with your own):

```bash
cd ~/Downloads/zumo-training-lab-repo
cp -R ~/Downloads/Zumo_Browser_Training_Lab/docs/. docs/
git add docs
git add -f docs/lab/assets/seed-*.npz
git commit -m "Show live reward and validation target dashboard"
git push
```

Wait for the Pages deployment to finish. Open your published lab URL and
hard-refresh (Chrome on Mac: Command+Shift+R). Look for **Dashboard v4** and
both charts above the simulator. The website works without npm or local
Python because all compiled assets are already in docs/lab/. Copy web/
source as well if you want to modify/rebuild it later. Copying docs/index.html
replaces the repo's Pages landing page; review changes if using a shared site.

A real bundled-actor browser example is included in
`docs/examples/bundled_actor_browser_test.csv`: fixed validation reached
18/20 = 90%, but a separate 100-match test at seed 590000 reached 89/100 =
89%. The status correctly distinguishes these results. No retraining was
performed in that baseline example, and the finished policy should be
tested on fresh seeds.

## H. Select compact or expanded actor hidden layers

See [Dashboard v6 compact actor guide](ARCHITECTURE_V6.md). Use **Actor size**, choose a preset or enter custom widths, then select **Start fresh with selected size**. If increasing the size of a trained actor, choose **Widen & keep weights** instead.
