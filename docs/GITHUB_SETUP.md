# Upload the project to GitHub and run training/tests

## 1. Publish with the GitHub CLI

Unzip the archive, change into Zumo_MuJoCo_RL_GitHub (the directory with
README.md, train.py, and the hidden .github directory), and verify Git/GitHub
CLI are installed. See [cli.github.com](https://cli.github.com/) to install
gh if needed. Complete login in the browser; do not paste access tokens into
project files or chat.

```bash
git --version
gh --version
gh auth login
git init -b main
git add .
git status
git commit -m "Initial Zumo MuJoCo PPO training and testing toolchain"
gh repo create zumo-mujoco-rl --private --source=. --remote=origin --push
```

These commands work in PowerShell and Bash. If Git requires a user identity,
configure your own name and email with `git config user.name` and
`git config user.email` before committing. Git status should show
.github/workflows/ci.yml, train-cpu.yml, train-gpu.yml, the code, docs and
policies/seed.npz. runs/, artifacts/, .venv and personal checkpoints are
ignored. Do not add .pt files or private logs accidentally.

The example creates a new private repository on the authenticated account.
If the name already exists, choose another name (or use existing-repository
instructions). For an existing *empty* GitHub repository:

```bash
git remote add origin https://github.com/YOUR_ACCOUNT/zumo-mujoco-rl.git
git push -u origin main
```

Replace YOUR_ACCOUNT. Do not force-push or overwrite an existing repository
with history. If there's history, clone it and add this project's files on
a new branch first. For a public educational repository, decide license
and review code/assets before changing visibility. Do not attach a personal
self-hosted runner to a public repository.

## 2. Verify automatic Actions

Open the new repository → Actions → **Zumo CI - software tests**.
A push or pull request schedules CPU tests on Linux, Windows and macOS.
A software check verifies actual simulation, PPO train/resume, export and
replay, not a high win rate. Workflows must be enabled by the repository's
Actions policy. If Actions is restricted, ask the organization administrator.

## 3. Manual hosted CPU training and test

Open Actions → **Train and test - hosted CPU** → Run workflow.

Recommended starter settings: steps 8192, phase target, opponent random,
trials 100, target 0.90, seed 490000. This intentionally short job
may fail the 90% threshold. Download `zumo-cpu-experiment` from the run's
Artifacts section even when the gate fails. You will find train/best.npz,
train/latest.pt, training.csv and validation.csv in train/, baseline.csv,
test.csv, test_matches.csv, test.json, summary.md, export/ and replay.html.

The command line equivalent:

```bash
gh workflow run train-cpu.yml -f steps=8192 -f phase=target -f opponent=random -f trials=100 -f target=0.90 -f seed=490000
gh run list --workflow train-cpu.yml
```

Choose a real RUN_ID from the listing, then:

```bash
gh run watch RUN_ID
gh run download RUN_ID -n zumo-cpu-experiment -D downloaded_cpu_run
```

A nonzero status from run watch may indicate the performance target failed.
Review test.json to distinguish that from software errors.

## 4. (Optional) Connect your RTX 4090 to private GitHub Actions

If you only want to use your Windows GPU, **local training is simpler**:
clone/pull the repository and run train.py from your working Python. The
hosted CPU runner cannot access your laptop GPU. GitHub offers some GPU
larger runners on eligible plans; this project instead includes a dedicated
private self-hosted configuration.

A self-hosted runner executes repository code. Use a dedicated non-admin
runner account/machine or VM, a private trusted repo, trusted collaborators,
and no valuable unrelated credentials/files. Restrict runner access and never
run arbitrary pull-request code. The GPU workflow is intentionally manual-only,
private-only, and main-branch-only. These safeguards do not make a compromised
private repository safe. Do not register a personal everyday machine if you
cannot isolate it; train locally instead.

1. On the private repository, Settings → Actions → Runners → New self-hosted
   runner. Choose Windows x64. Follow GitHub's generated download/configuration
   steps, using its short-lived registration token locally. Add custom label
   **zumo-gpu** when prompted. Do not share the token.
2. Install Python 3.12, NumPy, MuJoCo and compatible CUDA PyTorch for the
   dedicated runner's Python in PATH. From the cloned project, verify
   `python scripts/verify.py --device cuda` in the runner account. Ensure
   the GitHub Actions runner is current enough for Node24 actions.
3. Start the runner according to GitHub's instructions, and keep the machine
   powered on. The default labels must be self-hosted, Windows, X64 plus
   the custom zumo-gpu label.
4. Actions → **Train and test - private RTX 4090 runner** → Run workflow.
   Start with 1,000,000 transitions, 32 envs, 8 workers and 500 trials.
   Long runs can take hours; checkpoint every update saves locally, but
   a timed-out job might not transfer artifacts. For multi-day jobs prefer
   local training with explicit backups.

Optional CLI trigger and download:

```bash
gh workflow run train-gpu.yml -f steps=1000000 -f envs=32 -f workers=8 -f phase=target -f opponent=random -f trials=500
gh run list --workflow train-gpu.yml
gh run download RUN_ID -n zumo-gpu-experiment -D downloaded_gpu_run
```

Continue the downloaded model locally with the saved full checkpoint:

```bash
python train.py --device cuda --resume downloaded_gpu_run/train/latest.pt --steps 5000000 --out runs/resumed
```

Do not overwrite the downloaded artifact; use a new output directory. Only
load .pt files produced by your own trusted workflow. Workflow artifacts have
finite retention; download the ones you want to retain.

## References and limitations

- [GitHub-hosted runner types](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)
- [Manual workflow runs](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)
- [Self-hosted runners](https://docs.github.com/en/actions/reference/runners/self-hosted-runners)
- [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)
- [Action setup-python](https://github.com/actions/setup-python)
- [Action upload-artifact](https://github.com/actions/upload-artifact)

The repository includes CI definitions, but has not yet been pushed or
executed by GitHub Actions. The workflows use GitHub.com artifacts, not
GitHub Enterprise Server. Linux CPU commands have been checked locally;
Windows, macOS/MPS, GPU actions, and physical robot deployment need validation.

## 5. Reward and checkpoint controls

See [ACTIONS_CONTROLS.md](ACTIONS_CONTROLS.md) for the updated browser form, editable reward coefficients, target rate, and automatic previous-run checkpoint downloads.
