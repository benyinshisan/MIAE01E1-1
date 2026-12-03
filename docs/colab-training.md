# Colab Pong training

Use a Colab GPU runtime for the Pong training-budget experiment. This runbook
records the commands and acceptance checks. Hosted Colab capacity, compute-unit
consumption and Drive transfer time require measurement from the actual notebook.

## Set up the runtime

Choose **Runtime → Change runtime type → GPU**, then record the runtime's GPU,
driver, free system RAM and available compute units. The 200k replay ring uses
about 5.6 GB for observations alone.

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
free -h
```

Check out the team's chosen commit in the notebook VM. During local development,
export that commit as a Git bundle and upload the bundle to the notebook instead of
changing the published branch. For a published commit, clone the repository and
check out the recorded SHA directly.

```bash
# From the local worktree, with BRANCH set to a local branch holding the chosen commit.
git bundle create miae01-colab.bundle "$BRANCH"

# In Colab, after uploading the file. COMMIT is the SHA selected for the experiment.
git clone /content/miae01-colab.bundle /content/MIAE01E1-1
cd /content/MIAE01E1-1
git checkout --detach "$COMMIT"
python -m pip install -r requirements.txt
python -m pip install -e .
python -c 'import sys, torch, numpy, gymnasium, ale_py; print(sys.version, torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), numpy.__version__, gymnasium.__version__, ale_py.__version__); print((torch.ones(1, device="cuda") + 1).cpu())'
```

Use the same installed versions for all paired comparisons and record any
differences from the archived project environment. In Colab, run the commands in
a `%%bash` cell, or set the directory with `%cd` for subsequent notebook cells.

## Run the cost probe

The 5k smoke run checks installation. The 250k-decision probe fills the 200k
replay ring and reaches the first scheduled 30-game evaluation at 1M nominal
frames. Use its steady-state throughput, peak system RAM and evaluation cost to
plan the number of runs that fit the available session and quota.

```bash
python -m miae01_dqn.runner --smoke --device cuda --seed 1 --run-name colab-smoke-seed1
python -m miae01_dqn.runner --device cuda --seed 1 --replay-capacity 200000 \
  --total-agent-steps 250000 --run-name colab-cost-probe-seed1
```

Save the runtime's observed quota and the probe's `config.json`,
`environment.json`, `metrics.jsonl`, `result.json` and `evaluations.json`.
The probe run uses an abbreviated budget. Its score is a runtime check.

The matching local RTX 4070 Ti SUPER probe completed 250,000 decisions,
59,375 updates and 30 evaluation games in 317.3 seconds. The largest sampled
RSS was about 6.26 GiB after the replay ring filled. Steady-state training was
roughly 700–900 decisions/s in that run, or about 1.5–2.0 hours per 5M decisions
before additional evaluation and checkpoint costs. Use the same measurement on
the hosted GPU to estimate Colab quota and session length.
[Local probe evidence](evidence/issue-42/local-4070-probe.json)

## Run the budget experiment

Freeze the budget, seeds and GPU model before starting. The example uses five
million decisions, with evaluation at 10M and 20M nominal frames. Keep each
seed's two points within a single trajectory. Keep Colab work in the VM's local
filesystem during training and periodically copy completed log files to a stable
Drive folder, separately from model weights. Keep at least one validated copy of
any complete training checkpoint available across sessions.

```bash
python -m miae01_dqn.runner --device cuda --seed 1 --replay-capacity 200000 \
  --total-agent-steps 5000000 --run-name pong-budget-seed1 --save-checkpoints
```

Repeat with seeds 2 and 3 and unique run names as the schedule allows. Run across
sessions only after the exact commit's training-resume workflow has passed an
interrupted-versus-uninterrupted check and a recovery test from Drive. The final
`agent.pt` is a model artifact. Keep it outside Git with its SHA-256 and run ID.

## Resume across notebook sessions

Add `--checkpoint-every-steps N` to enable complete training checkpoints. Choose
`N` after measuring checkpoint I/O. Keep the active run on the VM's local disk.
Before ending a planned session, stop the training process and copy the complete
run directory to a new Drive folder. Confirm `checkpoint.pt` and `metrics.jsonl`
are both present. Keep the previous complete copy until the new one is verified.

In the new runtime, reinstall the same package versions, check the GPU model,
copy the run directory from Drive back to VM-local storage, and resume:

```bash
python -m miae01_dqn.runner --resume /content/runs/pong-budget-seed1
```

The runner checks that the log prefix matches the checkpoint. The
[resume guide](checkpoint-resume.md) documents how a stopped run behaves and
which artifacts to keep.

Before scheduling all three seeds, record the GPU hours, compute units and
minimum deliverable for each of the three repositories sharing the account.
Keep the local short-run evidence and the hosted Colab measurements identified by
their actual execution environments.
