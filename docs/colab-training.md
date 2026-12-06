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
Seeds 2 and 3 cannot be scheduled from T4 wall time alone: the shared CCU
balance, each repository's minimum, and the unmeasured 200k-ring transfer cost
determine how many 5M-decision runs fit.
Keep the local short-run evidence and the hosted Colab measurements identified by
their actual execution environments.

## Verification status (updated 2026-12-06)

### Hosted L4 result: Drive resume across two VMs

The 20,000-decision smoke passed on two distinct NVIDIA L4 VMs using
`google-colab-cli` 0.8.1. Both T4 allocation attempts returned
`FAILED_PRECONDITION` (quota or capacity). After a forced stop at the first
checkpoint (step 2,000), the second L4 restored the run from Drive and finished
the remaining 18,000 decisions. Non-SPS metrics, evaluations and `agent.pt`
all matched the uninterrupted control. The preserved operator export records the hosted cross-session outcome for Issue #40.
The archive hashes and summary consistency were independently checked on December 6;
the VM-side stdout, resume history and per-run comparison files were deleted with
the runtimes. The three comparison booleans therefore cannot be recalculated from
this handoff. [Handoff audit](evidence/issue-40/handoff-audit.json). [Run record and measurement details](evidence/issue-40/README.md)

The checkpoint was 578,343,381 bytes. `cp` took 0.035 s to write the
13,126,435-byte archive into the DriveFS cache. Network persistence time was
unmeasured. The first VM read the whole archive back and verified its SHA-256.
The new VM then cold-read it in 0.805 s and independently matched the source
digest before extraction. T4 resume throughput, T4 CCU consumption and the
checkpoint size for a 200,000-entry replay ring remain unmeasured.

### Hosted artifact: one completed single-session T4 run

`runs/seed1_colab_20261201T105134253774Z/` is an untracked local copy of one
completed hosted run. It is not in a fresh checkout; re-checking it on
2026-12-05 required the original worktree. The fingerprint was written by the
untracked notebook `notebooks/seed1_colab.ipynb` (SHA-256
`d276a0ab8da764f4b856621bd47c38fd40fd1820aeac1c6eaba03f558e8dfe90`), which is
not tracked at `d3b95ba`; the match is to that local file, not to a committed
source. It is artifact-backed rather than an independent Colab attestation.
The copy is internally consistent:

- `result.json` has `status: "complete"`, 2,500,000 decisions, 10,000,000
  nominal frames, 621,875 updates, 1,864 episodes and 9,715.5 s wall time.
- `evaluations.json` has ten 30-game rows at 1,000,000-frame intervals from
  1,000,000 through 10,000,000; the final mean is -0.4333 (normalized 67.56).
- `result.evaluations` equals `evaluations.json`, and
  `comparison.json.colab_checkpoint_sha256` equals the SHA-256 of `agent.pt`.

| Field | Observed value |
|---|---|
| GPU / driver / memory | Tesla T4, 580.82.07, 15,360 MiB |
| CUDA / cuDNN / PyTorch | 12.1 / 9.1.0 / 2.4.1+cu121 |
| Python / NumPy / Gymnasium / ALE | 3.12.3 / 2.5.4 / 1.0.0 / 0.10.1 |
| Source commit | `d3b95ba4ec181c76b9cb3632e7da05fc6f3750ed` |
| Settings | seed 1, replay 200,000, batch 32, gamma 0.99, lr 2.5e-4, learn every 4 decisions, target every 10,000 updates, epsilon 1.0→0.1 over 1M frames, evaluation every 1M frames × 30 games at epsilon 0.05 |
| `agent.pt` SHA-256 | `e291fa5a50c63cfc57545a3fea33f386f06949f5f4f1f242df6e0dc78e72b427` |
| `result.json` SHA-256 | `1b7917ae33bfe29e64c90e8f59859e7516f289b0a1de4cd2d4d0ff7219379571` |
| `config.json` SHA-256 | `64b17013e820c1f0d41773f76f594a7cfd2137d7fc7f23bf10b98834b73f80b7` |

The 2026-12-05 re-check found the `result.json`, `config.json` and `agent.pt`
hashes above unchanged. `environment.json` records only the package versions
and device name; GPU driver, CUDA/cuDNN and the ROM hash come from
`colab_fingerprint.json`. This is one uninterrupted 2.5M-decision session, not
the 5M-decision budget experiment.

### Scope of the December 1 T4 artifact and local rehearsals

The artifact has no `checkpoint.pt` and no `resume.json`; its config sets
`run.save_checkpoints: true` but has no `checkpoint_every_steps`. The notebook
downloads a ZIP at the end. The T4 artifact supplies no Drive resume,
compute-unit (CCU) or session-limit measurement. The Colab connector
returned `Unauthorized` on 2026-12-03 and again on 2026-12-05. The last check
could verify the local archive and rehearse the commands on CPU.

Local evidence is separate: `tests/test_checkpoint_resume.py` passed 12/12 on
CPU on 2026-12-05 (14.13 s), and the local RTX 4070 Ti SUPER probe in
`docs/evidence/issue-42/local-4070-probe.json` is a local run. Neither proves a
T4 or Drive resume.

On 2026-12-05 the resume shell below was rehearsed locally on CPU at reduced
scale (2,000 decisions, 500-entry replay, checkpoint every 100): background
run, wait for `checkpoint.pt`, `kill -9`, `--trusted-full` validation, `tar`,
copy to a stand-in Drive directory, SHA-256 check, extract, and `--resume`. The
resumed run completed with `resumed_from_step: 100`; non-SPS `metrics.jsonl`
rows, `evaluations.json` and `agent.pt` matched an uninterrupted control. This
validates the script logic and checkpoint/restore path only; it does not
measure Drive latency, T4 throughput or CCU.

### Bounded handoff: exact resume across sessions

For the browser workflow, open [Colab](https://colab.research.google.com/),
choose **File → Upload notebook**, and select the local
[colab_resume_smoke.ipynb](../notebooks/colab_resume_smoke.ipynb).
Choose **Runtime → Change runtime type → T4 GPU**, enter a fresh trial ID,
then run **Setup → A** individually and approve Drive access. Once A confirms
the upload has flushed, choose **Runtime → Disconnect and delete runtime**.
Reconnect to a fresh T4, run **Setup** with the same trial ID and Drive account,
then run **B → C**. If Resources shows compute units, enter the balances from
before Setup A and after B in C. Return `MyDrive/miae01-checkpoints/<trial>/results.json`.

Run this after the setup section above in each GPU runtime. The smoke uses a
20,000-entry replay ring (about 0.6 GB per checkpoint including the agent and
optimizer), 20,000 decisions and a checkpoint every 2,000 decisions. It
reaches one end-of-run evaluation. Mount the same Drive in a Python cell in
each session:

```python
from google.colab import drive

drive.mount('/content/drive')
```

Choose a fresh trial ID and use the same ID in both Bash cells. All active
training stays on VM-local disk.

Session A, interrupt after the first complete checkpoint:

```bash
set -euo pipefail
TRIAL=resume-drive-smoke-01
RUN=/content/runs/resume-drive-smoke-seed1
ARCHIVE=/content/drive/MyDrive/miae01-checkpoints/$TRIAL.tgz
test ! -e "$RUN"
test ! -e "$ARCHIVE"
mkdir -p /content/runs
python -m miae01_dqn.runner --device cuda --seed 1 \
  --replay-capacity 20000 --total-agent-steps 20000 \
  --checkpoint-every-steps 2000 --save-checkpoints \
  --log-dir /content/runs --run-name resume-drive-smoke-seed1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
deadline=$((SECONDS + 600))
while [ ! -s "$RUN/checkpoint.pt" ]; do
  kill -0 "$pid" 2>/dev/null || { wait "$pid"; exit 1; }
  [ "$SECONDS" -lt "$deadline" ] || { echo 'Checkpoint wait timed out'; exit 1; }
  sleep 1
done
kill -9 "$pid"
wait "$pid" 2>/dev/null || true
trap - EXIT
test ! -e "$RUN/result.json"
python tools/check_training_resume.py "$RUN/checkpoint.pt" --trusted-full
tar -C /content/runs -czf /content/resume-smoke.tgz resume-drive-smoke-seed1
mkdir -p "$(dirname "$ARCHIVE")"
time cp /content/resume-smoke.tgz "$ARCHIVE"
sha256sum /content/resume-smoke.tgz | cut -d' ' -f1 > "$ARCHIVE.sha256"
```

In a new runtime, verify the download before extracting it and resuming:

```bash
set -euo pipefail
TRIAL=resume-drive-smoke-01
ARCHIVE=/content/drive/MyDrive/miae01-checkpoints/$TRIAL.tgz
test ! -e /content/runs/resume-drive-smoke-seed1
mkdir -p /content/runs
time cp "$ARCHIVE" /content/resume-smoke.tgz
test "$(sha256sum /content/resume-smoke.tgz | cut -d' ' -f1)" = "$(cat "$ARCHIVE.sha256")"
tar -C /content/runs -xzf /content/resume-smoke.tgz
python -m miae01_dqn.runner --resume /content/runs/resume-drive-smoke-seed1
test -e /content/runs/resume-drive-smoke-seed1/result.json
```

Run an uninterrupted control with the same arguments and a unique run name, then
compare non-SPS metrics, evaluations and final weights:

```bash
python -m miae01_dqn.runner --device cuda --seed 1 \
  --replay-capacity 20000 --total-agent-steps 20000 \
  --checkpoint-every-steps 2000 --save-checkpoints \
  --log-dir /content/runs --run-name resume-drive-control-seed1
python - <<'PY'
import hashlib, json, pathlib
base = pathlib.Path('/content/runs')
a, b = base / 'resume-drive-smoke-seed1', base / 'resume-drive-control-seed1'
def rows(path):
    out = []
    for line in (path / 'metrics.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['tag'] != 'SPS':
            out.append(row)
    return out
assert rows(a) == rows(b), 'non-SPS metrics differ'
assert json.loads((a / 'evaluations.json').read_text()) == \
       json.loads((b / 'evaluations.json').read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(a / 'agent.pt') == sha(b / 'agent.pt'), 'final weights differ'
print('exact resume matches the uninterrupted control')
PY
```

Compare the two sessions' GPU model, driver, CUDA and cuDNN fingerprints first.
A difference means the run is not bit-exact under the conditions in
[the resume guide](checkpoint-resume.md#6-exact-continuity-conditions); record it
rather than claiming continuity.

Record for Issue #40/#42: GPU name/VRAM/driver, torch/CUDA/cuDNN, replay capacity,
checkpoint step and file size, checkpoint write seconds if instrumented, DriveFS
cache write and fresh-VM read seconds, resumed-from step, and comparison outcome.
Read CCU before and after the run from the Colab Resources pane; it has no
scriptable API here. To measure the production transfer size, repeat once with
`--replay-capacity 200000 --total-agent-steps 250000
--checkpoint-every-steps 250000`; this writes one ~5.6 GB checkpoint at 250,000
decisions (~20 minutes plus save time) without running the full 5M budget, and
records the same fields. Do not treat the 20k smoke as evidence for the 5.6 GB
transfer cost.


### Evidence preservation added on December 6

陈博文 2260031814 reviewed and integrated the supplied L4 archive. Its original
notebook, summary and patches are preserved unchanged under
`docs/evidence/issue-40/handoff-20261206/`. The maintained notebook now exports
the resume history, per-run metrics, evaluations and configurations alongside
the comparison result in a small ZIP. It omits model and full checkpoint files.
This addition is for future trials; it does not recreate the deleted VM files.
