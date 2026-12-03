# Full training checkpoint and exact resume (Issue #40)

This document describes the local, tested checkpoint/resume implementation. It
does not claim any Colab or online verification.

## 1. What is saved

A full checkpoint is a single trusted local `checkpoint.pt` in the run
directory. It contains:

| Component | Details |
|---|---|
| Configuration | Resolved `RunConfig` plus a canonical SHA-256 digest |
| Agent | Policy, target network, optimizer state and exploration RNG |
| Replay buffer | Ring arrays, write position, fullness, sampling RNG and truncated-transition final frames |
| Trainer | Agent steps, updates, episodes, partial episode return, recent-100 returns, last loss, evaluation schedule, current observation |
| Environment | Complete ALE state **including its RNG**, frame/episode counters, every wrapper's state and all gymnasium generators |
| Evaluator | Evaluation seed stream and action repeat |
| Logs | Exact `metrics.jsonl` byte prefix and the evaluation history |
| Runtime | Python/NumPy/PyTorch RNGs and torch/NumPy/gymnasium/ALE versions |

The replay observation array is never copied on the write path:
`ReplayBuffer.state_dict(copy=False)` returns the live ring and
`torch.from_numpy` streams it into the archive. On load the mmap-backed arrays
are copied once into the buffer's preallocated ring.

## 2. Opt-in rule

`--save-checkpoints` keeps its historical meaning: write only the final,
weights-only `agent.pt`. It does **not** create a full replay checkpoint. For a
200,000-capacity run that would unexpectedly write about 5.6 GB.

Full training state is opt-in with `--checkpoint-every-steps N`:

```powershell
python -m miae01_dqn.runner --seed 1 --device cuda `
  --replay-capacity 200000 --total-agent-steps 2500000 `
  --checkpoint-every-steps 50000 --save-checkpoints
```

This writes `checkpoint.pt` every 50,000 agent steps (and once at completion),
plus the legacy final `agent.pt`.

```powershell
python -m miae01_dqn.runner --resume-from runs/<run-directory>
# --resume is an alias:
python -m miae01_dqn.runner --resume runs/<run-directory>
```

`--resume-from` accepts the run directory or the checkpoint file. The checkpoint
configuration is authoritative. Only `algo.total_agent_steps` (extension or
shortening down to the saved step), `run.save_checkpoints` and
`run.checkpoint_every_steps` may be overridden:

```powershell
python -m miae01_dqn.runner --resume-from runs/<run-directory> `
  --total-agent-steps 3000000 --checkpoint-every-steps 50000
```

Use `python tools/check_training_resume.py` to list the runner's options. Add an
`agent.pt` path to inspect saved agent fields, or pass a trusted full
`checkpoint.pt` with `--trusted-full` to validate its runtime and read the step.

The runner writes the effective budget and run directory back to `config.json`
and retains the previous configuration once as `config.initial.json`. This
records the new location when resuming from a copy and lets `summary.py`
validate the actual step count after a budget change.

## 3. Atomic, validated saves

`checkpoint.pt` is written to a temporary file in the same run directory,
flushed, fsynced, reopened, CRC-checked with `zipfile`, unpickled and
structurally validated (configuration digest, buffer shapes/dtypes, counters,
observation shape, metrics prefix, versions), then atomically replaced.
`checkpoint.pt` is only replaced after validation succeeds.

Load only checkpoints produced by this project that you trust. The archive uses
`torch.load(..., weights_only=False)` to restore the Python RNG state and ALE
state object.

A checkpoint is saved only at a consistent step boundary: after the environment
step, buffer push, update, counters, logging and any scheduled evaluation. An
interruption during a step or evaluation does not attempt a state snapshot; the
previous atomic checkpoint remains the resume point.

## 4. Log prefix and copying rules

The checkpoint records the exact `metrics.jsonl` line count, byte length and
SHA-256 prefix. On resume:

- rows after the checkpoint are removed;
- `evaluations.json` is rewritten from the checkpoint's evaluation history;
- a mismatched prefix aborts the resume instead of mixing two runs.

Therefore `checkpoint.pt` must be copied **together with the run directory's
`metrics.jsonl`**. A lone checkpoint file is not sufficient for resume. A
checkpoint at step 0 with an empty log works without the file, but normal
training checkpoints require it.

TensorBoard event files are append-only. A resumed run creates a new event file;
an event file can still contain scalars written after the last checkpoint.
`metrics.jsonl` is the authoritative exact log.

## 5. Concurrent writers

The runner takes an operating-system lock on `.training.lock` for the lifetime
of the run. A second process on the same machine cannot use that run directory
while the lock is held. Process exit releases the lock, including a forced
exit. Keep the active run on the VM's local disk. Copy completed artifacts to
Drive and resume from a local copy in the new runtime.

## 6. Exact-continuity conditions

Resume is bit-exact only when all of the following hold:

- same torch, NumPy, gymnasium and ALE versions;
- same hardware and compute backend, including the GPU model and CUDA/cuDNN
  runtime, for a CUDA run;
- identical training/evaluation/optimizer hyperparameters;
- the checkpoint and `metrics.jsonl` come from the same run.

New CUDA checkpoints record the GPU model, CUDA and cuDNN versions. The loader
refuses a mismatch before starting training.

The implementation captures the ALE system state with
`cloneState(include_rng=True)`, all wrapper state (`FrameStack` frames,
`EpisodicLife` life/game flags, seed-on-first-reset flag, order/checker flags),
and every gymnasium NumPy generator. This is why continuation works across an
episode reset, not only inside one episode.

Wall-clock metrics (`SPS`, `progress.json` wall time) and process RSS are not
bit-identical by nature. The automated regression compares every non-SPS metric,
the evaluation vectors, final policy/target tensors, replay arrays and RNGs, the
trainer counters, the evaluator RNG and the final ALE state.

The recent-episode returns deque is restored with `maxlen=100`, so
`final_return_mean` still means "mean of the last 100 episodes" after resume,
even when more than 100 episodes have already completed.

## 7. Interruption and completion semantics

- An interrupted run has no `result.json`.
- Resuming renames a stale `failure.json` to `failure.previous.json` and appends
  a record to `resume.json`.
- `result.json` is written only after training reaches the configured total,
  the final evaluation exists at exactly `agent_steps × action_repeat`, the
  final checkpoint (when enabled) and the final `agent.pt` (when enabled) have
  been written, and plotting completed.
- Resuming a directory that already contains `result.json` is refused.
- A later checkpoint save failure leaves the previous atomic checkpoint intact;
  resume from it replays the lost tail and reproduces the uninterrupted run.

## 8. Backwards compatibility and limits

- Existing `--save-checkpoints` behavior and the raw `agent.pt` format are
  unchanged.
- Existing configs without `run.checkpoint_every_steps` load with the default
  `0`.
- A legacy `agent.pt` is not resumable: it has no replay, trainer, environment or
  evaluator state. The loader rejects it with an actionable error.
- Full checkpoints are roughly the size of the replay buffer (about 5.6 GB at
  200,000 capacity) plus optimizer/agent state. Disk space and save duration grow
  accordingly; choose `--checkpoint-every-steps` deliberately.
- The checkpoint is local evidence only and is ignored by Git (`*.pt`).

## 9. Local verification

A separate process test sent `SIGKILL` after the 2,000-step checkpoint, copied
the stopped run directory, and resumed in a fresh process. On CPU and on the
local RTX 4070 Ti SUPER, each resumed run reached 5,000 decisions and 1,187
updates. Its five evaluation vectors, training metrics other than SPS, agent
weights, optimizer state and agent RNG matched the uninterrupted control on the
same backend. The test used the 5k smoke profile and a 400-frame evaluation cap.

A local 200k-capacity I/O probe wrote and validated a 5,674,506,211-byte
checkpoint. The 256-decision process with periodic and final writes took 18.51
seconds wall time. The buffer was mostly empty, so that run measures file size
and local I/O. It does not estimate memory for a full buffer or Drive sync time.

Commands run in this worktree with the original interpreter and `PYTHONPATH` set
to the worktree:

```bash
PYTHONPATH=$PWD ../MIAE01E1-1/.venv/bin/python -m pytest -q tests/test_checkpoint_resume.py
```

The suite covers:

- replay ring/RNG/truncation round-trip, including tensor-view loading;
- ALE/wrapper continuation after an explicit episode reset;
- recent-100 returns and `final_return_mean` after 150 episodes;
- controlled interruption after an atomic save, poisoned post-checkpoint
  metrics/evaluations, resume from the latest checkpoint, and exact comparison
  with an uninterrupted run;
- loss of a later checkpoint, resume from the previous boundary, and exact
  replay of the lost tail;
- budget extension with a rewritten resolved config;
- `--save-checkpoints` alone producing only `agent.pt`;
- corruption and legacy-weights rejection.

Online/Colab execution was not performed and is not claimed.
