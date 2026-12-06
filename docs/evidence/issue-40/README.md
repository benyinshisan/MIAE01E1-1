# Issue #40 · Colab L4 Drive resume

Trial `resume-drive-smoke-l4-02` passed the hosted cross-session resume check at source `eddf90e2cb18849e4fe682c3b3cba7009b1ecd8d`. The operator used `google-colab-cli` 0.8.1. The VM export records distinct boot IDs and matching environments: NVIDIA L4, 23,034 MiB, driver 580.82.07, PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 92801 and Python 3.13.16. [Original comparison JSON](colab-l4-drive-resume.json)

| Stage | Observation |
|---|---|
| Interrupt | With a 20,000-entry replay ring, VM A reached its first complete checkpoint at step 2,000 in 21.54 s. The operator reported `kill -9`, absence of `result.json`, and the inspector output `Full checkpoint: step 2000, device cuda`. |
| Transfer | The checkpoint occupied 578,343,381 bytes. The compressed archive occupied 13,126,435 bytes. The `upload_s` field measures 0.035 s for `cp` into the DriveFS cache. The operator verified a full readback on A. VM B cold-read all 13,126,435 bytes in 0.805 s and verified the source SHA-256. |
| Resume and compare | B ran the remaining 18,000 decisions in 125.2 s. Its independent 20,000-decision control took 121.3 s. All three checks passed (non-SPS metrics, evaluations, final `agent.pt`). End-to-end wall time was 1,215.6 s including setup, VM allocations and Drive authorization. |

The export retains the source and downloaded archive digests and the three comparison booleans. It omits `resumed_from_step`, the individual model hashes and the underlying comparison files. Those values were checked before the report was written: the driver raised instead of exporting when the resumed run's `resumed_from_step` was not 2,000, when `resume.json` did not record `from_step: 2,000`, when the control run reported a non-zero `resumed_from_step`, or when either run ended short of 20,000 decisions. `first_checkpoint_s` includes the run up to the first checkpoint. Isolated checkpoint write time, network persistence latency and CCU usage were unmeasured. Both T4 requests returned `FAILED_PRECONDITION` (quota or capacity), leaving T4 resume throughput and CCU cost open. The 200,000-entry replay checkpoint size also remains unmeasured.


## Archive review, 2026-12-06

Reviewer: **陈博文 2260031814**. All eight listed file SHA-256 digests match the
received archive. The exported report has distinct VM boot IDs, matching
hardware/runtime fields, matching transfer digests and three successful
comparison flags. [Machine-readable audit](handoff-audit.json).

The operator confirmed that stdout, `resume.json` and the underlying comparison
files were deleted with the Colab VMs. The archive preserves a result summary
and a reproduction notebook, rather than enough per-run data to recompute the
reported byte equality. The supplied notebook contains the stated resume-step
assertions, but its presence alone is not a transcript of their execution.
Local CPU/GPU exact-resume tests provide separately identified implementation
evidence. The maintained notebook now exports comparison artifacts for future
trials. The original handoff remains byte-for-byte unchanged.
