# Colab L4 two-VM resume — original records (2026-12-06)

Trial: `resume-drive-smoke-l4-02`
Source commit: `eddf90e2cb18849e4fe682c3b3cba7009b1ecd8d`

## What happened

Two separate hosted Colab L4 runtimes, both `NVIDIA L4 / 23034 MiB / driver 580.82.07`,
`torch 2.14.1+cu130`, `CUDA 13.0`, `cuDNN 92801`, `Python 3.13.16`:

- VM A `bb090ca1-3270-494b-826c-92e51bd817d4` — 20k-replay smoke, first complete
  checkpoint at step 2,000 after 21.54 s, then `kill -9`.
- Archive: checkpoint 578,343,381 B → tar.gz 13,126,435 B,
  SHA-256 `3c4efa020f999d490988a1d7bc50c9b635716789027e86225be69a63ed944515`.
  Upload (cp into the mounted Drive cache) 0.035 s; download on VM B 0.805 s, digest re-checked.
- VM B `bf34733f-e129-406c-b948-91daf730f545` — resumed 18,000 remaining decisions in
  125.2 s; uninterrupted 20,000-decision control 121.3 s.
- Comparison: non-SPS metrics, evaluations, final `agent.pt` all identical (`checks` all true).
- End-to-end wall time including setup and VM allocation: 1,215.6 s.

## What is in this archive

| Path | Content |
|---|---|
| `evidence/colab-l4-drive-resume.json` | the exported comparison report (the primary record) |
| `evidence/README.md` | operator write-up, including what was and was not measured |
| `notebook/colab_resume_smoke.ipynb` | the notebook both VMs were driven with |
| `colab-training.md` | the runbook as of this trial, including the "Hosted L4" section |
| `patches/0001..0003` | the three commits that added and recorded this trial on top of `eddf90e` |
| `SHA256SUMS.txt` | digests of every file above |

## What is NOT here

Both Colab VMs were deleted after the trial, so the VM-side session output, the
`resume.json` and the per-run comparison files were not retrieved. The report states
that those values were checked before export (the driver refused to export otherwise),
but they are not part of this archive. Also unmeasured and therefore absent:
isolated checkpoint write time, network persistence latency, CCU usage, 200k-replay
checkpoint size, and T4 throughput (T4 requests returned `FAILED_PRECONDITION`).
