# Canonical 2.5M checkpoint handoff (Issue #24)

This note fixes the three **canonical 2.5M-step Pong weights** and the exact
Git-tracked SHA-256 values used to recognize them. It is text-only: checkpoints
remain outside Git (`*.pt` is ignored), and this document does not add, copy, or
load any weight file.

## Canonical set

Source of truth: the tracked `verification.json` written by each completed run.
All three runs use seed 1/2/3, 200,000 replay capacity, 2,500,000 agent steps
(10,000,000 nominal frames), and 621,875 gradient updates.

| Seed | Run directory | Tracked SHA-256 | Bytes | Final eval mean |
|---:|---|---|---:|---:|
| 1 | `runs/seed1_cap200k_complete/` | `d69c13b900d9063b750f31de4dc58f0bf7260442044e42f5c3794fa783c24535` | 27,006,150 | +8.466667 |
| 2 | `runs/seed2_cap200k_complete/` | `7444566305ef30e336e4307759fd3328baf23538295ebf71e4810a5776e91e06` | 27,006,150 | -13.766667 |
| 3 | `runs/seed3_cap200k_complete/` | `aaed2754db34bfba3fc4209f56c5dc98501cc3dd46eb7f762cdddac0e38dcf38` | 27,006,150 | -14.866667 |

The seed 1 row is the original RTX 3080 Laptop run launched from `d3b95ba`.
Seeds 2 and 3 are the RTX 4070 Ti SUPER runs launched from `7a73983` and
`83f057f`. Byte size for seed 1 comes from the custodian audit in PR #49; its
`verification.json` does not carry `checkpoint_size_bytes`.

## Access status found during preparation

These are the only facts established here. A hash match proves byte identity
with the tracked record; it does not by itself re-prove the training history.

| Seed | Artifact accessible in this environment? | Evidence and disposition |
|---:|---|---|
| 1 | **No.** No `agent.pt` for `seed1_cap200k_complete` was present on the accessible local filesystem. | Custody attestation only, from PR #49 (`origin/review/pr49`, head `369fab9`; commit `6361c03`). 陈博文 reports that his local original `agent.pt` hashes to `d69c13…` and remains available for handoff. `docs/evidence/issue-38/seed1-archive-audit.json` records `checked_locally: true` with the same hash and 27,006,150 bytes. **This is a custodian confirmation, not an independent retrieval or a fresh hash by this worktree.** |
| 2 | **Yes.** A read-only copy in WSL Ubuntu on host `skl`, the original seed-2 run host, was hashed. | In the original training account's `~/workplace/repo` checkout, copy `runs/seed2_cap200k_complete/agent.pt`. The checkout is at commit `6e72187` and the run was launched from `7a73983`. The file matched the expected size and SHA-256 above. The repository verifier returned `seed 2: OK` on 2026-12-05. |
| 3 | **No.** Not present in this WSL environment. | The current host is `skl`; seed 3 was trained on `cgzzzz-B650M-AORUS-PRO-AX` (native Linux 7.0.0-44-generic, RTX 4070 Ti SUPER), not on this machine. Every local `runs/seed3_cap200k_complete` copy contains logs only. Tracked `verification.json` supplies the expected hash, but no local artifact exists to compare. |

Search scope: every regular file of exactly 27,006,150 bytes under the
accessible project and work directories was hashed (15 files). Exactly one
matched a canonical record: the seed 2 artifact above. The others were the
4070 retrain, the 5M-budget run, resume-test checkpoints, and diagnostic/state
copies. None matched the seed 1 or seed 3 canonical hashes.

Recheck on 2026-12-05 over the same home tree found 17 files of exactly
27,006,150 bytes; a separate scan of the mounted Windows user profile found
none of that size. The seed 2 copy still matched; no other byte-identical
canonical copy appeared. The matched file is the WSL path above: the original
seed-2 training checkout on host `skl`. A follow-up scan on 2026-12-05 covered
the WSL home and system directories and the Windows-mounted project tree.
The scan found no canonical seed 1 or seed 3 artifact. Seed 3 was trained on
`cgzzzz-B650M-AORUS-PRO-AX`. A resume-test variant at 27,005,574 bytes is a
different serialization and does not match any canonical size or hash. The
5880 diagnostic artifact was not present in the accessible tree; its tracked
hash remains the only local record.

## Non-canonical weights (do not substitute)

- Seed 1 RTX 4070 Ti SUPER retrain, `df0cf1ffb1ffe19671c3df10e739821c8262e59129c9f45d379a59d45aab9ec2`
  (27,006,150 bytes): a hardware replicate, not the archived +8.466667 weight.
  Two independent local copies re-hashed on 2026-12-05 both matched this
  documented value.
- Seed 1 5880 Ada diagnostic run, `b1385cfec080576d2c932488d0a239e981f6aa0f52b5c943e4c21be8a091f895`
  (PR #51): a cross-platform diagnostic, not a canonical seed. The artifact
  itself was absent from this environment on 2026-12-05.
- The 5M-budget checkpoints under `pong-budget-5m-seed{1,2,3}`: different
  budget experiments, not part of the 2.5M three-seed set. In particular,
  `pong-budget-5m-seed3/checkpoint.pt` is not the canonical seed-3
  `agent.pt`.

## Verification command

`docs/evidence/issue-24/verify_canonical_checkpoints.py` is a stdlib-only
verifier. It reads the tracked `verification.json` records, hashes each supplied
file in 1 MiB chunks, compares SHA-256 and (where recorded) size, and exits
non-zero on any mismatch or missing file.

Print the expected values without reading any weight:

```bash
python \
  docs/evidence/issue-24/verify_canonical_checkpoints.py --expected
```

Verify local handoff copies (repeat `--artifact`; only supply what you actually
have):

```bash
python \
  docs/evidence/issue-24/verify_canonical_checkpoints.py \
  --artifact seed1="$WEIGHTS_DIR/seed1_cap200k_complete/agent.pt" \
  --artifact seed2="$WEIGHTS_DIR/seed2_cap200k_complete/agent.pt" \
  --artifact seed3="$WEIGHTS_DIR/seed3_cap200k_complete/agent.pt"
```

Expected success line per seed:

```text
seed 2: OK  seed2_cap200k_complete  27006150 bytes  7444566305ef30e336e4307759fd3328baf23538295ebf71e4810a5776e91e06
```

`--json` emits a machine-readable result. Exit status: `0` all supplied
artifacts match, `1` mismatch or missing artifact, `2` invalid usage.

Preparation check on 2026-12-03 with the CPU interpreter: the seed 2 copy
returned `OK`; a missing path and a deliberately wrong file each returned `1`;
invalid seed values returned `2`; `--expected` printed all three tracked hashes
and returned `0`.

For the seed 2 check on `skl`, run this from a checkout containing the
verifier while signed into the original WSL training account.

```bash
python3 docs/evidence/issue-24/verify_canonical_checkpoints.py \
  --artifact "seed2=$HOME/workplace/repo/runs/seed2_cap200k_complete/agent.pt"
```

Output:

```text
seed 2: OK  seed2_cap200k_complete  27006150 bytes  7444566305ef30e336e4307759fd3328baf23538295ebf71e4810a5776e91e06
```

## Final report and presentation scope

The report and presentation use the archived final evaluation scores, with 30
games per seed at 10,000,000 nominal frames. This delivery waives handoff for
seeds 1 and 3 and independent hash checks for all three seeds.

1. **Seed 1 (waived):** PR #49 records the custodian's hash check. Independent
   retrieval is unverified. The archive remains the source for the seed 1
   result, and the hardware reproduction question is tracked in Issue #38.
2. **Seed 2 (local hash check passed):** the verifier returned `OK` against
   the original WSL training checkout on host `skl`. The separate retrieval
   and hash check by another team member is waived for this delivery.
3. **Seed 3 (waived):** the tracked expected hash is available. Independent
   retrieval and verification are unconfirmed.
