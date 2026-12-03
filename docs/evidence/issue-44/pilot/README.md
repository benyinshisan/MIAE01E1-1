# Issue #44 pilot (excluded from frozen evaluation)

This directory preserves a code-path smoke run that is **not** part of the frozen denominators in
`../summary.md`.

- Command: `PYTHONPATH=. ../MIAE01E1-1/.venv/bin/python -m miae01_dqn.q_compare --protocol /tmp/qsmoke.json --output /tmp/qsmoke-out`
- Opening seeds: 44000, 44001
- Candidate cap: 1 per opening
- Timeout: 400 decisions
- Purpose: verify checkpoint loading, fork replay, action semantics, raw records and plotting
- Frozen evaluation uses disjoint opening seeds 45000–45063 and the rules in `../protocol.json`.

The pilot outputs are copied verbatim from the smoke run and must not be pooled with the frozen run.
