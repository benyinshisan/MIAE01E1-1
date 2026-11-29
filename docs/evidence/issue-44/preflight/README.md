# Preflight v1 (excluded from v2)

`v1_greedy_driver.log` records an aborted run of `protocols/protocol_v1_greedy.json`.

- Opening seeds: 45000–45063 (stopped after 15 openings)
- Driver: greedy only
- Finding: ALE/Pong-v5 reset observations collapsed to only two distinct hashes across those
  seeds, so the same fork states and branch outcomes repeated. The run was stopped before raw
  records were written.
- Outcomes in this log were inspected. They are **not** pooled with the frozen v2 run.
- v2 adds seed-specific random prefixes while cumulative reward is 0 and deduplicates full fork
  observations before any branch rollout.
