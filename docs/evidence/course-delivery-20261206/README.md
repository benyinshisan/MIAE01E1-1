# Independent environment and delivery verification

Prepared by **陈博文 2260031814**, 2026-12-06.

| Check | Observed outcome |
|---|---|
| Fresh Linux baseline | 228 passed, 3 weight-dependent skips before handoff |
| Final Linux suite | 236 passed, no skips, 117.99 s; supplied seed-1 weight enabled |
| Final Windows suite | 226 passed, 10 real dual-player platform skips, 157.23 s |
| Monday Pong method | 2 tests passed on Windows; real paired search exercised on Linux |
| 5k fresh CPU smoke | 5000 decisions, 1187 updates, 5 training episodes; three evaluation scores −21 |
| Smoke duration / final RSS | 32.2564 s training; 35.4983 s total; 539,172,864 bytes final RSS |
| Archived result summary | Three-seed mean −6.722222, sample SD 13.165457 |
| Archived imitation evidence | Existing audit passed |
| Supplied model handoff | Four exact SHA-256 matches against earlier repository records |
| Independent causal replay | Eight branches and full traces exactly reproduced |
| Formal matrix audit | 45 evaluation files, 4500 games, model/opening freeze matches |

Linux uses Python 3.12.2 / torch 2.4.1+cpu / NumPy 2.5.5; Windows uses the
existing Python 3.12.16 / torch 2.4.1+cu121 / NumPy 2.5.4 environment with CPU
tests. Raw final test outputs are in this directory. Initial setup without Git
metadata and a Windows temporary-directory permission problem were corrected
before the final runs. A real Windows concurrent-writer test exposed a blocking
file-lock retry problem; the nonblocking lock retry repair passes all 32 affected
search tests and the complete final Windows suite.

The final Windows log contains one pytest cache-permission warning; the Linux
log contains 28 PettingZoo API deprecation warnings. Neither changes the test
counts. Real dual-player tests execute on Linux rather than being counted as
Windows passes. No new end-to-end 2.5M DQN training was performed in this delivery;
the completed archived training runs remain the primary reproduction evidence.

The final verification copy is separate from the active research source, so
verification changes did not alter the frozen formal experiment during execution.
