# PowerShell 復跑指引

整理：陈博文（2260031814）｜2026-11-22｜Issue #29

以下命令在倉庫根目錄執行，每個程式區塊為一條命令。環境建立後，依序完成冒煙與產物檢查，再按實驗安排啟動完整訓練。

## 一、安裝與環境確認

由 `environment.yml` 建立環境；已有同名環境時可直接啟用。

```powershell
conda env create -f environment.yml
```

```powershell
conda activate miae01-dqn
```

CPU 復跑採用項目固定的 PyTorch 版本：

```powershell
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
```

```powershell
python -m pip install -e .
```

```powershell
python -m pip install -r requirements-test.txt
```

```powershell
python -c "import sys,torch,numpy,gymnasium,miae01_dqn; print(sys.version); print('torch',torch.__version__,'numpy',numpy.__version__,'gymnasium',gymnasium.__version__); print(miae01_dqn.__file__)"
```

項目版本包括 Python 3.12、torch 2.4.1、NumPy 2.5.4、Gymnasium 1.0.0、ALE 0.10.1；依賴清單以倉庫固定檔案為準。套件路徑應指向當前倉庫的 `miae01_dqn`。

使用已配置的 CUDA 環境時，先檢查實際張量運算，再選 `--device cuda`：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name()); print((torch.ones(1,device='cuda')+1).cpu())"
```

此檢查同時執行裝置查詢與 CUDA 核心運算。硬體適配問題可循上述 CPU 路徑完成復跑。

## 二、5k 冒煙與評測設定

預設冒煙：5,000 決策步、250 預熱步、5,000 回放容量、2 局評測。

```powershell
python -m miae01_dqn.runner --smoke --seed 1 --device cpu
```

三局評測範例沿用相同訓練檔位，每局上限 18,000 原始幀：

```powershell
python -m miae01_dqn.runner --smoke --config configs/smoke-evaluation.yaml --seed 1 --device cpu
```

現有 CLI 的局數開關為 `--episodes`；單局幀數上限透過 YAML 的 `eval.max_episode_frames` 設定。命令列明確指定的局數優先於 YAML，例如：

```powershell
python -m miae01_dqn.runner --smoke --config configs/smoke-evaluation.yaml --episodes 2 --seed 1 --device cpu
```

`--smoke` 固定訓練步數與預熱檔位。完整實驗使用下一節命令；三局範例用於冒煙驗收。

## 三、完整實驗入口

依團隊種子安排調整 `--seed`。本命令使用預設 30 局評測、ε=0.05，每 1M 名義訓練幀評測一次。

```powershell
python -m miae01_dqn.runner --seed 1 --device cuda --replay-capacity 200000 --total-agent-steps 2500000 --checkpoint-every-steps 50000 --save-checkpoints
```

`--save-checkpoints` 只維持舊語義：最終寫出 `agent.pt`。若要可續跑，必須另外
加 `--checkpoint-every-steps N`；它會週期性寫入經原子替換與結構驗證的
`checkpoint.pt`（200k 容量約 5.6 GB，請確認磁碟空間）。中斷後從同一 run 目錄接續：

```powershell
python -m miae01_dqn.runner --resume-from runs/<實際目錄名稱>
```

`--resume` 是 `--resume-from` 的別名，參數可給 run 目錄或 `checkpoint.pt` 檔案。
只有 `--total-agent-steps`（不得低於 checkpoint 已存步數）、`--save-checkpoints` 與
`--checkpoint-every-steps` 可在續跑時調整；種子、裝置、演算法超參數與
`--config`／`--smoke` 都不能和 `--resume-from` 併用。從 checkpoint 檔接續並延長
至 3M 步的範例：

```powershell
python -m miae01_dqn.runner --resume-from 'runs/<實際目錄名稱>/checkpoint.pt' --total-agent-steps 3000000 --checkpoint-every-steps 50000
```

精確續跑要求相同的 torch、NumPy、gymnasium 與 ALE 版本；CUDA run 另須同一 GPU
型號與 CUDA/cuDNN runtime，載入時會拒絕不符的 checkpoint。`checkpoint.pt` 必須和
同一個 run 的 `metrics.jsonl` 一起保留／複製；續跑會截掉 checkpoint 之後的日誌列與
評測，若前綴不符會拒絕。已有 `result.json` 的目錄不能再續跑。延長步數時
`config.json` 會改寫為實際解析後的設定，原設定保留為 `config.initial.json`；中斷後
第一次成功續跑會把 `failure.json` 改名為 `failure.previous.json` 並追加
`resume.json`。細節與限制見 [checkpoint-resume.md](checkpoint-resume.md)。

先列出 runner 實際提供的續跑選項，再檢查受信任的完整 checkpoint：

```powershell
python tools/check_training_resume.py
```

```powershell
python tools/check_training_resume.py 'runs/<實際目錄名稱>/checkpoint.pt' --trusted-full
```

後者只讀取 checkpoint 並驗證 runtime／結構，不會啟動訓練；`agent.pt` 沒有回放、
trainer 與環境狀態，不能當完整 checkpoint 續跑。

CPU 執行時將裝置參數改為 `--device cpu`。本機首種子完整 GPU 紀錄為 11,688.96 秒，含定期評測；詳細數據見 [驗收紀錄](validation.md)。

## 四、輸出與檢查

預設目錄為 `runs/ALE-Pong-v5__seed1__cap5000__<UTC時間戳>/`（冒煙）；完整實驗名稱中的容量為 `cap200000`。`--log-dir` 可指定輸出父目錄；自訂 `--run-name` 時每次採用新名稱。

| 檔案 | 用途 |
|---|---|
| `config.json`、`environment.json` | 最終設定與執行環境 |
| `result.json` | `status=complete`、實際步數、更新次數及最終評測 |
| `evaluations.json` | 各輪逐局得分、均值與總體標準差 |
| `metrics.jsonl`、`events.out.tfevents.*` | 訓練指標與 TensorBoard 事件 |
| `curves.png`、`progress.json` | 回報／損失曲線與最近進度 |
| `agent.pt` | `--save-checkpoints` 產生的最終權重，Git 已排除 |
| `checkpoint.pt` | `--checkpoint-every-steps N` 產生的完整可續跑狀態，Git 已排除；須與 `metrics.jsonl` 同存 |
| `resume.json`、`config.initial.json` | 續跑紀錄與被改寫前的原始設定（僅續跑時產生） |
| `failure.previous.json` | 續跑成功後保留的前次失敗紀錄 |

列出本次產生的目錄後，將下一條命令中的目錄名稱替換為實際名稱：

```powershell
Get-ChildItem runs -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 5 Name
```

```powershell
Get-Content -Raw 'runs/<實際目錄名稱>/result.json' | ConvertFrom-Json | Select-Object status,train,evaluation
```

三局冒煙應完成 5,000 步、1,187 次更新，且 `evaluation.scores` 包含 3 個分數。既有 Runner 回歸涵蓋設定覆蓋、輸出產物、同名目錄保護及 Windows 寫檔重試：

```powershell
python -m pytest -q tests/test_config_network_runner.py
```

## 五、失敗用例回放（#50，PR #50）

本節命令已在 main 可用（[PR #50](https://github.com/benyinshisan/MIAE01E1-1/pull/50)
合併提交 `80ea7a0`），原始審核版本為 `f369ba8`。先安裝挑戰者依賴：

```powershell
python -m pip install -r requirements-pong-challenger.txt
```

此檔會帶入 `requirements.txt`，再固定 PettingZoo 1.28.0、multi-agent-ale-py 0.1.12
與 pygame-ce 2.5.7。真實回放需要三個不在 Git 的輸入：凍結目標 `$target`
（seed 1、500 萬決策的 `agent.pt`，SHA-256
`924f554ab4a130a80496926ac95e5e8750649df1be01ab3e2c701cb962d76bf2`）、學生權重
目錄 `$weights`（含 `agent-29102.pt`、`agent-29103.pt`、`agent-29104.pt`，由
`formal/formal-freeze.json` 驗哈希），以及新的輸出目錄 `$out`。ROM 由
`ale-py==0.10.1` 提供，SHA-256 應為
`41623e3c26148f96cbe77d56512845d224a63c8fe5bf90e38527155e39ec96d3`。

請先依實際路徑設定 `$target`、`$weights` 與 `$out`，並建立 `$out`；後續命令都從
倉庫根目錄執行。

先做不需要權重的 CPU 統計核驗；它會重算 `SHA256SUMS`、兩輪盲測、300 局正式矩陣、
搜尋幀帳與展示影片關聯：

```powershell
python tools/verify_pong_imitation_evidence.py --root docs/evidence/pong-imitation
```

成功時退出碼為 0，並印出下列 JSON（本機 CPU 實測）：

```json
{
  "formal_win_rate": 0.86,
  "formal_gate": true,
  "search": {
    "top_k": {"trials": 64, "frames": 19172, "unique_failures": 37},
    "uniform": {"trials": 64, "frames": 19792, "unique_failures": 25}
  },
  "demo_case": "formal-70304"
}
```

接著回放失敗開局前綴。`search/scenarios.json` 共有 320 個案例：64 個開發開局
（其中 35 個 `failure=true`）與 256 個未標註搜尋候選。命令會對每個 seed／前綴
重新執行兩次，檢查 0:0 計分板、畫面 SHA-256 與目標哈希：

```powershell
python -m miae01_dqn.pong_challenger verify-manifest --manifest 'docs/evidence/pong-imitation/search/scenarios.json' --target "$target" | Set-Content -Encoding utf8 "$out/prefix-replay.json"
```

輸出 JSON 的 `cases` 陣列應為 320 筆、`target_sha256` 等於上述目標哈希；本機 CPU
實測約 75 秒。此步只驗證開局與前綴，不重跑續局標籤。

若要把失敗標籤與失敗池整批重算，使用種子 `29102` 的學生作左方續局對手。先從
凍結紀錄取出學生哈希：

```powershell
$studentSha = (Get-Content -Raw 'docs/evidence/pong-imitation/formal/formal-freeze.json' | ConvertFrom-Json).students.'29102'.sha256
```

將原搜索的歷史排除清單解壓到新的搜索目錄，再執行完整搜尋：

```powershell
$searchOut = Join-Path $out 'search'
New-Item -ItemType Directory -Path $searchOut -ErrorAction Stop | Out-Null
@'
import gzip
import shutil
import sys
from pathlib import Path

source = Path('docs/evidence/pong-imitation/search/history.json.gz')
target = Path(sys.argv[1])
with gzip.open(source, 'rb') as compressed, target.open('xb') as expanded:
    shutil.copyfileobj(compressed, expanded)
'@ | python - (Join-Path $searchOut 'history.json')
if ($LASTEXITCODE -ne 0) { throw '解壓歷史排除清單失敗' }
python tools/run_pong_policy_conditioned_search.py --target "$target" --out "$searchOut" --opponent student --student "$weights/agent-29102.pt" --student-sha "$studentSha" --formal-gate 'docs/evidence/pong-imitation/formal/formal-gate.json' --execute
```

輸出目錄會包含 `plan.json`、`development-collection.json`、
`candidate-collection.json`、`scenarios.json`、`search.json` 與
`failure-pools.json`。封存紀錄的預期值為：64 個開發標籤中 35 個失敗、256 個候選、
每臂 64 次確認；全量失敗池 `uniform=25`、`top_k=37`，共同 19,172 幀窗口為
`24` 與 `37`。此步會在真實模擬器上重跑續局，耗時取決於 CPU/GPU 與前綴長度。

最後可重放正式矩陣中固定的九局（每個種子的第 1、50、100 局）。這需要目標與三份
學生權重，腳本會先驗證 `formal-protocol.json`、`formal-openings.json` 與權重哈希：

```powershell
python tools/replay_pong_imitation_formal.py --root 'docs/evidence/pong-imitation/formal' --target "$target" --student-dir "$weights" --out "$out/formal-replay-check.json"
```

成功時輸出 `{"verified_games": 9, ...}`，九局比分、幀數、結束狀態、普通得分與
發球罰分都必須和封存紀錄一致；本機 CPU 實測約 23 秒。上述命令未包含託管 Colab
或隊友獨立複跑。

## 六、跨種子統計與後續交付

三個種子的完整結果就位後，一條命令即可從原始日誌生成逐種子表、Paper vs Ours 表與學習曲線：

```powershell
python -m miae01_dqn.summary --runs-dir runs --output-dir docs/evidence/issue-28 --seeds 1,2,3
```

輸出 `summary.md`、`summary.json`、逐種子與學習曲線 CSV，以及 `learning_curve.png`。每個種子先取最終 30 局均值，主表再對種子均值計算均值與樣本標準差；缺少種子、訓練未跑滿、最終評測不是 30 局或設定不一致都會列出警告。50k/100k 容量消融已接入並可在同一張表重算；失敗搜索與回放命令已在第五節，PR #50 合併後即可用。

本指引完成 #29 的安裝、冒煙、主實驗、輸出檢查與失敗回放部分。失敗回放命令以 PR #50 合併提交 `80ea7a0` 為準（原始分支提交 `f369ba8`）；跨種子統計入口 #28 已可用。#13 的非實作者復跑紀錄（`docs/cross-tests-runner.md`，當時 69 passed）與 PR #32 的交叉驗證僅涵蓋其當時命令，本文件不聲稱託管 Colab 或隊友獨立複跑已完成，也不聲稱取得第五節所需的目標與學生權重。
