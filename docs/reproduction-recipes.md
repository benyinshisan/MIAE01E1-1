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

`--resume` 是 `--resume-from` 的別名。`checkpoint.pt` 必須和同一個 run 的
`metrics.jsonl` 一起保留／複製；續跑會截掉 checkpoint 之後的日誌列與評測，若前綴
不符會拒絕。只有 `--total-agent-steps`、`--save-checkpoints` 與
`--checkpoint-every-steps` 可在續跑時調整；延長步數時 `config.json` 會改寫為實際
解析後的設定，原設定保留為 `config.initial.json`。細節與限制見
[checkpoint-resume.md](checkpoint-resume.md)。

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

## 五、跨種子統計與後續交付

三個種子的完整結果就位後，一條命令即可從原始日誌生成逐種子表、Paper vs Ours 表與學習曲線：

```powershell
python -m miae01_dqn.summary --runs-dir runs --output-dir docs/evidence/issue-28 --seeds 1,2,3
```

輸出 `summary.md`、`summary.json`、逐種子與學習曲線 CSV，以及 `learning_curve.png`。每個種子先取最終 30 局均值，主表再對種子均值計算均值與樣本標準差；缺少種子、訓練未跑滿、最終評測不是 30 局或設定不一致都會列出警告。容量消融與失敗搜索的實際產物仍分別依賴 #27、#25/#26。

本指引完成 #29 的安裝、冒煙、主實驗與輸出檢查部分。失敗用例回放入口由 #25 提供；跨種子統計入口 #28 已可用。#13 的非實作者復跑紀錄與 PR #32 的交叉驗證相互對照。
