# Seed 1 訓練操作與跨機復現復盤

**署名：陈博文｜學號：2260031814**  
復盤日期：2026-12-01（北京時間）  
對應事項：[Issue #38](https://github.com/benyinshisan/MIAE01E1-1/issues/38)；關聯 #15、#24、#29、#43。

## 一、所查結果與證據範圍

本次查回 2026-11-15 至 11-16 的操作對話、Git 歷史、本機訓練檔案與原始模型，確認歸檔 seed 1 為 `runs/seed1_cap200k_complete/`：在 RTX 3080 Laptop GPU 上，以 `d3b95ba` 啟動，完成 2,500,000 決策步、621,875 次更新及十輪各 30 局評測，末輪原始分均值 **+8.466667**。本機 `agent.pt` 的 SHA-256 與 11 月 16 日驗收紀錄相同，模型檔案現仍可供交接。

[Issue #38](https://github.com/benyinshisan/MIAE01E1-1/issues/38) 記錄另一台 RTX 4070 Ti SUPER 的 seed 1 重訓均值為 **−14.866667**，相差約 **23.333333 分**。本報告逐檔核驗 3080 歸檔，並以該 Issue 的組員紀錄對照 4070 實驗。兩者分別保留來源；硬體、驅動與後端數值路徑作為待驗假設。

| 證據層級 | 本次使用的來源 | 可核實內容 |
|---|---|---|
| 當時操作對話 | 「繼續 Nature DQN 項目開發」，2026-11-15 至 11-16；啟動命令項 `exec-d3ee8e5d-ffd6-436c-abf9-a02225417ff6` | 工作目錄、解譯器、環境變數、命令參數、先失敗後重新啟動的次序 |
| 當時產物 | [完整歸檔](https://github.com/benyinshisan/MIAE01E1-1/tree/0d7c00115466dd4b6c64aebdbb0202b78efbd0a4/runs/seed1_cap200k_complete)、[原驗收紀錄](../runs/seed1_cap200k_complete/verification.json) | 有效設定、軟體版本、逐步指標、300 局評測、權重校驗值 |
| 本次離線核驗 | [機器可讀結果](evidence/issue-38/seed1-archive-audit.json)、[核驗程式](evidence/issue-38/verify_seed1_archive.py) | 原歸檔 Git blob 一致性、數值重算、JSON／TensorBoard 一致性、模型雜湊與有限值 |
| 小組對照紀錄 | Issue #38，查閱日 2026-12-01 | 4070 重訓、舊提交對照、早期 Q 值差異及後端比較 |

操作對話提供流程來源，Git 中的設定與原始紀錄提供可公開核對的依據。當時完整 stdout 另存於工作目錄上一層的 `full_training_complete.log`；其最後 JSON 與 `result.json` 對應。

## 二、檔案定位與版本

實際啟動目錄為 `C:\Users\22261\Documents\ChatGPT\MIAE01\MIAE01E1-1`。交接時的 `E:\Github\MIAE01E1-1` 為另一份本機工作副本；本次 seed 1 產物位於前者。

| 目錄／檔案 | 用途及辨識 |
|---|---|
| `runs/seed1_cap200k_complete/` | 本報告的完整 GPU 訓練；`status=complete`，10M 名義幀 |
| `runs/seed1_cap200k_full/` | 首次中斷實驗；保留 `failure.json`、部分指標及兩輪評測 |
| `runs/smoke_seed1_a/`、`smoke_seed1_b/` | 兩次同種子 GPU 冒煙；各 5,000 步、5k 回放、短預熱、2 局評測 |
| `runs/clean_cpu_smoke/` | 另建乾淨 Conda 環境的 CPU 安裝驗證 |
| `config.json`、`environment.json` | 本次完整訓練啟動時寫出的有效設定與版本 |
| `metrics.jsonl`、TensorBoard events | 11,882 條 JSON 指標；events 另記錄 RSS |
| `evaluations.json`、`result.json` | 十輪逐局原始分、最終統計及訓練計數 |
| `curves.png`、`evaluation_curve.png` | 訓練曲線及獨立評測曲線 |
| `verification.json` | 11 月 16 日原驗收結論與 checkpoint SHA-256 |
| `agent.pt` | 本機原始模型，27,006,150 bytes；依專案約定保存在 Git 之外 |

成功運行的啟動提交為 [`d3b95ba4ec181c76b9cb3632e7da05fc6f3750ed`](https://github.com/benyinshisan/MIAE01E1-1/commit/d3b95ba4ec181c76b9cb3632e7da05fc6f3750ed)。其中 Agent／Runner 基礎實作來自 `0a39511`，`d3b95ba` 加入 Windows JSON 寫入重試。最終成果歸檔提交為 `0d7c00115466dd4b6c64aebdbb0202b78efbd0a4`，經 PR #23 交付；啟動版本與成果歸檔版本須分別記錄。

長跑期間另有文件、驗收與 `eps=0` 邊界修正提交。運行中的 Python 已載入訓練模組，後續 Git 提交不代表該進程重新載入新程式。本次另查 `d3b95ba → d1af1f5`：套件差異為 `agent.py` 的零 epsilon 保護，以及新增 `summary.py`。本實驗 `optim.eps=0.01`，此保護沿用相同非零數值；新增匯總模組不在 Runner 訓練呼叫鏈中。

## 三、當時操作流程

1. 在獨立工作副本整合小組已有 Config、Network、EnvFactory、ReplayBuffer、Trainer，完成 Agent、Evaluator 與 Runner；依 `docs/architecture.md` 的八模組介面和計數契約執行。
2. 使用既有 `miae01-dqn` CUDA 環境；將缺少的 ALE、OpenCV、測試、紀錄與繪圖依賴裝入工作區 `.deps`，以 `PYTHONPATH` 注入。這是當時完整 GPU 訓練的實際載入方式。
3. 執行兩次同種子 5k GPU 冒煙，對比在線／目標網路張量與評測結果；當時紀錄顯示逐元素相同。另有 57 項回歸測試通過的紀錄。冒煙使用短預熱，參數與完整實驗分開歸檔。
4. 首次完整運行名為 `seed1_cap200k_full`，stdout 寫入 `full_training.log`。在約 504k 步發生 Windows `PermissionError [WinError 5]`：`progress.json.tmp` 無法替換 `progress.json`。最後成功寫出的進度為 **503,000 步**；已完成 1M、2M 幀兩輪評測。
5. 提交 `d3b95ba`，將 JSON 替換改為最多 100 次嘗試、失敗間隔 0.05 秒，並增加模擬占用測試。重新建立 `seed1_cap200k_complete`，**從初始化開始訓練**。兩次運行的記錄各自保存，未拼接失敗運行的回放或權重。
6. 成功運行的 TensorBoard 檔名時間戳為 **2026-11-15 21:22:14 +08:00**，代表事件檔建立時間。訓練持續約 3.25 小時；原驗收時間為 **2026-11-16 00:37:30 +08:00**。
7. 長跑期間另建 `E:\Codex\MIAE01E1-1\clean-env`，完成 CPU 安裝／冒煙驗證。最後 60 項測試、34.83 秒的證據來自該乾淨 CPU 環境；完整 seed 1 始終使用原 CUDA 環境與 `.deps`。
8. 訓練結束後保存 `agent.pt`、結果與曲線，逐項核對計數、逐局分數、events、模型有限值及 SHA-256，將輕量結果提交 PR #23。

### 啟動命令重建

下列單一 PowerShell 命令按對話中的環境變數與參數重建，工作目錄為上述實際副本。它記錄歷史流程；若再做對照，應在固定提交的獨立工作區使用新的 `--run-name`，保留歸檔原檔。

```powershell
& { $env:PYTHONPATH='C:\Users\22261\Documents\ChatGPT\MIAE01\.deps'; $env:MPLCONFIGDIR='C:\Users\22261\Documents\ChatGPT\MIAE01\.mpl'; $env:PYTHONIOENCODING='utf-8'; & 'E:\miniforge3\envs\miae01-dqn\python.exe' -B -m miae01_dqn.runner --seed 1 --device cuda --replay-capacity 200000 --total-agent-steps 2500000 --run-name seed1_cap200k_complete --save-checkpoints > ..\full_training_complete.log 2>&1; $trainingExit=$LASTEXITCODE; Get-Content ..\full_training_complete.log -Tail 12; exit $trainingExit }
```

當時命令未指定 `--config` 或 `--smoke`，其餘設定來自該提交的 Config 預設值；判讀有效參數以同次運行的 `config.json` 為準。

## 四、訓練環境及依賴來源

| 項目 | 當時設定／版本 | 依據 |
|---|---|---|
| 執行方式 | 本機 Windows、PowerShell，單 GPU | 操作對話及 stdout |
| GPU | NVIDIA GeForce RTX 3080 Laptop GPU；events 主機名 `R9000K` | `environment.json`、events 檔名 |
| Python | 3.12.16 | 當時環境檢查與 `docs/validation.md` |
| 解譯器 | `E:\miniforge3\envs\miae01-dqn\python.exe` | 啟動命令 |
| PyTorch | 2.4.1+cu121 | 同次 `environment.json` |
| NumPy | 2.5.4 | 同次 `environment.json` |
| Gymnasium | 1.0.0 | 同次 `environment.json` |
| ALE | 0.10.1；stdout 為 `0.10.1+6a7e0ae` | 同次版本欄位與 stdout |
| 額外依賴目錄 | `C:\Users\22261\Documents\ChatGPT\MIAE01\.deps` | 對話安裝命令、啟動 `PYTHONPATH` |
| 繪圖設定目錄 | 工作區 `.mpl` | 啟動 `MPLCONFIGDIR` |
| 啟動可用記憶體 | 20,557,602,816 bytes | 同次 `environment.json`；非整機記憶體容量 |

保留的 `.deps` 安裝中繼資料另顯示 OpenCV headless **5.0.0.93**、TensorBoard **2.21.0**、PyYAML **6.0.3**、psutil **7.2.2**、matplotlib **3.11.2**、pytest **9.2.0**。這些數字屬本次查回的依賴目錄證據；當時 Runner 的逐次環境檔僅自動寫出上表的 torch／numpy／gymnasium／ALE 版本。`pip freeze` 只查 Conda 目錄，可能漏掉以 `PYTHONPATH` 優先載入的套件，跨機核對應同時記錄模組的 `__file__`。

歷史環境檔的欄位未包含 GPU driver、cuDNN runtime、Windows build、ROM 雜湊、TF32 有效開關及完整依賴鎖定清單。`+cu121` 是 PyTorch 套件構建標記，不能代替原 GPU driver 的版本紀錄。若讀取原電腦今日的版本，應標為「2026-12-01 現況」，與 11 月 15 日環境分列。

## 五、完整有效參數

下列數值逐項取自 [config.json](../runs/seed1_cap200k_complete/config.json)，完整巢狀結構亦收入本次核驗 JSON。

| 區塊 | 參數 | 值 |
|---|---|---|
| Env | `env_id` | `ALE/Pong-v5` |
| Env | `frame_size / frame_stack / action_repeat` | `84 / 4 / 4` |
| Env | `noop_max / frameskip / repeat_action_probability` | `30 / 1 / 0.0` |
| Env | `episodic_life / clip_reward / grayscale / max_and_skip` | 均為 `true`；前兩項用於訓練環境 |
| Optim | `kind / lr` | `rmsprop / 0.00025` |
| Optim | `momentum / alpha / eps` | `0.95 / 0.95 / 0.01` |
| Optim | `td_error_clip / grad_clip_norm` | `1.0 / null` |
| Algo | `gamma / batch_size / replay_capacity` | `0.99 / 32 / 200000` |
| Algo | `replay_start_frames / learn_every_steps` | `50000 / 4` |
| Algo | `target_update_every_updates` | `10000` |
| Algo | `eps_start / eps_end / eps_decay_frames` | `1.0 / 0.1 / 1000000` |
| Algo | `total_agent_steps / action_repeat` | `2500000 / 4` |
| Eval | `every_frames / episodes / epsilon` | `1000000 / 30 / 0.05` |
| Eval | `max_episode_frames` | `18000` |
| Run | `seed / device / run_name` | `1 / cuda / seed1_cap200k_complete` |
| Run | `log_dir / save_checkpoints` | `runs / true` |

### 影響訓練軌跡的實作細節

- **觀測與網路：** 4×84×84 灰階堆疊、`uint8` 回放，Network 轉 `float32` 後除以 255。Nature CNN 為 32 個 8×8／stride 4 卷積、64 個 4×4／stride 2、64 個 3×3／stride 1、512 隱藏單元與動作輸出；採 PyTorch 層的預設初始化，再複製 target。
- **環境順序：** ALE `frameskip=1`、sticky action 機率 0 → NOOP（1 至 30）→ 4 次 MaxAndSkip → 訓練用 EpisodicLife → FIRE reset → 訓練用 reward sign clipping → `INTER_AREA` resize → RGB 灰階 → frame stack。評測保留整局原始獎勵。
- **種子：** Python random、NumPy 全域、torch CPU／CUDA 均設 1；Agent 探索 RNG 與 ReplayBuffer 採樣 RNG 各設 1；訓練環境只在第一次 reset 注入 seed 1，其後延續亂數流。
- **計數：** `nominal_frames = decisions × 4`；NOOP／FIRE／reset 與提早終止使這個標籤不同於逐幀實測 ALE 總耗用。預熱為 12,500 決策步；Trainer 的迴圈索引從 0 起，首個更新在索引 12,500、即完成第 **12,501** 次決策之後。更新索引為 `range(12500, 2500000, 4)`，共 621,875 次。
- **探索與 target：** ε 從索引 0 起線性衰減，250,000 決策步到 0.1；預熱末約 0.955，並非整段均勻隨機預熱。每 10,000 次梯度更新複製 target，不能換成每 10,000 決策步。
- **TD 與 RMSProp：** target 為 `r + 0.99 × (1−done) × max Q_target(s′)`；時間截斷與真正終止分開處理。批次 Huber 導數裁至 ±1，反向傳播用 **sum**，日誌記錄 **mean**。自訂 centered RMSProp：`m←.95m+.05g`、`v←.95v+.05g²`、`θ←θ−.00025g/√(max(v−m²,0)+.01)`。此處 `momentum=.95` 是梯度均值衰減，並非另加速度動量；epsilon 位於平方根內。以其他庫預設 optimizer 直接替換會改變更新。
- **確定性設定：** 原 Runner 明確設 `cudnn.deterministic=True`、`cudnn.benchmark=False`、`torch.set_num_threads(1)`；訓練路徑未啟用 AMP。原碼未額外設定 `torch.use_deterministic_algorithms` 或 TF32 開關，其有效值應由實際後端採集。

原實驗依專案凍結時鐘執行，與論文／公開 Torch7 的預熱、探索與 target 時鐘差異已載於 [paper-code-audit.md](paper-code-audit.md)。復盤時應先重現歸檔實作；若修改為另一組論文口徑，須另列實驗設定與結果。

## 六、結果重算與資料完整性

| 名義訓練幀 | 評測局數 | 原始分均值 |
|---:|---:|---:|
| 1,000,000 | 30 | −21.000000 |
| 2,000,000 | 30 | −20.866667 |
| 3,000,000 | 30 | −20.266667 |
| 4,000,000 | 30 | −21.000000 |
| 5,000,000 | 30 | −18.166667 |
| 6,000,000 | 30 | −17.066667 |
| 7,000,000 | 30 | −14.100000 |
| 8,000,000 | 30 | −8.700000 |
| 9,000,000 | 30 | −8.566667 |
| 10,000,000 | 30 | **+8.466667** |

末輪 30 局原始分依序為：

```text
2, 11, 10, 14, 4, 14, 3, 6, -18, 1, 20, 18, 2, 15, 14,
3, 15, 12, -2, 2, 3, 19, 18, 14, 11, 8, 15, 1, 10, 9
```

重算均值為 **8.466666666666667**，局間總體標準差為 **7.894020240381676**（`ddof=0`）；按隨機基線 −20.7、人類基線 9.3 歸一化為 **97.222222%**。此標準差描述同一策略的 30 局，與三個訓練種子均值的樣本標準差分開使用。

`train.final_return_mean=-8.47` 是訓練末 100 個已結束 episode 的原始回報平均；`evaluation.mean=+8.466667` 是獨立環境、ε=0.05 的末輪評測。兩者策略、資料來源與時點不同，須按欄位辨識。

原訓練記錄 1,874 個訓練 episode，迴圈耗時 **11,688.964623 秒**（含定期評測）；Runner 計時 **11,690.270660 秒**，在最後保存權重／繪圖前取值。TensorBoard 採樣的峰值 RSS 為 **6,739,853,312 bytes（6.277 GiB）**，屬進程主記憶體。

本次離線核驗通過：11,882 條指標均為有限值；epsilon／Q／SPS 的 2,500 個紀錄點連續；十輪、300 局統計一致；訓練末 100 episode 平均一致；JSON 與 TensorBoard 對應標量一致（允許 event float32 儲存精度）；十個輕量產物的 Git blob 與 `0d7c001` 歸檔一致；policy／target 張量均為有限值。機器可讀證據分列本機實體檔 SHA-256 與 Git 歸檔內容 SHA-256，以容納 Windows 換行轉換。

### 原始 checkpoint

```text
相對路徑：runs/seed1_cap200k_complete/agent.pt
大小：27006150 bytes
SHA-256：d69c13b900d9063b750f31de4dc58f0bf7260442044e42f5c3794fa783c24535
```

以上雜湊於 2026-12-01 直接重讀本機檔案確認，與 2026-11-16 的 `verification.json` 相同。此一致性證明現存檔案與當時驗收檔案相同；策略表現另以固定協議載入後評測驗證。

模型包含 `policy / target / optimizer / rng`；`rng` 是 Agent 探索狀態。ReplayBuffer、Trainer 計數、ALE／wrapper 狀態與 Evaluator RNG 均不在此 checkpoint 中。因此它可用於策略復評，完整中斷續訓屬 #40 的另一項功能。原件由陈博文本機保管，位於第二節工作副本的相對路徑；小組取得副本後先比對上述雜湊，再另存復評結果。Git 中保留校驗資訊與日誌。

## 七、跨機復現問題的判讀

### 現有對照證據

Issue #38 報告：4070 上以 `d1af1f5` 重訓，及以 `d3b95ba` 搭配 NumPy 2.5.4 對照，十輪評測、末輪 30 局向量與 checkpoint SHA 均一致；其權重 SHA 為 `df0cf1ffb1ffe19671c3df10e739821c8262e59129c9f45d379a59d45aab9ec2`。這支持「該 4070 對照中，這兩個程式版本與該 NumPy 版本切換未改變結果」。本次本地 Git 原始碼差異核對與此描述相符。

3080 歸檔在第 1,000 步的 `q_values` 為 **0.022854972630739212**，本次由原 JSON 再讀確認；Issue #38 的 4070 對照值為 **0.02285108156502247**，差約 **3.8911×10⁻⁶**。此時尚在 12,500 步預熱期，故該已觀測差異出現在首次梯度更新之前。`q_values` 是當時觀測的最大 Q 值，單憑兩個純量尚不能判定兩機輸入觀測與初始化權重逐位相同，也不能定位更早未記錄的分叉。

Issue #38 另在 4070 同一觀測／網路上切換 CPU、CUDA/cuDNN 與 CUDA 關閉 cuDNN，觀察到約 6.05×10⁻⁶ 的後端差異。此結果為後端數值路徑假設提供線索；要歸因於兩台機器的 GPU／driver／cuDNN，仍需原機的配對觀測、初始權重及後端資訊。PyTorch 官方亦說明，不同版本、平台及 CPU／GPU 間不保證完全一致的結果；確定性設定有助於固定執行條件，並非跨平台逐位相同的保證。[官方 reproducibility 說明](https://docs.pytorch.org/docs/stable/notes/randomness.html)

### 最終權重復評與原第十輪評測的差別

原 Runner 只建立一個 Evaluator，其私有 RNG 種子為 **10001**。每輪開始先抽一個環境 seed，30 局的 ε=0.05 探索又持續消耗同一 RNG；第十輪承接前九輪的狀態。傳入 `at_frame=10000000` 只設定結果標籤，不會把 RNG 推進至原第十輪。

因此，載入原 `agent.pt` 後新建 seed 10001 的 Evaluator，可測量該策略在新一組開局下的得分；它與原第十輪並非相同的隨機序列。原 checkpoint 未存 Evaluator 狀態，僅跳過九次環境 seed 抽樣也不能重建其中逐步探索消耗。獨立復評應事先固定相同開局與探索序列，將復評分數另存，再比較兩台機器的同一權重表現。

### 建議的小組核對次序

| 次序 | 配對操作 | 要保留的產物與判讀 |
|---|---|---|
| 1 | 交接本次已找到的原始 `agent.pt`，校驗 SHA-256 | 先確認使用 3080 原件；與 4070 重訓權重分開命名 |
| 2 | 對原件採同一組預定開局與探索協議，在兩台機器復評 | 各 30 局原始分、環境 seed、ε、時限、終止原因、來源權重 SHA；與歷史第十輪分列 |
| 3 | 固定 `d3b95ba` 及完整設定，採集啟動指紋 | Python／torch／NumPy／ALE／OpenCV 版本與載入路徑，GPU／driver／cuDNN／TF32，ROM 雜湊 |
| 4 | 在原 3080 做更新前短對照 | 初始 policy 張量、同一觀測 bytes 雜湊、全動作 Q 向量、前綴動作／獎勵；尋找首次分叉 |
| 5 | 依短對照結果安排完整重訓 | 新運行名、相同預熱／評測時鐘、十輪 30 局及新權重 SHA；將結論回填 #38、#24、#28 |

本次交付完成原始流程、參數、依賴來源及原件身份核對。跨機差異的下一個直接證據是「同一原始權重、固定評測協議」與「更新前同輸入／同權重」的配對比較；歸檔主表與重訓表各自保留，按新證據更新解釋。

## 八、本次核驗的重跑入口

在已安裝原驗證依賴的專案環境中，下列單一命令只讀取歸檔並輸出 JSON，不進行訓練，也不改寫原始運行檔案：

```powershell
python -B docs/evidence/issue-38/verify_seed1_archive.py --checkpoint runs/seed1_cap200k_complete/agent.pt --tensorboard
```

核驗程式的 `--checkpoint` 與 `--tensorboard` 為可選項；僅有 Git 輕量歸檔時可省略，輸出會保留實際核驗範圍。本次提交的 JSON 是包含本機模型與 events 的完整離線核驗結果。
