# REVIEW

已完成、等人審查的工作。未勾選代表還沒審查，不代表實作沒完成。審查通過就移除該項；審查發現新工作時，另開一項到 [TODO.md](TODO.md)。agent 目前停在哪裡見 [HANDOFF.md](HANDOFF.md)。

## Awaiting review

- [ ] `experiments/Pipeline/` 執行程式、`app/` 與 SASRec `node.py`
  - **Delivered:** `pipelines/` 改名 `experiments/Pipeline/`，加入 `python -m Pipeline.run`；新增 `app/`（執行程式與說明，尚未選定鏈路）；SASRec baseline 加 `node.py`，其他程式未動。既有資料夾都沒有搬動。
  - **Evidence:** 本機以 CE 設定訓練 4 epochs，5,000 位 validation 使用者經鏈路的名次與 SASRec 自己的評估完全相同（78 個命中，指標逐位相同）；`experiments/Pipeline/tests/test_run.py` 涵蓋只跑一次 test、設定不同時拒絕、可用 `core.compare`。
  - **Review focus:** 節點輸出格式 `[{"id", "score"}]` 與預設 50 件是否就是候選契約（見 TODO）；正式候選 `sasrec` 需要 SoC 上的權重，尚未執行。

- [ ] FMRec 5 個 seed 的 held-out test
  - **Delivered:** FMRec Experiment-log 2026-11-21 的 test 條目（seed 42–46，jobs 1175902、1176436–37、1177268）：Recall@10 0.0806 ± 0.0018、NDCG@10 0.0473 ± 0.0021，與論文並列；README 結果表、`experiments/Recall/INSIGHT.md`、FMRec INSIGHT 更新；TODO 移除此項。
  - **Evidence:** 平均、sd、95% CI 來自 `python -m core.compare --split test`（四個指標），每個 seed 的數字對照 `test/amazon2014-beauty/metrics.json`；從排名重算的指標與紀錄一致（沒有警告）。
  - **Review focus:** README 寫「論文的四個數字都在 95% CI 內」而不寫「重現」，因為論文用 50 件歷史與另一份資料處理；Expectation 標為事後記錄。

- [ ] TIGER `--dropout` 旗標與 dropout 0.2 結果（H8）
  - **Delivered:** `experiments/Recall/TIGER/baseline/train.py` 的選擇性 `--dropout`（預設 0.1，續訓拒絕更改，`settings.json` 記 `dropout_rate`）；`tiger-t5x-adafactor-dropout02-v1`（job 1175903）的結果填入事先登記的 Experiment-log 條目（2026-11-21），更新 TIGER H8、H7 與 Problems to solve；TODO 的正則化項改成容量（H4）。
  - **Evidence:** 預設 0.1 的固定 seed 回歸前後逐位相同；結果表的每個數字來自 run 的 `validation/amazon2014-beauty/step-*.json`，配對檢定來自 `python -m core.compare`（eval2k 對 dropout02）。
  - **Review focus:** 結論「正則化不提高上限，改查容量」只有單一 seed；train loss 由使用者從 SoC 的 `train/train.jsonl` 計算後回報（檔案不在 Git，Slurm log 已刪）。若要更確定，可補 seed。

- [ ] README 對外包裝：英文開頭、結果表、LICENSE
  - **Delivered:** README 開頭改成英文：一句話介紹、Beauty 結果表（論文 test／Kuriyo validation／Kuriyo test／狀態）、重現 FMRec 的指令、目錄說明；原本過時的「TIGER 0.034、尚無 test」段落移除，中文簡介接在後面。新增 MIT `LICENSE`（程式碼；資料依原站條款，不重新散布）。`/slurm-*.out` 加進 `.gitignore`，根目錄的 job 1167955 log 移除；SoC skill 與 README 改成需要時 `git add -f`。`experiments/Ranking/README.md` 開頭註明目前專注 Recall。依使用者決定，AGENTS.md、HANDOFF／TODO／REVIEW、`skills/` 留在根目錄。
  - **Evidence:** 結果表每個數字對照 `experiments/Recall/INSIGHT.md` 與 run 的 `metrics.json`；`run.sbatch` 確認 `MODEL=fmrec STAGE=all` 為 prepare → train；README 相對連結全部存在；docs lint 通過。
  - **Review focus:** FMRec「與論文相當」附了資料處理與歷史長度不同的但書；SASRec 論文數字取自 TIGER 論文表 3；著作權人寫 Git 作者名 Chao Chien Hung；重現指令用新 run 名稱 `fmrec-repro`，因為 `fmrec-beauty-v1` 的紀錄已在 Git，同名會被拒絕。

- [ ] 逐使用者排名輸出與 `python -m core.compare`
  - **Delivered:** `experiments/Recall/core/metrics.py` 的 `target_ranks`／`per_user`；`rank_full_catalog` 與 TIGER `evaluate` 回傳每位使用者的目標排名（前 10 名內的名次，否則 0）。`experiments/core/runs.py` 把它從指標取出另存 `validation/<set>/best-ranks.json`（best 更新時）與 `test/<set>/ranks.json`；`--eval-groups` 改成補齊缺的分組檔與排名檔（已有的不覆寫，全有才拒絕），讓既有 run 也能補排名。新增 `experiments/core/stats.py`（t 分佈、Welch、paired t、paired bootstrap、Holm，只用標準函式庫與 NumPy）與 `experiments/core/compare.py`（每個設定的平均 ± 標準差與 t 95% CI；對第一個設定做使用者配對檢定與 seed 層級 Welch，Holm 校正，依 README 規則給判定）。README 統計一節、`experiments/core/README.md`、docs [run-directory](docs/specs/run-directory-spec.md) 更新；TODO 移除此項，分組評估項目加上用排名做 SASRec H1 的配對檢定。
  - **Evidence:** 改動前後以固定 seed 跑 SASRec、FMRec（真實資料子集，含續訓與 test）與 TIGER（合成資料）：loss、validation、test 整體指標逐位相同；三個模型的排名檔以 Recall@10 重算與記錄值差 0。新增 `experiments/tests/test_compare.py`（t 分佈對照表值、Welch／paired t 公式、bootstrap、Holm、判定、拒絕不同使用者）；SASRec 整合測試檢查排名檔、指標 JSON 不含 `per_user`、刪掉排名檔後 `--eval-groups` 補回且分組檔不變；完整 unittest discovery 80 項通過；docs lint 通過。
  - **Review focus:** 排名檔每個約數百 KB，在 Git 白名單內（Beauty 每個 run 兩個）；配對檢定先對每位使用者平均各 seed 再配對，README 寫的 McNemar 沒實作；判定的「配對 p」取 paired t 與 bootstrap 兩者 Holm 後較大者；只比較使用者清單完全相同且同序的 run。

- [ ] 依目標熱門度分組評估（`--eval-groups`／`STAGE=groups`）
  - **Delivered:** `experiments/Recall/core/popularity.py`（依目標在 train 當目標的次數分 0、1–4、5 以上）；`ranking_metrics` 與 `rank_full_catalog` 可帶分組標籤，結果多一個 `groups`；三個 trainer 的 validation 與 test 指標都帶分組。`experiments/core/runs.py` 的 `evaluate_groups` 不訓練，只把 `best.pt` 再評估一次，寫 `validation/<set>/best-groups.json`，以及（只在已跑過 test 時）`test/<set>/groups.json`，並記錄整體數字與原紀錄的最大差 `max_abs_difference`。`run.sbatch` 新增 `STAGE=groups`。TODO 新增「以各論文自己的協定重現」。
  - **Evidence:** 改動前後以固定 seed 跑 SASRec、FMRec（真實資料子集，含續訓與 test）與 TIGER（合成資料）：loss、validation、test 整體指標逐位相同。新增分組指標、`STAGE=groups` 的測試；SASRec 整合測試確認重新評估的 `max_abs_difference` 為 0、不可覆寫。
  - **Review focus:** 分組依「當 train 目標的次數」，只出現在歷史裡的商品算 0；用的是該 run 實際訓練的 train（`--max-train-examples` 會影響分組）。test 的分組只對已跑過 test 的 run 做，避免變相多跑 test；它仍是同一 checkpoint 對 test 的第二次評估，只用來拆解，不用來選擇。

- [ ] SASRec／FMRec held-out test 紀錄；run 小型紀錄進 Git
  - **Delivered:** 兩個 Experiment-log 各加 Held-out test 條目（Expectation 標明事後補記），`experiments/Recall/INSIGHT.md` 加 test 對照表，SASRec／FMRec INSIGHT 加 test 事實。`.gitignore` 對 `experiments/Recall/**/runs/*/` 改成白名單：只追蹤 `settings.json`、`events.log`、`validation/`、`test/`；移除已無必要的「小型 run summary 匯出」TODO。
  - **Evidence:** 數字取自使用者貼上的 SoC `test/amazon2014-beauty/metrics.json`；`git check-ignore` 確認 checkpoint、`train/`、平版面 `config.json`／`latest.pt`、`hf-cache/` 仍被忽略，四種紀錄會被追蹤。
  - **Review focus:** 這兩次 test 的 job ID 未記錄（之後 `metrics.json` 自動記錄 revision 與 job ID）；`events.log` 的失敗事件含 traceback（會有 SoC 絕對路徑）；SID 的 runs 仍整個忽略。

- [ ] SASRec baseline 預設改成論文設定；`STAGE=test` 先檢查 checkpoint
  - **Delivered:** 預設 `--loss bce`、hidden 50、1 head；BCE 負例改成從使用者 train 序列沒出現過的商品中均勻抽（`sample_negatives`，同原始程式 `random_neq`），原本只避開目標。AGENTS.md：baseline 的預設值是家族論文的設定，其他設定是同一份程式不同參數的 run，以 `settings.json` 比對。`run.sbatch` 的 SASRec 預設 RUN_NAME 改為 `sasrec-paper-<分類>-v1`；`STAGE=test` 在找不到 best checkpoint 時先停並印出路徑；`evaluate_test_once` 把兩種拒絕原因分開。
  - **Evidence:** 改動前後以固定 seed（3,000 train／500 validation，2 epochs）跑 `--loss ce --hidden 64 --heads 2`：loss 與 validation 逐位相同。新增負例抽樣與預設值測試；SASRec 整合測試改用 BCE 預設，續訓與不中斷訓練的 loss 相同。用本機做出的平版面 run 驗證：不帶參數會被拒絕（模型設定不符），帶 `--loss ce --hidden 64 --heads 2` 會搬移並完成 test。完整 unittest discovery 69 項通過。
  - **Review focus:** 舊 BCE（只避開目標）沒有任何記錄過的 run，所以沒保留選項；負例只排除 train 序列中的商品，不含 validation／test 目標（原始程式同樣只看 train）；FMRec 的預設沿用作者程式，論文另提的 s=0.4 沒改。

- [ ] 多資料集、seed 與單一因素旗標；統計規則
  - **Delivered:** `run.sbatch` 的 `CATEGORY`、`SEED`、`TRAIN_ARGS`（皆驗證字元，train 與 test 共用）；`experiments/scripts/ensure_amazon_reviews_2014.py` 處理任一或全部三個 2014 分類，舊的 Beauty 腳本改為 wrapper；SID 生成改傳 `--items` 指定分類的 catalog。README 新增「實驗設計與統計檢定」（seed 數、命名、平均 ± 標準差與 95% CI、使用者配對檢定加 seed 層級 Welch、Holm 校正、只在 validation 選擇），AGENTS.md 規定比較前必讀。TODO 新增逐使用者排名輸出、Beauty 多 seed、SASRec BCE、Sports／Toys 四項。
  - **Evidence:** 新增 2 項 orchestration 測試（分類、seed、`TRAIN_ARGS` 傳到 train 與 test；TIGER 新分類用自己的 SID 與 run 名稱），並把無效 `CATEGORY`／`SEED`／`TRAIN_ARGS` 加入拒絕測試；完整 unittest discovery 67 項通過。Beauty 預設呼叫除多傳 `--category Beauty --seed 42`（與預設值相同）外不變。
  - **Review focus:** 預設 run 名稱在 Beauty 以外帶分類（`sasrec-toys_and_games-v1`、`tiger-paper-sports_and_outdoors-v1`）；`TRAIN_ARGS` 只允許英數、`_.=-` 與空白；統計規則的門檻（3／5 個 seed、兩種檢定都要 p < 0.05）是提議，請確認。

- [ ] 共用 run 目錄與訓練零件；Experiment-log 移到家族層
  - **Delivered:** 新增 `experiments/core/runs.py`（run 版面、`settings.json`、建立／續訓／只跑一次 test、checkpoint 含 RNG、`Selection` 選最佳與 early stop、共用 CLI 與裝置檢查）與 `experiments/Recall/core/evaluation.py`；`AsinSplit`、`load_catalog`、`read_examples` 移入 `experiments/Recall/core/data.py`，`experiment.py` 移到 `experiments/core/`。三個 baseline 改用它們。run 改成 `settings.json`、`train/`、`checkpoints/`、`validation/<set>/`、`test/<set>/`；舊的平版面在續訓或 test 時核對後搬移。Experiment-log 移到 `experiments/Recall/<family>/Experiment-log.md`，條目加 Variant 與資料／前處理。INSIGHT 補上 BCE 與 CE 的機制（SASRec H1）與冷啟動限制（`experiments/Recall/INSIGHT.md` H2、TIGER H7）。
  - **Evidence:** 重構前後以固定 seed 跑 SASRec、FMRec（真實資料子集）與 TIGER（合成資料），各含一次續訓與 test，loss、validation、test 指標逐位相同；舊版面 run 的搬移、拒絕與續訓在本機驗證；完整 unittest discovery 65 項通過（新增 `experiments/tests/test_runs.py` 3 項）；docs lint 通過。
  - **Review focus:** 舊 run 搬移後保留 `config.json`，`settings.json` 中未被核對的欄位取自搬移時的指令；`validation/` 檔名改為補零的 `epoch-000005.json`／`step-020000.json`；TIGER test 的 `selected_validation` 改存完整指標。smoke trainer 仍用舊版面。
- [ ] 每個變體一份 Experiment-log，INSIGHT／TODO 改成模板格式
  - **Delivered:** 新增 `experiments/Recall/{TIGER,SASRec,FMRec}/baseline/Experiment-log.md` 與 `experiments/Representations/SID/Experiment-log.md`；run 的逐 step 數字從 INSIGHT 搬進這些日誌，INSIGHT 只留結論並連結。七份 INSIGHT 加上建立／更新日期與日誌連結，根 INSIGHT 分 `### General`／`### Data`。TODO 改成 Agent-ready／Owner-led／Ideas；新增本檔。AGENTS.md、README 與 docs 跟著更新。
  - **Evidence:** 完整 unittest discovery 通過；docs lint 通過；搬移前後逐項比對過數字。
  - **Review focus:** 2026-11-19 以前的條目是事後補記，Expectation 依當時的動機補寫（各檔開頭已註明）；TIGER 的無編號假設改為 H6；已完成的 TODO 項目被移除（紀錄在 git 歷史）。
- [ ] `run.sbatch` 以 `MODEL` 訓練 SASRec 與 FMRec（`2c946fe`）
  - **Delivered:** `MODEL=tiger|sasrec|fmrec`；SASRec／FMRec 只接受 `STAGE=prepare|train|test|all`，有 `latest.pt` 就續訓，有目錄沒 checkpoint 就拒絕。
  - **Evidence:** `experiments/tests/test_run_sbatch.py` 新增 6 項 orchestration 測試並通過；SoC job 1165520（FMRec）已正常訓練。
  - **Review focus:** 同時提交多個 job 時要用 `STAGE=train`，`all`／`prepare` 會同時寫同一份切分，目前只有文件警告，沒有鎖。
- [ ] TIGER 的 T5X 式 Adafactor 選項（`83f321a`）
  - **Delivered:** `--adafactor-scale-parameter`／`ADAFACTOR_SCALE_PARAMETER`；續訓拒絕改變此設定。job 1165519 證實有效後，預設改為 T5X 式（1），`--no-adafactor-scale-parameter`／`0` 還原舊行為。
  - **Evidence:** TIGER baseline 測試通過；SoC job 1165519 前 1,500 steps 的 train loss 比 baseline 低約 1.0（validation 未出）。
  - **Review focus:** 預設改成 1 後，續訓舊 run（如 `tiger-paper-v1`）必須明確設 0；舊 `config.json` 沒有此欄位時視為 False。
- [ ] SASRec baseline（`17727c0`）
  - **Delivered:** `experiments/Recall/SASRec/baseline/`，原論文架構、預設 full-softmax CE，讀 Kuriyo ASIN 切分；本機完整 run validation Recall@10 0.0938。
  - **Evidence:** 變體測試通過；本機 run 紀錄見其 Experiment-log。
  - **Review focus:** 預設 CE 而非原論文的 BCE；本機 run 的 revision 早於程式 commit。
- [ ] FMRec baseline（`1ab74dc`）
  - **Delivered:** `experiments/Recall/FMRec/baseline/`，依作者程式 `1c39b17` 重新實作；與作者程式的差異列在其 README。
  - **Evidence:** 變體測試通過；SoC 完整訓練進行中。
  - **Review focus:** attention 改遮 padding key（作者程式遮 query 列）、s 預設 1.0（論文另提 0.4）。
- [ ] SoC 操作手冊（Kuriyo `c7d9de2`、Ludwigia `707a2c7`）
  - **Delivered:** Kuriyo `skills/nus-soc-slurm/SKILL.md` 改寫；Ludwigia 新增通用版 skill 與 Toolkit 項目。
  - **Evidence:** 內容來自本週的 SoC job 與 sacct／sinfo 輸出；兩邊都已推上 main。
  - **Review focus:** Ludwigia 是公開網站，確認沒有帳號、路徑或其他私人資訊；標了日期的節點觀察要不要保留。
