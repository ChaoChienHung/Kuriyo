# TIGER — Experiment Log

`Recall/TIGER/` 家族所有變體的實驗日誌，最新的日期在最上面；每個條目的 Details 以 **Variant** 標明變體，放在一起方便跨變體比較。超出單一 run 的結論整理到家族的 [INSIGHT.md](INSIGHT.md)；SID 本身的實驗記在 [SID Experiment-log](../../Representations/SID/Experiment-log.md)。

所有 run 都用 2014 Beauty 切分（131,413 train／22,363 validation，歷史上限 20）、seed 42（`train.py` 預設），validation 以全 catalog 的 unconstrained beam search（beam 10）評估。2026-11-19 以前的條目是事後依 log 補記；Expectation 依當時的動機補寫，不參考後來的結果。

## 2026-11-23

### 外部實作：RQ-VAE-Recommender（Botta）原封不動在 P5 Beauty 上執行（待執行）

#### Motivation

Kuriyo 的 TIGER 在 test 比論文低 14%，beam 寬度、dropout、參數量、商品描述都不是原因，資料切分也與 P5 相同。先看獨立的社群實作在同一份資料上能到多少：如果它也低於論文，差距可能在論文沒寫的細節；如果它明顯較高，再逐項找出差異。

#### Details

- **Variant:** 外部實作，不是 Kuriyo 的變體。來源：Edoardo Botta, [RQ-VAE-Recommender](https://github.com/EdoardoBotta/RQ-VAE-Recommender)（MIT，commit `957d32bda43958ba641ae919abb1092ac6738798`，[Zenodo](https://doi.org/10.5281/zenodo.22076163)），實作 Rajput et al., [Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065)（NeurIPS 2023）。
- **Baseline:** Kuriyo `baseline` 的 3 個 seed（validation Recall@10 0.0806 ± 0.0006）與 `tiger-t5x-adafactor-v1` 的 test（0.0556）；論文 test 0.0648。
- **Change:** 整套換成外部程式：P5 Beauty（與 Kuriyo 切分逐使用者相同）、sentence-t5-xxl 商品向量、它附帶的 RQ-VAE checkpoint（`checkpoint_399999.pt`）、`configs/decoder_amazon.gin`（d_model 384、6 heads、d_ff 1024、4 層、AdamW lr 1e-3、weight decay 1e-4、batch 640、10k iterations、10k warmup 的 inverse-sqrt、限制在既有 SID 的生成 top 10）。程式唯一改動：`wandb_logging=False`。環境：它的 requirements 只有下限，`sentence-transformers` 固定在 5.3.0（5.4.0 起拒收它傳入的 pandas Series；第一次提交 job 1189939 在編碼商品文字時失敗，log 印出實際安裝的版本）。
- **Data:** P5 `P5_data.zip`（程式自動從 Google Drive 下載）。
- **Environment:** SoC（待提交）；需要 24 GB 以上的 GPU（sentence-t5-xxl）。
- **Command:** `EXTERNAL=botta sbatch --export=ALL --gpus=a100-40:1 experiments/scripts/external_tiger.sbatch`
- **Artifacts:** Slurm log（`git add -f` 推上後記 commit）；`third_party/botta/` 不進 Git。

#### Settings

- 全部是外部程式的設定（上方 Change）。評估：它每 1,000 步在 **test** 上算 h@1／5／10 與 NDCG（只在前 10 名內計分），沒有 validation 選模；它的最佳值是對 test 挑過的，偏樂觀。

#### Expectation

run 前寫下（2026-11-23）：最後一次評估的 test h@10 在 0.050–0.065，曲線最高點比最後一次高不到 0.005。若高於 0.065，差距的來源在 Kuriyo 的實作，下一步逐項比對（d_model 384、AdamW、限制解碼、sentence-t5-xxl SID）；若低於 0.060，代表獨立實作也到不了論文。

#### Key Metrics

- 每 1,000 步的 test h@5、h@10、NDCG；最後一次與最高值；訓練時間。

#### Results

待執行。

#### Conclusion

待執行。

### 加入商品描述的 SID：`tiger-t5x-adafactor-desc-v1`（H3）

#### Motivation

測試商品文字加入 description 是否改善 TIGER（社群實作的做法，見 [SID Experiment-log](../../Representations/SID/Experiment-log.md) 2026-11-23）。H3 曾顯示換掉塌縮的 SID 只帶來小幅改善，這次只換 SID 的文字來源。

#### Details

- **Variant:** `baseline`（`SID_TEXT` 與 `--texts` 是 2026-11-23 加入的選擇性設定，預設 catalog 文字不變；`settings.json` 另記 `data.sid.text_source`）
- **Baseline:** `tiger-t5x-adafactor-eval2k-v1`（seed 42，SID `tiger-paper-v1`，最佳 20k，Recall@10 0.0800）。
- **Change:** SID `tiger-paper-v1` → `tiger-desc-v1`（只換文字來源）。
- **Data:** 2014 Beauty；validation 22,363 筆。
- **Environment:** SoC job 1186471，程式 `8ceeceb`。
- **Command:** `SID_TEXT=description SID_RECIPE=stable SID_VERSION=tiger-desc-v1 RUN_NAME=tiger-t5x-adafactor-desc-v1 TRAIN_ARGS="--eval-every 2000 --steps 40000" STAGE=all sbatch --export=ALL --job-name=kuriyo-tiger experiments/scripts/run.sbatch`（prepare 檢查 → 建文字檔 → SID → materialize → train）
- **Artifacts:** `Recall/TIGER/baseline/runs/tiger-t5x-adafactor-desc-v1/`。

#### Settings

- 與 baseline 相同（論文模型、dropout 0.1、T5X 式 Adafactor、batch 256、每 2k step 評估、40k step、seed 42、beam 10），**不同**：SID 版本 `tiger-desc-v1`。

#### Expectation

run 前寫下（2026-11-23）：學習曲線與 baseline 相似，最佳 step 在 14k–26k；最佳 validation Recall@10 在 0.077–0.085。差距在 ±0.003 內不下結論（單一 seed）；若高於 0.083，再補 seed。1–4 組可能稍好（描述讓冷門商品與相似商品的 SID 更接近），但仍低於 0.02。

#### Key Metrics

- 每 2k step 的 validation Recall@10／NDCG@10、分組、無效 beam；最佳 step；對 baseline 的逐使用者配對。

#### Results

SoC job 1186471（程式 `8ceeceb`；含建文字檔、SID 20,000 epochs 與 TIGER 40k step）。

| step | 10k | 14k | 18k | 20k | 22k | 26k | 30k | 34k | 40k |
|---|---|---|---|---|---|---|---|---|---|
| 描述 SID | 0.0762 | 0.0781 | 0.0785 | 0.0798 | **0.0783** | 0.0790 | 0.0748 | 0.0711 | 0.0719 |
| baseline | 0.0739 | 0.0779 | 0.0775 | **0.0800** | 0.0782 | 0.0771 | 0.0759 | 0.0729 | 0.0713 |

- **最佳**（以 NDCG@10 選）：22k，Recall@10 0.07834、NDCG@10 0.04367、Recall@5 0.05424、NDCG@5 0.03591；無效 beam 0.09%。分組：1–4 組 0.0107（baseline 0.0134）、5+ 組 0.0961（0.0975）。
- **對 baseline 的逐使用者配對（單一 seed）：**Recall@10 −0.0017（p 0.35，CI [−0.0051, +0.0019]）；NDCG@10 +0.0002（p 0.82）。
- **SID：**詞表 2,805（baseline 2,780），所以最大碰撞群是 34 件（baseline 9 件）；碰撞群組數與碼本使用率在 SoC 的 SID `manifest.json`，未推上 Git。
- **對照 Expectation：**曲線相似、最佳在 14k–26k（是）；最佳 0.077–0.085（是）；±0.003 內不下結論（差 −0.0017，不下結論）；1–4 組稍好（否，0.0107 對 0.0134，單一 seed）。

#### Conclusion

加入商品描述沒有改善 TIGER：Recall@10 −0.0017、NDCG@10 +0.0002，都在單一 seed 的雜訊內。描述反而讓最大碰撞群從 9 件變成 34 件（推測：長描述在 Sentence-T5 截斷後，相似商品的向量更接近）。與 H3 一致：在目前的設定下，SID 的文字來源不是 TIGER 與 item-ID 模型差距的主因。不補 seed。

### Beam 寬度：`tiger-t5x-adafactor-eval2k-v1` 以 beam 10／20／50／100 重新評估 validation

#### Motivation

TIGER 的 top-10 是 10 個 beam 的近似：beam search 不保證找到分數最高的 10 個 SID，無效 beam 也占位置。SASRec／FMRec 對全 catalog 精確排名，所以 beam 10 可能低估 TIGER。社群實作 [NonameUntitled/tiger](https://github.com/NonameUntitled/tiger) 用 100 個 beam、取前 20，Beauty test Recall@10 0.0582（他們的資料處理）。不重新訓練，只量 beam 寬度的影響。

#### Details

- **Variant:** `baseline`（`--eval-beams` 是 2026-11-23 加入的選擇性旗標；預設評估不變，固定 seed 前後逐位相同）
- **Baseline:** 同一個 `best.pt`（20k）在訓練時的 beam 10 評估（`best.json`：Recall@10 0.08000）。
- **Change:** 評估的 beam 寬度 10 → 20、50、100，並丟掉無效與重複的 beam；beam 10 也用丟掉的規則重評一次，分開這兩個效果。
- **Data:** 2014 Beauty SID `tiger-paper-v1`；validation 22,363 筆。不碰 test。
- **Environment:** SoC job 1186531，程式 `8ceeceb`。
- **Command:** `SID_RECIPE=stable SID_VERSION=tiger-paper-v1 RUN_NAME=tiger-t5x-adafactor-eval2k-v1 STAGE=beams sbatch --export=ALL --job-name=kuriyo-tiger experiments/scripts/run.sbatch`；比較：`python -m core.compare --metric recall@10 --setting beam10 Recall/TIGER/baseline/runs/tiger-t5x-adafactor-eval2k-v1 --setting beam100 Recall/TIGER/baseline/runs/tiger-t5x-adafactor-eval2k-v1/validation/amazon2014-beauty/best-beam100-ranks.json`（其他寬度與 NDCG@10 同理）。
- **Artifacts:** `Recall/TIGER/baseline/runs/tiger-t5x-adafactor-eval2k-v1/validation/amazon2014-beauty/best-beam{010,020,050,100}{,-ranks}.json`。

#### Settings

- 模型與 checkpoint 不變（20k 的 `best.pt`），eval batch 16；**不同**：beam 寬度、無效與重複 beam 不占名次。

#### Expectation

run 前寫下（2026-11-23）：beam 10 加上丟掉無效 beam 的規則幾乎不變（無效 beam 只有約 0.06%，差 < 0.001）。Recall@10 隨 beam 寬度上升且邊際遞減：beam 20 高 0.002–0.006，beam 100 高 0.004–0.012（約 0.084–0.092）；NDCG@10 上升較少。與 SASRec CE（0.1024）的差距縮小但不會消失。配對檢定下 beam 100 對 beam 10 顯著（同一模型，只反映評估）。

#### Key Metrics

- 每個寬度的 validation Recall@5/10、NDCG@5/10、分組；對 beam 10 的逐使用者配對差；評估時間。

#### Results

SoC job 1186531（程式 `8ceeceb`），4 個寬度共約 6 分鐘（beam 100 約 2 分鐘）。

| beam | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | 無效 beam | 1–4 組 R@10 | 5+ 組 R@10 |
|---|---|---|---|---|---|---|---|
| 訓練時（10，無效占位） | 0.05290 | 0.08000 | 0.03467 | 0.04344 | 0.06% | 0.0134 | 0.0975 |
| 10 | 0.05290 | 0.08000 | 0.03467 | 0.04344 | 0.06% | 0.0134 | 0.0975 |
| 20 | 0.05317 | 0.08129 | 0.03483 | 0.04388 | 0.13% | 0.0134 | 0.0992 |
| 50 | 0.05321 | 0.08121 | 0.03483 | 0.04383 | 0.36% | 0.0134 | 0.0991 |
| 100 | 0.05330 | 0.08125 | 0.03487 | 0.04386 | 0.94% | 0.0134 | 0.0991 |

- **對 beam 10 的逐使用者配對（`core.compare`，同一模型，只反映評估）：**beam 20 Recall@10 +0.0013（p 0.036，CI [+0.0001, +0.0025]）、NDCG@10 +0.0004（p 0.036）；beam 50 +0.0012（p 0.062）；beam 100 +0.0013（p 0.053，CI [−0.0000, +0.0025]）。
- **Observations:** 丟掉無效 beam 對 beam 10 完全沒有影響（無效 beam 都排在 10 名之外）。加寬只在 10 → 20 帶來約 0.0013，之後持平；增益全部來自 5+ 組，1–4 組不變。
- **對照 Expectation：**beam 10 不變（是）；beam 20 高 0.002–0.006（否，0.0013）；beam 100 高 0.004–0.012（否，0.0013）；差距縮小但不消失（是，幾乎沒縮小）；beam 100 顯著（邊緣，配對 p 0.053）。

#### Conclusion

Beam search 幾乎沒有漏掉 TIGER 自己排在前 10 的商品：從 10 加寬到 100 只多 0.0013 Recall@10，且在 20 之後就停了。TIGER 與 item-ID 模型約 0.022 的差距不是搜尋誤差，是模型本身的分數。對逐層溫度校準（TODO Ideas）的意義：它能救回的「被剪掉的正確前綴」很少，只能靠改變排序發揮作用。社群實作的 beam 100 也不是它們分數較高的主因。

## 2026-11-21

### 3 個 seed：`tiger-t5x-adafactor-eval2k-s43`／`-s44`（H8）

#### Motivation

TIGER 的 Beauty 結論（最佳約 0.080、20k 後過擬合、冷門組弱）都只有 seed 42。README 規定下結論要至少 3 個 seed；補齊後才和 SASRec CE、FMRec 做 seed 層級比較，再轉往 Sports。

#### Details

- **Variant:** `baseline`
- **Baseline:** `tiger-t5x-adafactor-eval2k-v1`（seed 42）。
- **Change:** 只改 seed（43、44）。
- **Data:** 2014 Beauty SID `tiger-paper-v1`；validation 22,363 筆。
- **Environment:** SoC jobs 1186394–95，程式 `8609ee1`。
- **Command:** `for s in 43 44; do SID_RECIPE=stable SID_VERSION=tiger-paper-v1 RUN_NAME=tiger-t5x-adafactor-eval2k-s$s SEED=$s TRAIN_ARGS="--eval-every 2000 --steps 40000" STAGE=train sbatch --export=ALL --job-name=kuriyo-tiger experiments/scripts/run.sbatch; done`
- **Artifacts:** `Recall/TIGER/baseline/runs/tiger-t5x-adafactor-eval2k-s{43,44}/`。

#### Settings

- 與 `tiger-t5x-adafactor-eval2k-v1` 相同（dropout 0.1、T5X 式 Adafactor、每 2k step 評估、40k step），**不同**：`run.seed`。SID 相同（SID 不隨 seed 重建）。

#### Expectation

run 前寫下（2026-11-21）：每個 seed 的最佳 step 在 14k–26k，之後 validation 下降；最佳 Recall@10 各在 0.077–0.083，3 個 seed 平均 0.078–0.081、sd ≤ 0.002。1–4 組 Recall@10 每個 seed 都低於 0.02。對 SASRec 只換 CE（`sasrec-paperce-beauty-{v1,s43,s44}`）與 FMRec（seed 42–44），Recall@10 與 NDCG@10 都是「顯著較差」。

#### Key Metrics

- 每 2k step 的 validation Recall@10／NDCG@10 與分組；最佳 step；3 個 seed 的平均 ± sd 與 95% CI；`python -m core.compare` 對 SASRec CE 與 FMRec（seed 42–44）。

#### Results

SoC jobs 1186394（s43）、1186395（s44），程式 `8609ee1`，各約 2.6 小時。

| seed | 最佳 step | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | 1–4 組 R@10 | 5+ 組 R@10 | 40k R@10 |
|---|---|---|---|---|---|---|---|---|
| 42（`eval2k-v1`） | 20k | 0.05290 | 0.08000 | 0.03467 | 0.04344 | 0.0134 | 0.0975 | 0.0713 |
| 43 | 22k | 0.05531 | 0.08125 | 0.03655 | 0.04493 | 0.0131 | 0.0992 | 0.0723 |
| 44 | 22k | 0.05357 | 0.08067 | 0.03535 | 0.04413 | 0.0116 | 0.0988 | 0.0711 |
| **平均 ± sd（95% CI）** | | | **0.08064 ± 0.00063（0.07908–0.08220）** | | **0.04416 ± 0.00075（0.04231–0.04602）** | | | |

`python -m core.compare`，seed 42–44，validation：

| 對 TIGER | 平均 | 差 | 配對 t p | Welch p | 判定 |
|---|---|---|---|---|---|
| SASRec 只換 CE（Recall@10） | 0.10237 ± 0.00061 | +0.0217 | 2e-48 | 2e-6 | 顯著較好 |
| FMRec（Recall@10） | 0.10391 ± 0.00105 | +0.0233 | 3e-56 | 3e-5 | 顯著較好 |
| SASRec 只換 CE（NDCG@10） | 0.05072 ± 0.00042 | +0.0066 | 1e-15 | 7e-4 | 顯著較好 |
| FMRec（NDCG@10） | 0.06097 ± 0.00064 | +0.0168 | 1e-69 | 1e-5 | 顯著較好 |

- **Observations:** 三個 seed 都在 20k–22k 最好、之後下降到 40k 的 0.071–0.072，與 seed 42 的形狀相同。seed 間差異很小（sd 0.0006）。
- **對照 Expectation：**最佳 step 14k–26k（是）；各 seed 0.077–0.083（是）；平均 0.078–0.081、sd ≤ 0.002（是）；1–4 組都低於 0.02（是）；對 SASRec CE 與 FMRec 都顯著較差（是）。

#### Conclusion

TIGER（論文設定、T5X 式 Adafactor）在 Kuriyo Beauty validation 的 Recall@10 是 0.0806 ± 0.0006、NDCG@10 0.0442 ± 0.0008（3 seeds），最佳點 20k–22k 之後過擬合。依 README 規則，SASRec 只換 CE 與 FMRec 兩個指標都顯著較好。H8 由單一 seed 變成 3 個 seed 支持。

### Sports_and_Outdoors：`tiger-t5x-adafactor-sports_and_outdoors-v1`

#### Motivation

只看 Beauty 的結論可能不穩。在 TIGER 論文的第二個分類上確認：TIGER 在 Kuriyo 協定下是否同樣落後 item-ID 模型、是否同樣早早過擬合。與 SASRec、FMRec 的 Sports run 一起提交（各自的 Experiment-log）。

#### Details

- **Variant:** `baseline`
- **Baseline:** Beauty 的 `tiger-t5x-adafactor-eval2k-v1`（設定相同，換資料）；跨家族對照 `sasrec-paper-sports_and_outdoors-v1`、`sasrec-paperce-sports_and_outdoors-v1`、`fmrec-sports_and_outdoors-v1`。
- **Change:** 分類 Beauty → Sports_and_Outdoors；步數 40k → 60k（train 樣本多 44%，最佳點預期較晚）。
- **Data:** 2014 Sports_and_Outdoors（job 1166748 準備）：18,357 件商品、189,543 train／35,598 validation；SID 由本 job 以 `stable` recipe 在 Sports 商品目錄上新建（版本名 `tiger-paper-v1`，依分類分開存放）。
- **Environment:** SoC job 1186528（60k step 跑完，`session_completed`，約 2.8 小時）。
- **Command:** `CATEGORY=Sports_and_Outdoors SID_RECIPE=stable SID_VERSION=tiger-paper-v1 RUN_NAME=tiger-t5x-adafactor-sports_and_outdoors-v1 TRAIN_ARGS="--eval-every 2000 --steps 60000" STAGE=all sbatch --export=ALL --job-name=kuriyo-tiger experiments/scripts/run.sbatch`（all = prepare 檢查 → sid → materialize → train）
- **Artifacts:** Sports SID 目錄；`Recall/TIGER/baseline/runs/tiger-t5x-adafactor-sports_and_outdoors-v1/`。

#### Settings

- 模型與訓練同 Beauty baseline（論文設定、dropout 0.1、T5X 式 Adafactor、batch 256、每 2k step 評估），**不同**：分類、`--steps 60000`、SID 在 Sports 上新建。seed 42，單一 seed。

#### Expectation

run 前寫下（2026-11-21）：SID 無塌縮（碰撞層的最大值在個位數，與 Beauty 相近）。最佳 step 在 20k–40k，之後下降。最佳 validation Recall@10 0.040–0.055（論文 Sports test 0.0400；Beauty 的 validation 比論文 test 高 23%）。排序與 Beauty 相同：FMRec ≈ SASRec CE > TIGER > SASRec 論文設定；TIGER 約是 SASRec CE 的 0.70–0.85 倍（Beauty 0.78）。1–4 組 Recall@10 低於 SASRec CE 的一半。

#### Key Metrics

- SID 碰撞統計；每 2k step 的 validation Recall@10／NDCG@10、分組；最佳 step；與三個 item-ID run 的配對比較（單一 seed）。

#### Results

Validation（35,598 examples，全商品排名，beam 10，seed 42，單一 seed）。每 4k step 的 Recall@10／NDCG@10：

| step | 4k | 8k | 12k | 16k | 20k | 24k | 28k | 32k | **34k** | 36k | 40k | 44k | 48k | 52k | 56k | 60k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Recall@10 | 0.0311 | 0.0333 | 0.0368 | 0.0383 | 0.0407 | 0.0418 | 0.0409 | 0.0408 | **0.0428** | 0.0417 | 0.0400 | 0.0412 | 0.0400 | 0.0378 | 0.0378 | 0.0378 |
| NDCG@10 | 0.0158 | 0.0173 | 0.0194 | 0.0203 | 0.0210 | 0.0217 | 0.0216 | 0.0218 | **0.0225** | 0.0220 | 0.0208 | 0.0218 | 0.0212 | 0.0200 | 0.0195 | 0.0197 |

- **最佳（34k）：**Recall@5 0.02632、Recall@10 0.04276、NDCG@5 0.01723、NDCG@10 0.02255；無效 beam 0.01%。22k–36k 是平台（0.041–0.043），之後下降，60k 為 0.0378（比最佳低 12%）。
- **分組 Recall@10（最佳點）：**0 組（188）0；1–4 組（7,080）0.0017；5+ 組（28,330）0.0533。SASRec CE 分別是 0.0071／0.0753，FMRec 0.0110／0.0688。TIGER 對 SASRec CE 的比例：1–4 組 0.24 倍、5+ 組 0.71 倍（Beauty 是 0.23–0.45 倍與 0.69–0.80 倍）。
- **與 item-ID 模型的配對比較（`core.compare`，單一 seed，不下結論）：**

  | 對 TIGER | Recall@10 差 | 配對 t p（Holm） | NDCG@10 差 | 配對 t p（Holm） |
  |---|---|---|---|---|
  | SASRec 只換 CE | +0.01857 | 5e-46 | +0.00714 | 2e-25 |
  | FMRec | +0.01416 | 6e-28 | +0.00927 | 3e-34 |
  | SASRec 論文設定 | −0.01090 | 2e-19 | −0.00869 | 1e-41 |

  Bootstrap 95% CI 都不含 0。TIGER 的 Recall@10 是 SASRec CE 的 0.70 倍（Beauty 0.78）。
- **SID：**Sports 的 `tiger-paper-v1` 碰撞統計只在 SoC 的 manifest，未取回。
- **對照 Expectation：**最佳 step 在 20k–40k（是，34k，之後下降）；validation Recall@10 0.040–0.055（是，下緣）；排序 FMRec ≈ SASRec CE > TIGER > SASRec 論文設定（是）；TIGER 是 SASRec CE 的 0.70–0.85 倍（差一點，0.697）；1–4 組低於 SASRec CE 的一半（是，0.24 倍）；SID 無塌縮（未核對）。

證據：`Recall/TIGER/baseline/runs/tiger-t5x-adafactor-sports_and_outdoors-v1/`（`events.log`、`validation/`）。

#### Conclusion

Sports 重複 Beauty 的模式（單一 seed）：TIGER 在中段（34k，約 46 個 epoch）達到最佳後過擬合，最佳 validation Recall@10 0.0428 高於論文 Sports test 的 0.0400，但低於兩個 item-ID 模型（SASRec CE 0.0613、FMRec 0.0569），差距主要在冷門目標（1–4 組只有 SASRec CE 的 0.24 倍）。相對差距比 Beauty 略大（0.70 對 0.78 倍）。要下結論需三個模型各補 seed 43、44。

### Dropout 0.2：`tiger-t5x-adafactor-dropout02-v1`（H8）

#### Motivation

2k 間隔曲線（下方條目）顯示 20k 之後對熱門商品過擬合：train loss 持續下降、5+ 組 Recall@10 從 0.0975 降到 0.0858，1–4 組仍上升。加強正則化看能否延後或壓低下降，並讓冷門組繼續進步（[INSIGHT](INSIGHT.md) H8、H7）。

#### Details

- **Variant:** `baseline`（`--dropout` 是 2026-11-20 加入的選擇性旗標，預設 0.1 不變）
- **Baseline:** `tiger-t5x-adafactor-eval2k-v1`（同 seed、同 SID、同評估間隔）。
- **Change:** T5 `dropout_rate` 0.1 → 0.2，其他不變。
- **Data:** 2014 Beauty SID `tiger-paper-v1`；validation 22,363 筆。
- **Environment:** SoC job 1175903，程式 `da61807`（`settings.json`）。
- **Command:** `SID_RECIPE=stable SID_VERSION=tiger-paper-v1 RUN_NAME=tiger-t5x-adafactor-dropout02-v1 TRAIN_ARGS="--dropout 0.2 --eval-every 2000 --steps 40000" STAGE=train sbatch --export=ALL --job-name=kuriyo-tiger experiments/scripts/run.sbatch`
- **Artifacts:** `Recall/TIGER/baseline/runs/tiger-t5x-adafactor-dropout02-v1/`。

#### Settings

- 與 baseline 相同，**不同**：`model.config.dropout_rate` 0.2。

#### Expectation

run 前寫下（2026-11-20）：同 step 的 train loss 高於 baseline；validation 最佳點晚於 20k（約 24k–34k），最佳 Recall@10 與 baseline 相當或略高（0.078–0.084），最佳點之後的下降小於 baseline（40k 高於 0.0713）；最佳點的 1–4 組 Recall@10 不低於 0.0134。若最佳值低於 0.076，代表 0.2 已經欠擬合。單一 seed，差距在 ±0.003 內不下結論。

#### Key Metrics

- 每 2k step 的 validation Recall@10／NDCG@10、無效 beam；1–4 組與 5+ 組 Recall@10；train loss；最佳 step。

#### Results

單一 seed（42）。Validation 每 2k step（Recall@10；分組為 1–4／5+ 組 Recall@10），與 baseline 並列：

| step | dropout 0.2 | 1–4 | 5+ | baseline 0.1 | 1–4 | 5+ |
|---|---|---|---|---|---|---|
| 10k | 0.0627 | 0.0004 | 0.0791 | 0.0739 | 0.0066 | 0.0916 |
| 20k | 0.0751 | 0.0077 | 0.0928 | **0.0800** | 0.0134 | 0.0975 |
| 26k | 0.0795 | 0.0079 | 0.0983 | 0.0771 | 0.0125 | 0.0941 |
| 30k | 0.0787 | 0.0074 | 0.0974 | 0.0759 | 0.0129 | 0.0924 |
| 34k | 0.0805 | 0.0088 | 0.0993 | 0.0729 | 0.0167 | 0.0878 |
| 38k | **0.0805** | 0.0077 | 0.0996 | 0.0702 | 0.0138 | 0.0851 |
| 40k | 0.0802 | 0.0085 | 0.0990 | 0.0713 | 0.0162 | 0.0858 |

- **最佳點：**38k，Recall@10 0.08049、NDCG@10 0.04420、Recall@5 0.05362，無效 beam 0.085%（`best.json`）。34k–40k 是平台（0.0802–0.0805），40k 時仍未下降。
- **學習較慢：**26k 之前每個 step 都低於 baseline（10k 低 0.011），約 26k 交叉；之後 baseline 下降，dropout 0.2 持平。
- **對 baseline 最佳點（20k）的逐使用者配對（`python -m core.compare`，22,363 位使用者）：**Recall@10 +0.0005（paired t p 0.76，bootstrap 95% CI [−0.0027, +0.0037]）；NDCG@10 +0.0008（p 0.42，CI [−0.0010, +0.0026]）。單一 seed，不做 seed 層級檢定。
- **分組：**最佳點的 1–4 組 Recall@10 0.0077（4,564 筆中 35 筆命中），baseline 20k 0.0134（61 筆）；1–4 組在每個 step 都低於 baseline，最高 0.0092（36k）。5+ 組 0.0996，baseline 20k 0.0975。0 組仍為 0。
- **Train loss**（每點為結束於該 step 的 1,000 步平均，取自 SoC 上兩個 run 的 `train/train.jsonl`，使用者 2026-11-21 回報）：dropout 0.2 為 10k 1.845、20k 1.687、30k 1.608、40k 1.549；baseline 為 1.631、1.442、1.290、1.158。dropout 0.2 在每個 step 都較高，40k 仍在下降，約等於 baseline 15k 的水準。訓練時的 loss 含 dropout 雜訊，兩者不完全可比。
- **對照 Expectation：**最佳點晚於 20k（是，38k，晚於預期的 24k–34k）；最佳 Recall@10 在 0.078–0.084（是）；40k 高於 0.0713（是，0.0802）；1–4 組不低於 0.0134（否，0.0077）；沒有欠擬合（最佳值高於 0.076）；同 step 的 train loss 較高（是）。

#### Conclusion

Dropout 0.2 把 20k 之後的下降推遲到至少 40k，但沒有提高最佳值：差距 +0.0005 在事先定的 ±0.003 內，配對檢定也不顯著（單一 seed）。最佳值的提升與損失都來自熱門組；冷門（1–4）組反而更差，推測 0.1 dropout 下冷門組在 20k 後的上升是靠記憶，加強正則化會抑制它。過擬合決定的是最佳點出現在哪一步，不是 TIGER 約 0.080 的上限，所以更強的 dropout 或 weight decay 不太可能補上與 SASRec／FMRec（約 0.10）的差距；下一步改查容量與資料（H4）。0.1 dropout 的 20k 仍是較省的設定（一半的 step、相同的最佳值）。

## 2026-11-20

### 分組重新評估與逐使用者排名：`tiger-t5x-adafactor-v1`（H7）

#### Motivation

檢驗 [INSIGHT](INSIGHT.md) H7（SID 讓 TIGER 在冷門商品上占優），並找出 TIGER validation → test 下降 31%（多於 item-ID 模型）的來源。

#### Details

- **Variant:** `baseline`
- **Baseline:** `tiger-t5x-adafactor-v1` 的原紀錄；跨模型比較對 SASRec CE（`sasrec-beauty-v1`）與 FMRec（`fmrec-beauty-v1`）。
- **Change:** 無；只對 20k 的 `best.pt` 重新評估。
- **Data:** 2014 Beauty SID `tiger-paper-v1`；validation／test 各 22,363 筆。
- **Environment:** SoC job 1168949，程式 `7209f60`。`tiger-t5x-adafactor-eval2k-v1` 的分組 job 尚未執行（訓練時的每個 validation 已帶分組）。
- **Command:** `SID_RECIPE=stable SID_VERSION=tiger-paper-v1 RUN_NAME=tiger-t5x-adafactor-v1 STAGE=groups sbatch --export=ALL --job-name=kuriyo-tiger experiments/scripts/run.sbatch`
- **Artifacts:** `Recall/TIGER/baseline/runs/tiger-t5x-adafactor-v1/` 的 `validation/amazon2014-beauty/best-groups.json`、`best-ranks.json`、`test/amazon2014-beauty/groups.json`、`ranks.json`。

#### Settings

- 不訓練；以各 run 的 `checkpoints/best.pt` 重新評估，評估設定與原 run 相同（`settings.json`），只多分組與逐使用者排名。分組依該 run 實際訓練的 train。
- beam 10、unconstrained，無效 SID 算未命中（同原 run）。

#### Expectation

在 `Recall/INSIGHT.md` H2 與 TIGER H7 中事先寫下：若內容 ID 有冷門優勢，TIGER 與 item-ID 模型的差距會在 1–4 組與 0 組縮小或反轉。

#### Key Metrics

- 各熱門度組（目標在 train 當目標 0、1–4、5 次以上）的 Recall@10／NDCG@10；整體數字與原紀錄的差（`max_abs_difference`）；逐使用者配對檢定。

#### Results

| split | 1–4 R@10 | 1–4 N@10 | 5+ R@10 | 5+ N@10 | 1–4 相對 SASRec／FMRec | 5+ 相對 SASRec／FMRec |
| --- | --- | --- | --- | --- | --- | --- |
| validation | 0.0134 | 0.0060 | 0.0975 | 0.0533 | 0.44／0.39 | 0.80／0.80 |
| test | 0.0067 | 0.0024 | 0.0723 | 0.0386 | 0.23／0.24 | 0.69／0.73 |

- **Observations:** `max_abs_difference` 為 0；0 組（validation 81、test 196）全為 0，item-ID 模型也是 0。以 validation 的分組 Recall@10 套用 test 的組成得 0.0760，只解釋 0.0800 → 0.0556 下降的 16%；其餘是組內下降：1–4 組 −50%、5+ 組 −26%（SASRec −2%／−14%，FMRec −18%／−19%）。逐使用者配對對 SASRec CE：Recall@10 validation −0.022、test −0.029，NDCG@10 −0.007／−0.012（皆 p < 1e-12，單一 seed）。
- **Hypotheses:** 目前的 TIGER 偏向熱門商品：beam search 從熱門前綴展開，冷門商品的 SID 很少進入前 10。test 的組內下降可能與 20k 已開始對熱門商品過擬合（H8）有關；2k 曲線中 1–4 組在 20k 後仍上升。

#### Conclusion

H7 不支持：TIGER 在冷門組的差距最大，不是最小；test 的額外下降主要是組內，尤其冷門組減半。下一步的正則化實驗（H8，TODO）同時看 1–4 組；之後可試 constrained decoding 或調整 beam，看冷門 SID 是否被 beam 剪掉（新變體）。

### 2k 間隔的細曲線：`tiger-t5x-adafactor-eval2k-v1`（H8）

#### Motivation

job 1165519 每 20k 才評估一次，只知道 20k（0.0800）比 40k（0.0713）好。用 2k 間隔找出最佳 step，並確認 20k 後的下降是過擬合（[INSIGHT](INSIGHT.md) H8）。

#### Details

- **Variant:** `baseline`
- **Baseline:** `tiger-t5x-adafactor-v1`（job 1165519，同 seed、同 SID，每 20k 評估）。
- **Change:** 只改評估間隔與總步數（`--eval-every 2000 --steps 40000`）；模型、optimizer、學習率排程不變。
- **Data:** 2014 Beauty SID `tiger-paper-v1`；validation 22,363 筆。
- **Environment:** SoC job 1167955，程式 `2b19879`（記在 `settings.json` 與 `events.log`）；第一次提交 job 1167529 因 Slurm controller 連線失敗沒有訓練。
- **Command:** `SID_RECIPE=stable SID_VERSION=tiger-paper-v1 RUN_NAME=tiger-t5x-adafactor-eval2k-v1 TRAIN_ARGS="--eval-every 2000 --steps 40000" STAGE=train sbatch --export=ALL experiments/scripts/run.sbatch`
- **Artifacts:** `Recall/TIGER/baseline/runs/tiger-t5x-adafactor-eval2k-v1/`（`validation/amazon2014-beauty/step-*.json` 含分組指標）；train loss 取自 Slurm log，`git show 9eca60c:slurm-kuriyo-tiger-1167955.out`。

#### Settings

- 與 `tiger-t5x-adafactor-v1` 相同（T5X 式 Adafactor、lr 0.01 前 10k 固定後 inverse sqrt、batch 256、seed 42），**不同**：`evaluation.every_steps` 2,000、`training.steps` 40,000。學習率排程與總步數無關，所以前 40k 的訓練與 baseline 相同。

#### Expectation

事後記錄：TODO 寫的是「找出最佳 step」，沒有寫數值預期；run 進行到 16k 時在對話中估計最佳點在 14k–22k 之間。

#### Key Metrics

- 各 step 的 validation Recall@10／NDCG@10、無效 beam 比例；train loss；目標熱門度分組（train 當目標 1–4 次、5 次以上）的 Recall@10。

#### Results

| step | Recall@10 | NDCG@10 | 無效 beam | 1–4 組 R@10 | 5+ 組 R@10 | train loss |
| --- | --- | --- | --- | --- | --- | --- |
| 4k | 0.06028 | 0.02983 | 0.00% | 0.0011 | 0.0758 | 1.82 |
| 8k | 0.07190 | 0.03659 | 0.02% | 0.0053 | 0.0894 | 1.70 |
| 12k | 0.07401 | 0.03915 | 0.03% | 0.0083 | 0.0913 | 1.61 |
| 16k | 0.07749 | 0.04131 | 0.04% | 0.0092 | 0.0954 | 1.50 |
| **20k（best）** | **0.08000** | **0.04344** | 0.06% | 0.0134 | 0.0975 | 1.42 |
| 24k | 0.07562 | 0.04194 | 0.05% | 0.0123 | 0.0923 | 1.42 |
| 28k | 0.07647 | 0.04167 | 0.11% | 0.0131 | 0.0931 | 1.37 |
| 32k | 0.07307 | 0.03985 | 0.15% | 0.0149 | 0.0884 | 1.29 |
| 36k | 0.07021 | 0.03834 | 0.21% | 0.0123 | 0.0854 | 1.21 |
| 40k | 0.07132 | 0.03910 | 0.22% | 0.0162 | 0.0858 | 1.16 |

train loss 是 Slurm log 該 step 的單一 batch 值。從未當過 train 目標的 81 筆在每個 step 都是 0。

- **Observations:** 最佳 step 是 20k，Recall@10 0.08000、NDCG@10 0.04344，與 job 1165519 的 20k 逐位相同（同 seed 可重現）；40k 為 0.07132，也與 job 1165519 的 40k（0.0713）一致。14k–22k 是平台（0.0775–0.0800），之後下降，train loss 從 1.42 持續降到 1.16，無效 beam 從 0.06% 升到 0.22%。分組走向不同：5+ 組在 20k 最高後下降（0.0975 → 0.0858），1–4 組大致持續上升（0.0134 → 0.0162，34k 為 0.0167）。
- **Hypotheses:** 20k 之後 5+ 組下降、train loss 下降，是對熱門商品的過擬合；1–4 組仍在學，代表冷門商品需要更多步數，過擬合不是全面的。單一 seed，1–4 組 4,564 筆，相鄰 step 的差距（約 0.002）在雜訊內。

#### Conclusion

H8 的最佳 step 確定在 20k（平台 14k–22k），20k 後是過擬合。以 NDCG@10 選擇時，`tiger-t5x-adafactor-v1` 的 20k 就是最佳點，不必重跑 test。下一步的單一因素是正則化（dropout 0.1 → 0.2，或 weight decay），看能否同時保住 5+ 組並讓 1–4 組繼續上升；改設定用新 RUN_NAME。

## 2026-11-19

### Held-out test：`tiger-t5x-adafactor-v1`（20k，seed 42）

#### Motivation

確認 TIGER 與論文 test 的實際差距。job 1165519 已結束，`best.pt`（20k）不會再變，測試它不影響之後的選擇。

#### Details

- **Variant:** `baseline`
- **Baseline:** 同一 run 的 validation（下方 T5X 式 Adafactor 條目）。
- **Change:** 無；只對 20k 的 `best.pt` 評估 test 一次。
- **Data:** 2014 Beauty SID `tiger-paper-v1` 的 test 切分（22,363 筆）。
- **Environment:** SoC job 1167548（記在 `metrics.json`）。舊平版面在這次 test 時搬進新版面。
- **Command:** `SID_RECIPE=stable SID_VERSION=tiger-paper-v1 RUN_NAME=tiger-t5x-adafactor-v1 STAGE=test sbatch --export=ALL --exclude='xgpe[0-4,6]' experiments/scripts/run.sbatch`
- **Artifacts:** `Recall/TIGER/baseline/runs/tiger-t5x-adafactor-v1/test/amazon2014-beauty/metrics.json`。

#### Settings

- 與下方 T5X 式 Adafactor 條目相同（`settings.json`）。

#### Expectation

在結果出來前於對話中估計、事後記錄：依 SASRec／FMRec 的 test／validation 比例（−17%／−22%），test Recall@10 約 0.062–0.066、NDCG@10 約 0.034–0.036，與論文（0.0648／0.0384）相當。

#### Key Metrics

- test Recall@5/10、NDCG@5/10；test 相對 validation 的下降幅度，與 SASRec、FMRec 比。

#### Results

| | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |
| --- | --- | --- | --- | --- |
| validation（20k） | 0.05290 | 0.08000 | 0.03467 | 0.04344 |
| **test** | **0.03564** | **0.05558** | **0.02298** | **0.02942** |
| TIGER 論文（test） | 0.0454 | 0.0648 | 0.0321 | 0.0384 |

- **Observations:** test Recall@10 比 validation 低 30.5%，NDCG@10 低 32.3%，明顯多於 SASRec CE（−17%）與 FMRec（−22%）；比論文低 0.0092 Recall@10（約 −14%）、0.0094 NDCG@10。invalid_beam_fraction 0.0003，不是無效 SID 造成。Expectation 不成立。
- **Hypotheses:** test 目標的長尾比例較高（train 出現少於 5 次：test 25.4%、validation 20.8%）；若 TIGER 在冷門目標上比 item-ID 模型差，就會掉得更多，這與 [INSIGHT](INSIGHT.md) H7 的預期相反。20k 是過擬合曲線上的點（H8），細曲線找到的較早 step 可能泛化較好。單一 seed。

#### Conclusion

TIGER 在 test 上仍低於論文約 14%，不是先前以為的「已達論文水準」。下一步：依目標熱門度分組評估（TODO），看 TIGER 掉在哪一組；以及 2k 間隔的細曲線（H8）。

### T5X 式 Adafactor 步長（H5）

#### Motivation

同切分的 SASRec validation Recall@10 0.0938，TIGER 不論新舊 SID 都只有 0.034–0.037。程式碼檢查發現 Adafactor 以 `scale_parameter=False` 把 lr 0.01 當成絕對步長，與論文框架 T5X 不同。檢驗 [TIGER INSIGHT](INSIGHT.md) H5。

#### Details

- **Variant:** `baseline`
- **Baseline:** `tiger-paper-v1`（SoC job 1163052，程式 `ea3fb5f`），見下方 2026-11-18 條目。
- **Change:** 只改 `ADAFACTOR_SCALE_PARAMETER=1`（`--adafactor-scale-parameter`，lr 乘上參數 RMS）；SID、模型、資料、seed 都相同。
- **Data:** 2014 Beauty，SID `tiger-paper-v1`（`stable` 配方，256/256/256）。
- **Environment:** SoC job 1165519，節點 xgpf11，程式 `bb1088c`，seed 42，T5 4,815,488 參數。第一次提交的 job 1165195 落在 xgpe2，CUDA 初始化失敗，沒有訓練。
- **Command:** `SID_RECIPE=stable SID_VERSION=tiger-paper-v1 RUN_NAME=tiger-t5x-adafactor-v1 ADAFACTOR_SCALE_PARAMETER=1 STAGE=train sbatch --export=ALL --job-name=kuriyo-tiger experiments/scripts/run.sbatch`
- **Artifacts:** SoC 的 `Recall/TIGER/baseline/runs/tiger-t5x-adafactor-v1/`；log `slurm-kuriyo-tiger-1165519.out`（repo 根目錄）。

#### Settings

- **資料／前處理：**Amazon Reviews 2014 Beauty 5-core（22,363 users、12,101 items）；每位使用者依 `unixReviewTime` 排序、同時間保留原始列序，最後一筆是 test、倒數第二筆是 validation，其餘每個前綴一筆 train 樣本（131,413 筆）；歷史截到最近 20 件，重複互動保留（`scripts.prepare_amazon_reviews_2014`）。樣本轉成 SID `tiger-paper-v1`（`stable` 配方，三層各用 256 碼；SID 由商品文字的 Sentence-T5 向量產生）。
- **模型：**HF T5，encoder／decoder 各 4 層，d_model 128、d_kv 64、d_ff 1024、6 heads、dropout 0.1、ReLU；詞表為 SID token 加 2,000 個 hashed user token。
- **訓練：**Adafactor，lr 0.01 到 10k steps，之後 0.01·√(10000/step)；batch 256，200,000 steps，歷史上限 20，seed 42。
- **評估：**每 20k steps 在 validation 做 unconstrained beam search（beam 10，eval batch 16），以 NDCG@10 選最佳。
- **Adafactor `scale_parameter`：**True（**與 baseline 唯一的差異**）。
- **參數量：**4,815,488（SID `tiger-paper-v1` 的詞表）。

#### Expectation

若步長是主因，20k、40k 的 validation Recall@10 會明顯高於 baseline 的 0.0132、0.0174，而且收斂所需的 steps 明顯變少。

#### Key Metrics

- validation Recall@10、NDCG@10，step 20k 與 40k。
- 明顯高於 baseline 即支持 H5，接著跑滿 200k；與 baseline 相近則不支持，改查訓練樣本、token 排列與解碼。

#### Results

| Run（step 20k） | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | Notes |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0.00939 | 0.01319 | 0.00593 | 0.00718 | `tiger-paper-v1`，job 1163052 |
| T5X Adafactor | 0.05290 | 0.07999 | 0.03467 | 0.04344 | `tiger-t5x-adafactor-v1`，job 1165519 |
| 參考：baseline 跑滿 200k | 0.02182 | 0.03680 | 0.01349 | 0.01835 | 同上 job 1163052 |

| Run | train loss @1k | train loss @1.5k | step 40k Recall@10 |
| --- | --- | --- | --- |
| Baseline | 3.362 | 3.127 | 0.0174 |
| T5X Adafactor | 2.36 | 2.144 | 待定（log 截至 step 30,500） |

**20k 之後（2026-11-19 補記，來自使用者推上的 `events.log`，job 1165519 仍在跑）：**

| step | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | invalid beam |
| --- | --- | --- | --- | --- | --- |
| **20k（best）** | **0.05290** | **0.08000** | **0.03467** | **0.04344** | 0.0006 |
| 40k | 0.04812 | 0.07132 | 0.03163 | 0.03910 | 0.0022 |
| 60k | 0.04114 | 0.06104 | 0.02706 | 0.03349 | 0.0066 |
| 80k | 0.03864 | 0.05710 | 0.02534 | 0.03125 | 0.0125 |
| 100k | 0.03680 | 0.05464 | 0.02433 | 0.03006 | 0.0179 |

- **Observations:** 只改 Adafactor 的縮放，20k 的 validation Recall@10 從 0.0132 變成 0.0800（約 6 倍），NDCG@10 約 6 倍；已是 baseline 跑滿 200k（0.0368）的 2.2 倍，接近同切分 SASRec（0.1023）與 FMRec（0.1031）。**20k 之後每次 validation 都下降**，到 100k 剩 0.0546（−32%）；無效 SID 的 beam 比例從 0.06% 升到 1.8%，下降的速度在 60k 後變慢。`best.pt` 仍是 20k。train loss 在 Git 外（`train.jsonl` 不追蹤，Slurm log 未推），還不知道它是否繼續下降。
- **Hypotheses:** 剩下與 item-ID 模型的差距（約 0.02）可能隨訓練縮小，或來自容量（H4）；未驗證。20k 之後的下降可能是過擬合（train loss 繼續降、validation 降），或 T5X 式步長在 lr 0.01 下仍太大、模型在變差（train loss 也停滯或上升）；最佳點可能在 20k 之前。見 [INSIGHT](INSIGHT.md) H8。

#### Conclusion

強烈支持 H5：Adafactor 步長就是 TIGER 落後的主因。讓 job 繼續跑滿 200k，記錄 40k 之後的曲線與最佳 step；之後的 TIGER 實驗以 `ADAFACTOR_SCALE_PARAMETER=1` 為新 baseline。

**補記（100k）：**20k 之後持續下降，「跑滿 200k」不再必要。下一步是 20k 前後的細曲線（H8），而不是更多 steps。

**補記（train loss，Slurm log `git show 5963e3f:slurm-kuriyo-tiger-1165519.out`，只到 step 30,500）：**step 1 loss 8.898、10,000 1.599、20,000 1.416、30,000 1.297。使用者另外取樣：step 4,900 loss 1.803（lr 0.01）、9,900 1.625、14,900 1.473（lr 0.0082）、19,900 1.495、24,900 1.388、29,900 1.286（lr 0.0058）。validation 在 20k 之後下降時 train loss 仍在降，支持過擬合（H8）。每 epoch 約 513 steps（131,413 樣本／batch 256），20k 約 39 epochs、200k 約 390 epochs。使用者在 100k 之後手動結束 job 1165519；`best.pt` 是 20k。

## 2026-11-18

### 新 SID `tiger-paper-v1` 跑滿 200k（H3）

#### Motivation

舊 SID 在第一個 epoch 發散，三層只用到 6/26/25 個碼。檢驗 [TIGER INSIGHT](INSIGHT.md) H3：SID 品質是與論文差距的主因。

#### Details

- **Variant:** `baseline`
- **Baseline:** `tiger-paper-20261117-005232`（job 1153307，舊 SID），見 2026-11-17 條目。
- **Change:** 改用 `stable` 配方的新 SID `tiger-paper-v1`（[SID Experiment-log](../../Representations/SID/Experiment-log.md) 2026-11-18，job 1162430）；T5 設定不變。新 SID 的碰撞 token 較少，詞表較小，T5 參數由 5,587,968 變成 4,815,488。
- **Data:** 2014 Beauty，SID `tiger-paper-v1`。
- **Environment:** SoC job 1163050（`STAGE=materialize`）與 job 1163052（`STAGE=train`），程式 `ea3fb5f`，seed 42。
- **Command:** `SID_RECIPE=stable SID_VERSION=tiger-paper-v1 RUN_NAME=tiger-paper-v1 STAGE=train sbatch --export=ALL experiments/scripts/run.sbatch`
- **Artifacts:** SoC 的 `Recall/TIGER/baseline/runs/tiger-paper-v1/`；log 已從工作目錄移除，用 `git show b7a4078:slurm-kuriyo-tiger-1163052.out` 取回。

#### Settings

- **資料／前處理：**Amazon Reviews 2014 Beauty 5-core（22,363 users、12,101 items）；每位使用者依 `unixReviewTime` 排序、同時間保留原始列序，最後一筆是 test、倒數第二筆是 validation，其餘每個前綴一筆 train 樣本（131,413 筆）；歷史截到最近 20 件，重複互動保留（`scripts.prepare_amazon_reviews_2014`）。樣本轉成 SID `tiger-paper-v1`（`stable` 配方，三層各用 256 碼；SID 由商品文字的 Sentence-T5 向量產生）。
- **模型：**HF T5，encoder／decoder 各 4 層，d_model 128、d_kv 64、d_ff 1024、6 heads、dropout 0.1、ReLU；詞表為 SID token 加 2,000 個 hashed user token。
- **訓練：**Adafactor，lr 0.01 到 10k steps，之後 0.01·√(10000/step)；batch 256，200,000 steps，歷史上限 20，seed 42。
- **評估：**每 20k steps 在 validation 做 unconstrained beam search（beam 10，eval batch 16），以 NDCG@10 選最佳。
- **Adafactor `scale_parameter`：**False。
- **參數量：**4,815,488（新 SID 詞表較小）。

#### Expectation

換成全碼本使用的 SID 後，validation Recall@10 會明顯高於舊 SID 的 0.0342。

#### Key Metrics

- validation Recall@10、NDCG@10，先比 20k／60k，再看 200k。
- 明顯高於 0.0342（超出標準誤約 0.0013 數倍）才算支持 H3。

#### Results

| step | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |
| --- | --- | --- | --- | --- |
| 20k | 0.00939 | 0.01319 | 0.00593 | 0.00718 |
| 40k | 0.01105 | 0.01744 | 0.00696 | 0.00901 |
| 60k | 0.01391 | 0.02307 | 0.00872 | 0.01176 |
| 80k | 0.01614 | 0.02714 | 0.00979 | 0.01336 |
| 100k | 0.01596 | 0.02848 | 0.01005 | 0.01414 |
| 120k | 0.01672 | 0.03099 | 0.01058 | 0.01527 |
| 140k | 0.01851 | 0.03036 | 0.01134 | 0.01522 |
| 160k | 0.01887 | 0.03242 | 0.01179 | 0.01622 |
| 180k | 0.02066 | 0.03613 | 0.01266 | 0.01766 |
| **200k** | **0.021822** | **0.036801** | **0.013492** | **0.018354** |
| 舊 SID 200k | 0.020570 | 0.034208 | 0.012409 | 0.016788 |

- **Observations:** 200k 只比舊 SID 高 0.0026 Recall@10；曲線到 200k 仍在上升。invalid_beam_fraction 每次都是 0，最終 train loss 1.694。新 SID 第一層碼分布較平均，每個 token 不確定性較高，兩個 run 的 loss 不能直接比。
- **Hypotheses:** 差距較可能在序列模型的訓練（後來寫成 H5）、訓練樣本或解碼。

#### Conclusion

不支持 H3。保留 `tiger-paper-v1` 作為之後 TIGER 實驗的 baseline；下一步是 SASRec 同切分檢查與 H5。沒有跑 test。

## 2026-11-17

### 首次完整 paper-configured run（job 1153307）

#### Motivation

在完整 Beauty 上跑出第一個依論文公開設定的 TIGER，作為之後所有比較的起點。

#### Details

- **Variant:** `baseline`
- **Baseline:** 無（首次完整 run）；比較目標是 TIGER 論文的 Beauty test 數字（Recall@10 0.0648）。
- **Change:** —
- **Data:** 2014 Beauty，SID 與 RUN_NAME 都是 `tiger-paper-20261117-005232`（`paper-pytorch` 行為，舊 SID）。
- **Environment:** SoC job 1153307，程式 `5f99955`，seed 42，T5 5,587,968 參數。
- **Command:** `SID_VERSION=tiger-paper-20261117-005232 RUN_NAME=tiger-paper-20261117-005232 STAGE=all sbatch --export=ALL experiments/scripts/run.sbatch`（依 log 記錄的設定重建；SID 20,000 epochs → materialize → TIGER 200,000 steps）
- **Artifacts:** SoC 舊路徑 `Recall/TIGER/runs/tiger-paper-20261117-005232/`（續訓或 test 前需搬到 `baseline/runs/`）；log 用 `git show 2ad21c7^:slurm-kuriyo-tiger-1153307.out` 取回；本機匯入紀錄在 `runs/tiger-paper-20261117-005232/imports/slurm-1153307/`（重建指令見 [HANDOFF](../../../HANDOFF.md)）。

#### Settings

- **資料／前處理：**Amazon Reviews 2014 Beauty 5-core（22,363 users、12,101 items）；每位使用者依 `unixReviewTime` 排序、同時間保留原始列序，最後一筆是 test、倒數第二筆是 validation，其餘每個前綴一筆 train 樣本（131,413 筆）；歷史截到最近 20 件，重複互動保留（`scripts.prepare_amazon_reviews_2014`）。樣本轉成 job 1153307 的舊 SID（論文設定的 PyTorch 實作，三層只用 6/26/25 碼）。
- **模型：**HF T5，encoder／decoder 各 4 層，d_model 128、d_kv 64、d_ff 1024、6 heads、dropout 0.1、ReLU；詞表為 SID token 加 2,000 個 hashed user token。
- **訓練：**Adafactor，lr 0.01 到 10k steps，之後 0.01·√(10000/step)；batch 256，200,000 steps，歷史上限 20，seed 42。
- **評估：**每 20k steps 在 validation 做 unconstrained beam search（beam 10，eval batch 16），以 NDCG@10 選最佳。
- **Adafactor `scale_parameter`：**False（當時入口 `Recall/TIGER/scripts/train_paper_baseline.py`，設定與現行 `train.py` 相同）。
- **參數量：**5,587,968。

#### Expectation

依論文公開設定實作，validation Recall@10 應與論文 Beauty 的 0.0648 同一量級（validation 與 test 同協定、只差最後一筆），至少明顯高於熱門商品基線。若遠低於論文，代表實作或設定和論文有落差，需要逐項排查。

#### Key Metrics

- validation Recall@5/10、NDCG@5/10，每 20k steps 一次，以 NDCG@10 選最佳。

#### Results

| Run | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | Notes |
| --- | --- | --- | --- | --- | --- |
| step 200k（最佳） | 0.020570 | 0.034208 | 0.012409 | 0.016788 | `tiger-paper-20261117-005232` |
| 論文（test） | 0.0454 | 0.0648 | 0.0321 | 0.0384 | 不同 split，僅作參考 |

- **Observations:** 十次 validation 中最佳 NDCG@10 在最後一次（200k），曲線不是嚴格單調；invalid_beam_fraction 都是 0。log 最後印出 Saved；沒有 sacct 成功狀態或 checkpoint 校驗。SID 三層只用 6/26/25 碼（見 SID Experiment-log）。
- **Hypotheses:** SID 塌縮可能是差距主因（後來寫成 H3）；模型容量只有論文約 1,300 萬的一半以下（H4）。

#### Conclusion

取得第一個可比較的 baseline，validation Recall@10 0.0342，約為熱門商品基線（0.0170）的 2 倍，遠低於論文。下一步先查 SID。沒有跑 test。
