# Docs

本頁依用途整理 Kuriyo 的 `docs/`，並把每類任務導到該先讀的文件。資料夾職責與各根文件的分工在根目錄 [README.md](../README.md)（Layout、文件分工）；本頁不做逐檔索引。

Kuriyo 是推薦模型研究 repo（Recall、Ranking、SID 表示與端到端流程）。docs 只記錄根文件與各元件 README 沒寫到的契約、結構說明與踩過的坑，隨工作逐步擴充。

## Related

- [../README.md](../README.md)：專案總覽、實驗設計與統計檢定、Layout 與文件分工。
- [../AGENTS.md](../AGENTS.md)：agent 指令、邊界與 repo-wide 不可退化契約。
- [../skills/](../skills/README.md)：可攜任務流程（目前有 `nus-soc-slurm`）。

## 依任務查找

- 修改文件前：讀 [rules/documentation-rules.md](rules/documentation-rules.md) 與受影響文件的上下文。
- 變更影響行為、介面、資料、實驗設定、工作流或文件後：依 [workflows/documentation-sync-workflow.md](workflows/documentation-sync-workflow.md) 同步。
- 規劃、比較 run 或下結論前：讀根目錄 `README.md` 的「實驗設計與統計檢定」與 [rules/experiment-and-variant-rules.md](rules/experiment-and-variant-rules.md)。
- 改資料準備、SID 產生、`run.sbatch` 階段或操作 NUS SoC 前：讀 [rules/data-and-pipeline-rules.md](rules/data-and-pipeline-rules.md)；提交或排查 Slurm 工作時依 [skills/nus-soc-slurm](../skills/nus-soc-slurm/SKILL.md)。
- 改共用 `experiments/core/`、`experiments/Recall/core/`、`experiments/utils/` 或任何模型變體前：讀 [rules/experiment-and-variant-rules.md](rules/experiment-and-variant-rules.md)、[specs/model-family-layout-spec.md](specs/model-family-layout-spec.md)、[specs/run-directory-spec.md](specs/run-directory-spec.md)，再讀下方對應模型家族的頁面。
- 接手工作時：讀 [HANDOFF.md](../HANDOFF.md)；待辦在 [TODO.md](../TODO.md)，待審在 [REVIEW.md](../REVIEW.md)。

## 功能導覽

改到左欄的程式時，先讀並同步更新右欄頁面。

| 範圍 | 主要位置 | 先讀 |
| --- | --- | --- |
| 資料與 pipeline：Amazon 2014 切分、SID 產生、`run.sbatch` 階段、SoC Slurm | `experiments/scripts/`、`experiments/data/`、`experiments/utils/` | [rules/data-and-pipeline-rules.md](rules/data-and-pipeline-rules.md)、[skills/nus-soc-slurm](../skills/nus-soc-slurm/SKILL.md) |
| 實驗紀錄與變體：`Experiment-log.md`、`INSIGHT.md`、統計規則、凍結變體 | 各模型家族 | [rules/experiment-and-variant-rules.md](rules/experiment-and-variant-rules.md) |
| 模型家族或變體目錄、runs 位置、`experiments/scripts/run.sbatch` 的 run 路徑 | `experiments/Recall/<family>/<variant>/` | [specs/model-family-layout-spec.md](specs/model-family-layout-spec.md) |
| run 目錄版面、共用訓練零件（`experiments/core/runs.py`、`experiments/Recall/core/`）與舊 run 搬移 | `experiments/core/`、`experiments/Recall/core/` | [specs/run-directory-spec.md](specs/run-directory-spec.md) |
| 完整鏈路與應用端：`node.py`、`pipeline.json`、`python -m Pipeline.run` | `experiments/Pipeline/`、`app/` | [experiments/Pipeline/README.md](../experiments/Pipeline/README.md)、[app/README.md](../app/README.md) |
| SID：RQ-VAE、optimizer、碼本初始化或診斷工具 | `experiments/Representations/SID/` | [tech/sid-rqvae-training.md](tech/sid-rqvae-training.md) |
| FMRec：模型、訓練、評估或預設值 | `experiments/Recall/FMRec/` | [tech/fmrec.md](tech/fmrec.md) |
| SASRec：模型、訓練資料、評估或預設值 | `experiments/Recall/SASRec/` | [tech/sasrec.md](tech/sasrec.md) |
| TIGER：T5 設定、optimizer 或學習率 | `experiments/Recall/TIGER/baseline/` | [tech/tiger-training.md](tech/tiger-training.md)、[TIGER baseline 使用指南](../experiments/Recall/TIGER/baseline/README.md) |

## 分類與放置規則

`docs/` 依文件回答的問題與是否必須遵守來分類。只建立有內容的資料夾；需要時依下表新增。

| 資料夾 | 回答 | 約束 | 例 |
| --- | --- | --- | --- |
| `specs/` | 系統確切怎麼運作：結構、資料流、介面 | 描述性；權威 | [model-family-layout-spec.md](specs/model-family-layout-spec.md) |
| `rules/` | 什麼不能退化；交付前要檢查什麼 | 必須遵守 | [data-and-pipeline-rules.md](rules/data-and-pipeline-rules.md) |
| `workflows/` | 一件 repo 任務從頭到尾怎麼做 | 逐步照做 | [documentation-sync-workflow.md](workflows/documentation-sync-workflow.md) |
| `guide/` | 判斷：原則、影響、排查 | 依判斷運用 | （尚無） |
| `templates/` | 本 repo 使用的填寫範本 | 選用 | （尚無） |
| `design/` | 為什麼這樣設計：理由與取捨 | 說明性 | （尚無） |
| `tech/` | 目前用什麼技術、怎麼實作，以及已知的坑 | 描述現況 | [tiger-training.md](tech/tiger-training.md) |
| `agents/` | 可攜的 agent 守則、評估、流程與來源 | 依檔案 | （尚無） |
| `miscellaneous/` | 暫時放不進其他類的參考資料與歷史紀錄 | 不約束 | [docs-work-log.md](miscellaneous/docs-work-log.md)、[raw/](miscellaneous/raw/README.md) |
| `local/` | 只留在這台電腦的私人筆記與草稿 | 不約束；不進 Git，正式文件不連到這裡 | — |

放置：

- **流程 vs 知識 vs 條件**：固定步驟 → `workflows/`；判斷與原則 → `guide/`；結果必須滿足的條件 → `specs/` 或 `rules/`。
- **模型家族的實作與陷阱**放 `tech/`；跨家族的目錄與 run 結構放 `specs/`。
- **實驗紀錄**寫在各家族的 `Experiment-log.md` 與 `INSIGHT.md`，不放 `docs/`。
- **NUS SoC 操作**是可攜流程，放 `skills/nus-soc-slurm/`；資料與 pipeline 契約放 `rules/`。

## 維護

- 只更新實際受影響的文件；不維護逐檔索引。
- 路由、入口或文件職責改變時更新本頁；資料夾職責改變時才更新根 README。
- 檔名規則見 [rules/documentation-rules.md](rules/documentation-rules.md)。
