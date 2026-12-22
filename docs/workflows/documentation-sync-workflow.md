# 文件同步流程

在行為、介面、資料、實驗設定、工作流或文件變更後使用。

1. 找出受影響的行為、契約（資料切分、SID 版本、run 目錄、凍結變體）、工作流與文件入口。
2. 用 [docs/README.md](../README.md) 找權威文件；改到程式時，對照「功能導覽」中該區的頁面（例如改 `experiments/Recall/TIGER/baseline/train.py` → [tiger-training](../tech/tiger-training.md)），並檢查 `README.md`、`AGENTS.md`、`HANDOFF.md`、各家族 `Experiment-log.md`／`INSIGHT.md` 是否受影響。
3. 只更新權威文件與必要導覽；描述已改變的程式時同步更新頁首「出處」與引用行號，新發現的陷阱寫成 `> ⚠️` 段落。
4. 檢查變更過的路徑與連結，執行符合變更的檢查（見 `AGENTS.md` 的 Commands），並回報未驗證項目。
