# 文件規則

- 修改文件前讀受影響文件與其上下文；每個事實或要求只放一個權威位置，其他地方用連結。
- 依用途與約束強度放置文件，分類見 [docs/README.md](../README.md)；職責或入口改變時同步更新它的「依任務查找」與「功能導覽」。
- 文件以**繁體中文**撰寫；frontmatter、檔案路徑、指令與程式識別字保持原文。
- 引用程式寫 `path/to/file:line`，**不貼程式碼**：說明它做什麼、為什麼，並指向位置。頁首用「出處」列出這頁描述的程式與外部來源；沒有證據的說法標 `(unverified)`。
- **每個陷阱獨立寫成 `> ⚠️` 段落**：會咬到下一個改這段程式的人的事（順序有意義、設定必須保留、看起來錯其實對的修正）。陷阱不要埋在一般敘述裡。
- 實驗事實寫在各家族的 `Experiment-log.md`，結論與假設寫在 `INSIGHT.md`；docs 連結它們，不重抄數字。
- **不記錄任何秘密值**，最多寫變數名稱。可記錄 NUS SoC Slurm 的 partition、job ID 與叢集路徑，但不記錄帳號密碼、token 或 Hugging Face 憑證。
- 重新命名或搬移文件時更新所有連結；變更後依 [documentation-sync-workflow.md](../workflows/documentation-sync-workflow.md) 同步。
- 檔名用 kebab-case 並加分類後綴：`specs/` → `-spec.md`、`rules/` → `-rules.md`、`workflows/` → `-workflow.md`、`guide/` → `-guide.md`、`templates/` → `-templates.md`、`design/` → `-design.md`；`tech/`、`miscellaneous/` 不加後綴。
