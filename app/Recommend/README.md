# Recommend

依使用者的歷史推薦下一件商品。還沒有選定的鏈路；第一條在 [`experiments/Pipeline/Recommend/`](../../experiments/Pipeline/Recommend/README.md) 勝出後複製到這裡。

- **輸入**：`{"history": ["<ASIN>", ...]}`，由舊到新
- **輸出**：`[{"id": "<ASIN>", "score": <分數>}]`，由高到低

採用 SASRec 時，權重資料夾要放 `best.pt`、該 run 的 `settings.json`，以及依 catalog 順序列出所有商品的 `asins.json`。
