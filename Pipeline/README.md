# Pipeline

把各階段的變體接成一條完整的鏈路（例如 Recall → Ranking），看最後的推薦有沒有變好。單一階段進步，不代表最後結果也會進步。

這裡沒有模型程式，也不訓練任何東西。版面和模型家族一樣：功能相當於家族，候選鏈路相當於變體。

| 功能 | 說明 |
| --- | --- |
| [`Recommend/`](Recommend/README.md) | 依使用者的歷史推薦下一件商品 |

## 怎麼接

`Pipeline/<功能>/<候選>/pipeline.json` 描述鏈路：

- `use` 是變體的路徑，那個變體要有 `node.py`；`run` 是它的哪一次訓練；`inputs` 是上游節點；其他欄位都是設定。
- Recall 與 Ranking 節點都回傳 `[{"id": <ASIN>, "score": <分數>}]`，由高到低。
- `node.py` 只包裝既有模型，不改變體的行為，所以可以加在已凍結的變體裡。

## 執行

從 repo 根目錄執行，需要該 run 的 `checkpoints/best.pt`：

```bash
python -m Pipeline.run Recommend sasrec --category Beauty
python -m Pipeline.run Recommend sasrec --category Beauty --eval-test-only
python -m core.compare --setting sasrec Pipeline/Recommend/sasrec/runs/main --setting new Pipeline/Recommend/<候選>/runs/main
```

- run 的版面與 [`core/`](../core/README.md#run-目錄) 相同，所以可以直接和模型自己的 run 比較。
- 候選名稱 `app` 代表應用端目前使用的鏈路，只用 `app/` 裡的節點與權重。目前還沒有選定。
- 一次只換一個節點。比較 Ranking 時，Recall 要用同一個 run 和相同的 `depth`。
- 沒有改變的節點會重用 `.cache/pipeline/` 的結果。既有 run 的權重不可更換；要換就訓練新的 run。

> ⚠️ 逐一請求執行，不分批。batch 大小不同時，浮點誤差可能讓分數幾乎相同的商品互換名次；SASRec 在 5,000 位使用者上核對過，名次與它自己的評估完全相同，換模型時要再核對一次。
