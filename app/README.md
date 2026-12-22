# Kuriyo app

可以直接使用的部分。研究用的程式留在 `experiments/` 下的 `Recall/`、`Ranking/` 和 `Pipeline/`。

```bash
python3 app/cli.py <功能> <request.json>     # 用 - 從 stdin 讀取
```

| 功能 | 說明 |
| --- | --- |
| [`Recommend`](Recommend/README.md) | 依使用者的歷史推薦下一件商品（尚未選定鏈路） |

- `<功能>/`：`pipeline.json` 是這個功能使用的鏈路，每個功能只有一條；`nodes/<名稱>/` 放採用的節點，一個步驟一個，用它做的事命名。
- `models/<名稱>/`：採用的權重，各功能共用，不進 Git；`release.json` 記錄來源。
- `core/`：各功能共用的程式；`runner.py` 負責執行 `pipeline.json`。第二個功能需要同一個節點時，移到 `core/nodes/`。
- 採用時用複製的，原本的變體留在原處；`pipeline.json` 的 `use` 和 `run` 改成 app 裡的名稱。`app/` 不引用外面的研究程式，功能之間也不互相引用。

> ⚠️ 引用時一律寫 `from app.core...`。`experiments/` 下另有研究用的 `core/`，兩者不同。
