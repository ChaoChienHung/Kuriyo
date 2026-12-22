"""Call a trained SASRec run from a pipeline (Pipeline/run.py or the app).

Setting: depth, how many items to return (default 50). Like the family's own evaluation,
history items are not filtered. The weights folder holds best.pt; the run's settings.json is
beside it or one level up. The catalog order comes from context["asins"], or from
asins.json beside the weights when there is no context (the app).
"""

from functools import lru_cache
import json
from pathlib import Path

import torch

from .model import SASRec


@lru_cache(maxsize=2)
def load(weights, num_items):
    folder = Path(weights)
    settings = next(path for path in (folder / "settings.json", folder.parent / "settings.json") if path.is_file())
    model = SASRec(num_items, **json.loads(settings.read_text())["model"]["config"])
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def run(request, inputs, params, context):
    asins = context.get("asins") or json.loads((Path(params["weights"]) / "asins.json").read_text())
    index = context.get("item_index") or {asin: i + 1 for i, asin in enumerate(asins)}
    model = load(str(params["weights"]), len(asins))
    history = [index[asin] for asin in request["history"]][-model.max_history:]
    sequence = torch.tensor([[0] * (model.max_history - len(history)) + history])
    top = model.scores(model(sequence)[:, -1])[0].topk(min(params.get("depth", 50), len(asins)))
    return [{"id": asins[i], "score": score} for score, i in zip(top.values.tolist(), top.indices.tolist())]
