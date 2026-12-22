"""Run one whole pipeline, such as Recall then Ranking, on an Amazon 2014 split.

    python -m Pipeline.run Recommend <candidate> --category Beauty [--run-name main]

Nothing is trained here. <candidate> is Pipeline/<feature>/<candidate>/pipeline.json; "app"
is the pipeline the app uses now, run with only the app's nodes and models. Results use the
run layout of core/runs.py, so core.compare accepts pipeline runs and model runs together.
Held-out test runs only with --eval-test-only, once per run.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT.parent, ROOT):          # the repository root holds app/, ROOT holds the variants
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.core.runner import PipelineError, Runner, feature, plan
from core.experiment import write_json
from core.runs import PER_USER, RunError, RunLayout, check_settings, run_section, write_ranks
from Recall.core.data import AsinSplit
from Recall.core.metrics import per_user, ranking_metrics

KS = (5, 10)
# Must match to reopen a run.
KEYS = {name: name for name in ("pipeline", "code", "data.catalog.sha256", "data.splits.validation.sha256",
                                "data.splits.test.sha256", "data.max_validation_examples")}


def open_candidate(name, candidate, cache=None):
    """Return the pipeline and its runner. "app" sees only the app; candidates see variants here first."""
    path = None if candidate == "app" else ROOT / "Pipeline" / name / candidate / "pipeline.json"
    dag, nodes, weights = feature(name, path)
    if path:
        nodes, weights = [ROOT, *nodes], [str(ROOT / "{use}/runs/{run}/checkpoints"), *weights]
    return dag, Runner(nodes, weights, cache)


def evaluate(dag, runner, split, rows, fingerprint):
    """Same metrics as the Recall models: one target per user, full history."""
    context = {"asins": split.asins, "item_index": split.item_index}
    requests = []
    for row in rows:
        request = {"history": [split.asins[item - 1] for item in row["history"]]}
        result = runner.run(dag, request, context, fingerprint=fingerprint)
        requests.append(([item["id"] for item in result[:max(KS)]], split.asins[row["target"] - 1]))
    return {**ranking_metrics(requests, KS), "examples": len(rows),
            PER_USER: per_user((row["user_id"] for row in rows), requests, max(KS))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("feature")
    parser.add_argument("candidate")
    parser.add_argument("--category", default="Beauty")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/amazon_reviews")
    parser.add_argument("--run-name", default="main")
    parser.add_argument("--runs-dir", type=Path, help="default: Pipeline/<feature>/<candidate>/runs")
    parser.add_argument("--max-validation-examples", type=int)
    parser.add_argument("--eval-test-only", action="store_true", help="evaluate held-out test once")
    args = parser.parse_args(argv)
    if Path(args.run_name).name != args.run_name or args.run_name in ("", ".", ".."):
        parser.error("--run-name must be one directory name")
    try:
        split = AsinSplit(args.data_root, args.category)
        dag, runner = open_candidate(args.feature, args.candidate, ROOT / ".cache/pipeline")
        layout = RunLayout((args.runs_dir or ROOT / "Pipeline" / args.feature / args.candidate / "runs")
                           / args.run_name, split.eval_set)
        settings = {
            "run": run_section(args.run_name, args.feature, args.candidate, "Pipeline.run", ROOT, "cpu", None),
            "pipeline": dag,
            "code": {"app/core": runner.shared, **{
                name: runner.digest(runner.find(dag["nodes"][name]["use"]).glob("*.py")) for name in plan(dag)}},
            "data": split.settings(ROOT, None, None, args.max_validation_examples)}
        if layout.settings.is_file():
            check_settings(json.loads(layout.settings.read_text()), settings, KEYS, "run settings")
        elif args.eval_test_only:
            raise RunError("evaluate validation before test: {}".format(layout.root))
        name = "test" if args.eval_test_only else "validation"
        metrics_path, ranks_path = ((layout.test_metrics, layout.test_ranks) if args.eval_test_only
                                    else (layout.best_metrics, layout.best_ranks))
        if args.eval_test_only and metrics_path.exists():
            raise RunError("test already evaluated: {}".format(metrics_path))
        rows = split.read(name, None if args.eval_test_only else args.max_validation_examples)
        metrics = evaluate(dag, runner, split, rows, split.catalog_sha256)
        ranks = metrics.pop(PER_USER)
        metrics.update(split=name, set=layout.eval_set)
        # Written only now, so a pipeline that cannot run leaves no empty run behind.
        layout.root.mkdir(parents=True, exist_ok=True)
        if not layout.settings.is_file():
            write_json(layout.settings, settings)
        with layout.logger() as logger:
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(metrics_path, metrics)
            write_ranks(ranks_path, ranks, split=name, set=layout.eval_set)
            logger.event("{}_completed".format(name), metrics=metrics)
    except (PipelineError, RunError) as error:
        parser.error(str(error))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
