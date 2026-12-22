"""Contracts for running whole pipelines."""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT.parent) not in sys.path:   # app/ sits beside experiments/
    sys.path.insert(0, str(ROOT.parent))
TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    from Pipeline.run import evaluate, open_candidate
    from Recall.SASRec.baseline.tests.test_train import write_split
    from Recall.core.data import AsinSplit
    from app.core.runner import Runner, plan


@unittest.skipUnless(TORCH, "requires torch")
class PipelineRunTest(unittest.TestCase):
    def test_every_candidate_uses_existing_variants(self):
        paths = list((ROOT / "Pipeline").glob("*/*/pipeline.json"))
        self.assertTrue(paths)
        for path in paths:
            dag, runner = open_candidate(path.parent.parent.name, path.parent.name)
            for name in plan(dag):
                runner.find(dag["nodes"][name]["use"])

    def test_sasrec_alone_scores_the_same_as_its_own_evaluation(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            write_split(base / "data")
            trained = subprocess.run(
                [sys.executable, "-m", "Recall.SASRec.baseline.train", "--data-root", str(base / "data"),
                 "--runs-dir", str(base / "runs"), "--run-name", "r", "--epochs", "1", "--eval-every", "1",
                 "--hidden", "16", "--heads", "2", "--max-history", "4"], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(trained.returncode, 0, trained.stderr[-2000:])
            split = AsinSplit(base / "data", "Beauty")
            dag = {"nodes": {"recall": {"use": "Recall/SASRec/baseline", "run": "r", "depth": 10}}, "output": "recall"}
            metrics = evaluate(dag, Runner([ROOT], [str(base / "runs/{run}/checkpoints")]), split,
                               split.read("validation"), "")
            saved = base / "runs/r/validation/amazon2014-beauty"
            ranks = json.loads((saved / "best-ranks.json").read_text())
            self.assertEqual(metrics["per_user"], {key: ranks[key] for key in ("max_rank", "users", "ranks")})
            self.assertEqual(metrics["ndcg@10"], json.loads((saved / "best.json").read_text())["ndcg@10"])

    def test_command_line_run(self):
        """A copy of the needed code with a fake node, so the repository's runs stay untouched."""
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            ignore = shutil.ignore_patterns("__pycache__", "tests")
            shutil.copytree(ROOT.parent / "app", base / "app", ignore=ignore)   # app/ sits beside experiments/
            for name in ("core", "Recall/core"):
                shutil.copytree(ROOT / name, base / name, ignore=ignore)
            (base / "Pipeline/Recommend/first").mkdir(parents=True)
            for name in ("Recall/__init__.py", "Pipeline/__init__.py", "Pipeline/run.py"):
                shutil.copy(ROOT / name, base / name)
            node = base / "Recall/First/baseline/node.py"
            node.parent.mkdir(parents=True)
            node.write_text("def run(request, inputs, params, context):\n"
                            "    return [{'id': a, 'score': 0} for a in context['asins'][:params['depth']]]\n")
            pipeline = base / "Pipeline/Recommend/first/pipeline.json"
            dag = {"nodes": {"recall": {"use": "Recall/First/baseline", "depth": 5}}, "output": "recall"}
            pipeline.write_text(json.dumps(dag))
            write_split(base / "data/amazon_reviews")

            def run(*arguments):
                return subprocess.run([sys.executable, "-m", "Pipeline.run", "Recommend", "first", *arguments],
                                      cwd=base, capture_output=True, text=True)

            folder = base / "Pipeline/Recommend/first/runs/main"
            self.assertNotEqual(run("--eval-test-only").returncode, 0, "validation comes first")
            self.assertFalse(folder.exists())
            first = run()
            self.assertEqual(first.returncode, 0, first.stderr[-2000:])
            # Targets are items 5 to 8 of 12; the node always returns items 1 to 5.
            self.assertEqual(json.loads(first.stdout)["recall@5"], 0.25)
            tested = run("--eval-test-only")
            self.assertEqual(tested.returncode, 0, tested.stderr[-2000:])
            self.assertNotEqual(run("--eval-test-only").returncode, 0, "test must run once")
            compared = subprocess.run([sys.executable, "-m", "core.compare", "--setting", "a", str(folder)],
                                      cwd=base, capture_output=True, text=True)
            self.assertEqual(compared.returncode, 0, compared.stderr[-2000:])
            dag["nodes"]["recall"]["depth"] = 6
            pipeline.write_text(json.dumps(dag))
            self.assertIn("mismatch", run().stderr)


if __name__ == "__main__":
    unittest.main()
