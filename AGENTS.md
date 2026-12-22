# AGENTS

Root instructions and **repo-wide non-regression invariants** for **Kuriyo** (recommendation research, staged SID/training pipelines, and Reproducible Experiment Tracking). Keep this root file under `150 lines / 12 KiB`; read `README.md` (`實驗設計與統計檢定` for stats rules) and `docs/README.md` for docs navigation.

## Related

- `README.md`: terminology, repository map, everyday workflow, and the full documentation-ownership map.
- `docs/`: contracts, procedures, guides, and implementation notes; enter through `docs/README.md`.
- `skills/`: portable task procedures; check triggers as described in Documentation & Skills below.

## Commands

Run the smallest relevant check first; use unified entry points and validate stages before full runs. Run these from `experiments/`:

```bash
python3 -m unittest                                                     # Discover & run unit/contract tests
python3 -m scripts.ensure_amazon_reviews_2014 --category <cat|all>      # Idempotent 2014 ASIN split prep/check
python3 -m Recall.TIGER.baseline.train                                  # Baseline paper-configured TIGER entry point
python3 -m Pipeline.run Recommend <candidate> --category Beauty          # Evaluate a whole pipeline (experiments/Pipeline/README.md)
```

For Slurm pipelines, submit `experiments/scripts/run.sbatch` from the repository root; it is stage-selectable (`STAGE=prepare|sid|materialize|train|test|all`); read `skills/nus-soc-slurm/SKILL.md` before operating NUS SoC jobs.

## Boundaries

### Always

- **Enter through the indexes first (unconditional)**: before any non-trivial task, do both steps in Documentation & Skills (`docs/README.md` routes, `skills/` triggers) and read `README.md` (Terminology, Repository Map, Documentation ownership). When resuming work, read `HANDOFF.md` and check `git status --short`. Read `README.md` `實驗設計與統計檢定` before planning, comparing, or concluding from runs; keep `HANDOFF.md` under 100k tokens. Distinguish validation metrics from held-out `test/` results and observed log output from artifact verification.
- Give every run a unique `RUN_NAME` output directory (`experiments/core/runs.py`); keep raw datasets, checkpoints, and large generated artifacts gitignored, committing only `settings.json`, `events.log`, `validation/`, and `test/` for runs backed by an `Experiment-log.md` entry.
- Update `HANDOFF.md` whenever run evidence, blockers, or next steps change (without copying `HANDOFF.md` stopping points into `TODO.md`).

### Ask first

- Installing dependencies, publishing data, deleting non-smoke run artifacts, submitting remote Slurm jobs, or pushing to remote unless authorized.
- Modifying shared cross-model interfaces (`experiments/core/`, `experiments/Recall/core/`, `experiments/utils/`, `experiments/Representations/`) or ambiguous contracts: propose the smallest workable change and run fixed-seed parity checks before/after.

### Never

- Mutate behavior of a variant that already has an entry in `Experiment-log.md` for identical settings (clone into a descriptively named new variant directory instead).
- Commit raw datasets, downloaded images, checkpoints, `train/`, credentials, smoke-test run dirs, or duplicate/untracked `.agents/skills/source-command-*` tool exports.
- Commit run records from a different machine than the runner, or reuse an SoC `RUN_NAME` for local runs.
- Put rules exclusively in `CLAUDE.md` or `.claude/` (a `CLAUDE.md` may only contain a one-line `@AGENTS.md` import), or assume unimplemented architectures/layouts exist before checking the tree.

## Documentation & Skills

This file holds no task-to-document routes: they live in one place so they can grow without growing this file. No agent loads these folders automatically, so before any non-trivial task:

1. **`docs/`**: read `docs/README.md` and open every document it routes the task to. To add a route, edit `docs/README.md`, not this file.
2. **`skills/`**: list triggers with `grep -H '^description:' skills/*/SKILL.md`; when a description's `Use when ...` matches, read that `SKILL.md` in full and follow it, opening its `references/` as it directs. A new skill needs no route anywhere else.

Repo-specific procedures go in `docs/workflows/`; portable, self-contained ones go in `skills/` (placement rules in `docs/README.md`). Experiment facts live in each family's `Experiment-log.md`; verified findings and hypotheses in layered `INSIGHT.md`.

## Repo-wide non-regression invariants

- **Frozen variants & variant isolation**: Variants never cross-import from sibling variants; once logged in `Experiment-log.md`, identical CLI args must yield identical losses/metrics across commits.
- **Split & SID provenance**: Keep Amazon years, categories (`Beauty`, `Sports_and_Outdoors`, `Toys_and_Games`), SID recipes, and splits strictly separated (`validation/` for selection, `test/` for held-out evaluation); never silently overwrite partial artifacts.
- **App and pipelines**: `app/` never imports research code and holds one pipeline per feature; candidates stay in `experiments/Pipeline/<feature>/<candidate>/`. Change one node per comparison. The owner decides what enters `app/`; copy it and leave the variant in place.
- **Run directory & Git allow-list**: Use `experiments/core/runs.py` + `experiments/core/run_logging.py` with session IDs (never rely solely on Slurm stdout); Git tracks only `settings.json`, `events.log`, `validation/`, and `test/` for logged runs.
- **Single instruction source**: root `AGENTS.md` is the sole agent instruction SSOT across all tools; task-to-document routes live only in `docs/README.md`.

## Engineering discipline & tracking

- **Statistical rigor & reproducibility**: Require `README.md` seed counts (1 exploratory, `>= 3` claim, 5 paper-level), mean ± std + 95% CIs, and fixed-seed parity checks on shared-code edits; log *Expectation* before runs and separate facts from hypotheses (`**H<n> — claim:**`) in layered `INSIGHT.md`.
- **Documentation ownership**: `README.md` (setup & stats protocol), `AGENTS.md` + `docs/rules/` (contracts & invariants), `HANDOFF.md` (`< 100k tokens`), `TODO.md` (Context/Scope/Acceptance), `REVIEW.md` (Delivered/Evidence/Review focus), plus `Experiment-log.md` & `INSIGHT.md` for research records.
