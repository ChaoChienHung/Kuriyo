# AGENTS

Root instructions and **repo-wide non-regression invariants** for **Kuriyo** (recommendation research, staged SID/training pipelines, and Reproducible Experiment Tracking). Keep this root file under `150 lines / 12 KiB`; read `README.md` (`實驗設計與統計檢定` for stats rules) and `docs/index.md` for LLM wiki navigation.

## Commands

Run the smallest relevant check first; use unified entry points and validate stages before full runs:

```bash
python3 -m unittest                                                     # Discover & run unit/contract tests
python3 -m scripts.ensure_amazon_reviews_2014 --category <cat|all>      # Idempotent 2014 ASIN split prep/check
python3 -m Recall.TIGER.baseline.train                                  # Baseline paper-configured TIGER entry point
```

For Slurm pipelines, use stage-selectable `run.sbatch` (`STAGE=prepare|sid|materialize|train|test|all`); read `skills/nus-soc-slurm/SKILL.md` before operating NUS SoC jobs.

## Boundaries

### Always

- Read `README.md` (`實驗設計與統計檢定` before planning/comparing/concluding from runs), `HANDOFF.md` (`< 100k tokens`), and `git status --short` before acting; distinguish validation metrics from held-out `test/` results and observed log output from artifact verification.
- Read the matching subsystem contract below before modifying data pipelines, SID generators, shared `core/`/`Recall/core/` utilities, model variants, or `docs/`.
- Give every run a unique `RUN_NAME` output directory (`core/runs.py`); keep raw datasets, checkpoints, and large generated artifacts gitignored, committing only `settings.json`, `events.log`, `validation/`, and `test/` for runs backed by an `Experiment-log.md` entry.
- Update `HANDOFF.md` whenever run evidence, blockers, or next steps change (without copying `HANDOFF.md` stopping points into `TODO.md`).

### Ask first

- Installing dependencies, publishing data, deleting non-smoke run artifacts, submitting remote Slurm jobs, or pushing to remote unless authorized.
- Modifying shared cross-model interfaces (`core/`, `Recall/core/`, `utils/`, `Representations/`) or ambiguous contracts: propose the smallest workable change and run fixed-seed parity checks before/after.

### Never

- Mutate behavior of a variant that already has an entry in `Experiment-log.md` for identical settings (clone into a descriptively named new variant directory instead).
- Commit raw datasets, downloaded images, checkpoints, `train/`, credentials, smoke-test run dirs, or duplicate/untracked `.agents/skills/source-command-*` tool exports.
- Commit run records from a different machine than the runner, or reuse an SoC `RUN_NAME` for local runs.
- Put rules exclusively in `CLAUDE.md` or `.claude/` (`CLAUDE.md` may only contain a one-line `@AGENTS.md` import, e.g. `docs/CLAUDE.md`), or assume unimplemented architectures/layouts exist before checking the tree.

## On-demand subsystem contracts

Delegate detailed pipeline, statistical, variant, and wiki conventions to focused files so root rules remain concise:

| Subsystem | Scope | Contract |
| --- | --- | --- |
| Data & Pipelines | Amazon 2014 splits, SID generation, `run.sbatch` stages & SoC Slurm | `docs/rules/data-and-pipeline-contracts.md`, `skills/nus-soc-slurm/SKILL.md` |
| Experiments & Variants | `Experiment-log.md`, `INSIGHT.md`, stats rules, `core/runs.py` & frozen variants | `docs/rules/experiment-and-variant-contracts.md` |
| Architecture Specs | Model family directory layout & run directory schema | `docs/architecture/model-family-layout.md`, `docs/architecture/run-directory.md` |
| Model Families | Family-specific training & architecture docs (`FMRec`, `SASRec`, `SID`, `TIGER`) | `docs/subsystems/` (`fmrec.md`, `sasrec.md`, `sid-rqvae-training.md`, `tiger-training.md`) |
| LLM Wiki (`docs/`) | Wiki formatting, update targets & `/docs-sync` workflow | `docs/AGENTS.md`, `docs/index.md` |

## Repo-wide non-regression invariants

- **Frozen variants & variant isolation**: Variants never cross-import from sibling variants; once logged in `Experiment-log.md`, identical CLI args must yield identical losses/metrics across commits.
- **Split & SID provenance**: Keep Amazon years, categories (`Beauty`, `Sports_and_Outdoors`, `Toys_and_Games`), SID recipes, and splits strictly separated (`validation/` for selection, `test/` for held-out evaluation); never silently overwrite partial artifacts.
- **Run directory & Git allow-list**: Use `core/runs.py` + `core/run_logging.py` with session IDs (never rely solely on Slurm stdout); Git tracks only `settings.json`, `events.log`, `validation/`, and `test/` for logged runs.
- **Single instruction source**: `AGENTS.md` (root + `docs/AGENTS.md`) is the sole agent instruction SSOT across all tools.

## Engineering discipline & tracking

- **Statistical rigor & reproducibility**: Require `README.md` seed counts (1 exploratory, `>= 3` claim, 5 paper-level), mean ± std + 95% CIs, and fixed-seed parity checks on shared-code edits; log *Expectation* before runs and separate facts from hypotheses (`**H<n> — claim:**`) in layered `INSIGHT.md`.
- **Documentation ownership**: `README.md` (setup & stats protocol), `AGENTS.md` + `docs/rules/` (contracts & invariants), `HANDOFF.md` (`< 100k tokens`), `TODO.md` (Context/Scope/Acceptance), `REVIEW.md` (Delivered/Evidence/Review focus), plus `Experiment-log.md` & `INSIGHT.md` for research records.
