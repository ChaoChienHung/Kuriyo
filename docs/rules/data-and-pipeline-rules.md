# Data, SID & Staged Batch Pipeline Contracts

Detailed contracts for dataset preparation, Semantic ID (SID) generation, Slurm batch orchestration, and NUS SoC operations extracted from root `AGENTS.md` (zero rules dropped).

## Dataset & SID Artifact Layout

- **Amazon Reviews (`experiments/data/amazon_reviews/<year>/`)**:
  - Ignored downloads in `raw/<category>/`, shared item catalog in `catalog/<category>/`, and prepared splits in `<train|validation|test>/raw/<category>/`.
  - Versioned, model-independent item SID catalogs live in `artifacts/sids/<method>/<category>/<version>/`; converted split examples live in `<split>/sids/<method>/<category>/<version>/`.
  - Reserved SID method names: `sentence-t5_rqvae`, `sentence-t5_kmeans`, `sentence-t5_lsh`.
  - Split discipline: `validation/` is strictly for model selection; `test/` is held-out final evaluation. Preserve raw source files and keep years, categories, methods, and SID versions distinct. Document data sources, versions/collection dates, fields, filtering rules, and usage restrictions before relying on processed data.
- **2014 Splits (`Beauty`, `Sports_and_Outdoors`, `Toys_and_Games`)**:
  - Produced via `python3 -m scripts.prepare_amazon_reviews_2014 --category <category>`; checked/created idempotently via `python3 -m scripts.ensure_amazon_reviews_2014 --category <category|all>` (`scripts.prepare_amazon_reviews_2014_beauty` remains as the Beauty compatibility entry point).
  - Keep categories separate in splits, SIDs, runs, and reported results. Preserve per-user chronological leave-one-out splitting, source-row tie breaking, and the explicit 20-item history cap.
  - `experiments/Representations/SID/` owns model-independent SID generation (`experiments/Representations/SID/scripts/generate_sids.py`); `experiments/scripts/materialize_amazon_sids.py` converts all three splits after full item-catalog encoding.
  - Keep smoke-test results strictly distinct from full datasets and paper reproduction. Keep each component `README.md` accurate regarding runnable commands and planned work.

## Staged Batch Pipelines (`run.sbatch`)

- Prefer a single stage-selectable `run.sbatch` entry point per training pipeline (following `experiments/scripts/run.sbatch`; `CATEGORY` selects category). Keep orchestration in the batch script and core logic in reusable Python entry points.
- Support individual stages plus an `all` path executing in dependency order: for TIGER, `STAGE=prepare|sid|materialize|train|test|all` (`all` executes `prepare -> sid -> materialize -> train`, keeping final held-out `test` explicitly separate).
- Validate stage names and required input artifacts before expensive compute; fail fast and document automatic prerequisites (e.g., `STAGE=sid` preparing/verifying Beauty inputs first).
- Reuse completed artifacts only after verifying required files and manifests. Treat partial outputs as incomplete—never silently overwrite or delete them. Resume only stages with checkpoint support (`TIGER` training resumes from `latest.pt`; `SID/RQ-VAE` generation cannot resume mid-training).
- Keep dataset, SID version, and run identity aligned across stages: expose `SID_RECIPE`, `SID_VERSION`, and `RUN_NAME`, validate path values, reuse an SID version only when its manifest matches the requested recipe, and assign fresh output locations to new runs.
- Document Git-pull-to-run commands, env setup, stage prerequisites/outputs, log paths, checkpoints, and final evaluation in the component `README.md`. Keep SoC dependency overrides aligned with root `requirements.txt`.
- Reserve batch jobs for full runs and short interactive allocations for diagnostics. Log job ID and code revision, distinguish time-limit termination from success, and verify artifacts before reporting results.
- Add orchestration tests covering prerequisite ordering, artifact reuse, and failure propagation without requiring Slurm, downloads, or GPUs.

## NUS SoC Slurm Operations

- Before preparing or running Slurm scripts on NUS SoC, always read `skills/nus-soc-slurm/SKILL.md`.
- Treat partition names, GPU models, quotas, and access instructions copied from other projects as historical until verified against the live cluster.
