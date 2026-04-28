# FSVS-Hybrid

FSVS-Hybrid is a few-shot virtual screening codebase for unseen protein targets under scaffold-heldout evaluation. The repository contains only the experiment-critical source code, launch scripts, configs, tests, and lightweight reproducibility utilities.

## Repository Contents

- `src/fsvs_lit_pcba/`: core data loading, scaffold splitting, metrics, baselines, FiLM scorer, prototype support scoring, hybrid fusion, novelty, and post-hoc analysis utilities.
- `scripts/`: experiment launchers, queue builders, external benchmark runners, summary scripts, and audit utilities.
- `configs/`: representative experiment configurations from the completed LIT-PCBA runs.
- `tests/`: unit tests for metrics, splitters, chemistry utilities, baselines, hybrid fusion, and BindingDB helpers.
- `paper_submission_tables_20260424/build_submission_tables.py`: lightweight script used to regenerate manuscript tables from locked summaries.
- `environment/`: cluster-side package mirror configuration retained for reproducibility context.

Large or machine-specific artifacts are intentionally not tracked: conda environments, caches, raw benchmark data, logs, model checkpoints, generated queues, and experiment outputs.

## Basic Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

For GPU experiments, install a PyTorch build matching the local CUDA version before running the full benchmark scripts.

## Quick Checks

```bash
pytest
python -m compileall src scripts tests
```

## Data And Model Paths

The checked-in configs preserve the completed experiment settings, but their data, cache, log, and Hugging Face model paths should be adapted to the target machine before re-running. The raw LIT-PCBA, BindingDB, DUD-E, cache, and output folders are excluded from Git by design.

