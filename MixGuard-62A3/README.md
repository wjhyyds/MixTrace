# MixGuard

This repository hosts the dataset and companion implementation for the paper
**"How Attackers Launder Funds through Mixers: Characterization and Detection on
Ethereum."** It releases MixLaunder, a public case-level Ethereum mixer
laundering dataset covering 27 real-world incidents from 2020-2025 involving
Tornado Cash and Railgun, together with benign background data, generated case
reports, and the MixGuard framework for suspicious transaction detection and
case-level accomplice recovery across address behavior, fund flows, and
structural laundering patterns.

## Repository Layout

```text
.
|-- Code/      # Python implementation, summary features, and experiment outputs
|-- Dataset/   # Published transaction-path CSV datasets
`-- Report/    # Per-case HTML appendices for data summaries and fund-flow views
```

See `Code/README.md` for the detailed command-line workflow and
`Dataset/README.md` for the dataset schema and naming conventions.

## Pipeline Overview

The code implements a three-stage laundering detection and case assembly
pipeline:

1. **Stage 1: Tri-view encoder**
   - Trains a seed-level detector using address portrait features, aggregate
     flow features, and graph/path-bundle features.
   - Produces detection scores and learned embeddings.
2. **Stage 2: Strong-tie clusterer**
   - Builds a suspicious pool from Stage 1 outputs.
   - Links closely related seeds through embedding and relation-neighbor
     evidence.
3. **Stage 3: Weak-tie merger**
   - Trains a cluster-pair merge model.
   - Merges fragmented strong-tie clusters into larger case assemblies.

The repository also includes scripts for 9-fold case-level cross-validation and
inference helpers.

## Data and Reports

- `Dataset/MixGuard_Dataset/` contains 27 labeled incident case directories.
  Each case directory contains upstream path edges, downstream path edges, and a
  combined transaction table with USD enrichment fields.
- `Dataset/Background_Dataset/` contains benign background history, upstream,
  and downstream CSVs.
- `Report/` contains two HTML appendices per labeled case: a data summary and a
  fund-flow view.



## Quick Start

Run pipeline commands from the `Code/` directory:

```bash
cd Code
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

The reported runs used Python 3.11. `Code/requirements.txt` pins the runtime
dependencies, including `numpy`, `pandas`, `scipy`, `scikit-learn`, PyTorch
2.4.1 with CUDA 12.4 wheels, `torch-geometric`, `lightgbm`, `xgboost`,
`networkx`, `hdbscan`, `matplotlib`, `tqdm`, and `joblib`.

The checked-in `Code/README.md` provides full commands for:

- Stage 1 training with `scripts/train.py`
- Stage 2 clustering with `scripts/build_pipeline.py`
- Stage 3 merging with `scripts/run_stage3_merge.py`
- 9-fold evaluation with `scripts/cross_validate.py`
- a CPU smoke test

## Included Outputs

The `Code/outputs/` directory contains recorded experiment artifacts, including:

- `full_run_seed17/`: a full three-stage run with model outputs, clustering
  artifacts, merge decisions, and summary JSON files.
- `cv_9fold_seed17_gpu/`: 9-fold cross-validation summaries in
  `kfold_raw.csv` and `kfold_agg.csv`.

These outputs are useful as reference artifacts and as examples of the files
produced by each stage.
