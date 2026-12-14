# MixGuard 2026

Runnable MixGuard package for the three-stage laundering detection and case
assembly pipeline.

## Directory Layout

```text
MixGuard_2026/
├── README.md
├── cases/                  # local summary data used by default loaders
├── outputs/                # experiment outputs
├── scripts/
│   ├── train.py            # Stage 1: tri-view encoder training
│   ├── build_pipeline.py   # Stage 2: strong-tie clustering
│   ├── run_stage3_merge.py # Stage 3: weak-tie cluster merge
│   ├── cross_validate.py   # 9-fold end-to-end evaluation
│   ├── infer.py            # inference helper
│   └── metrics_util.py     # metric utilities
└── src/
    └── mixguard/
        ├── data/           # loaders, splits, feature schema, path bundles
        ├── clustering/     # strong-tie clustering and weak-tie merge
        └── eval/           # clustering metrics
```

## Setup

Run all commands from the project root:

```bash
cd /workspace/MixGuard_2026
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

The reported runs used Python 3.11. `requirements.txt` pins the runtime
dependencies, including `numpy`, `pandas`, `scipy`, `scikit-learn`, PyTorch
2.4.1 with CUDA 12.4 wheels, `torch-geometric`, `lightgbm`, `xgboost`,
`networkx`, `hdbscan`, `matplotlib`, `tqdm`, and `joblib`.

The default path-bundle loader expects transaction-path data at:

```text
/workspace/Mixer_Laundering_dataset
```

The summary tables used by the default training pipeline are included in:

```text
cases/_summary/
```

## Stage 1: Tri-View Encoder

Train the encoder and detection head:

```bash
python scripts/train.py \
  --output-dir outputs/run_seed17/gnn \
  --random-state 17 \
  --epochs 40 \
  --patience 8 \
  --device cuda
```

Main Stage 1 outputs:

```text
outputs/run_seed17/gnn/best_state.pt
outputs/run_seed17/gnn/gnn_summary.json
outputs/run_seed17/gnn/path_embeddings__gnn_v9_proj__case_holdout.csv
outputs/run_seed17/gnn/path_embeddings__gnn_v9_fused__case_holdout.csv
outputs/run_seed17/gnn/predictions_all_splits__gnn_v9__case_holdout.csv
outputs/run_seed17/gnn/test_predictions__gnn_v9__case_holdout.csv
```

## Stage 2: Strong-Tie Clustering

Build suspicious-pool clustering artifacts from Stage 1 embeddings and
prediction scores:

```bash
python scripts/build_pipeline.py \
  --emb-csv outputs/run_seed17/gnn/path_embeddings__gnn_v9_proj__case_holdout.csv \
  --pred-csv outputs/run_seed17/gnn/predictions_all_splits__gnn_v9__case_holdout.csv \
  --method-tag mixguard_seed17 \
  --output-dir outputs/run_seed17/pipeline \
  --relation-neighbor-topk 20 \
  --relation-score-threshold 0.90 \
  --relation-mutual-knn
```

Main Stage 2 outputs:

```text
outputs/run_seed17/pipeline/build_summary.json
outputs/run_seed17/pipeline/suspicious_pool_predictions_{train,val,test}.csv
outputs/run_seed17/pipeline/suspicious_pool_clusters_{train,val,test}.csv
outputs/run_seed17/pipeline/suspicious_pool_relation_candidates_{train,val,test}.csv
outputs/run_seed17/pipeline/suspicious_pool_relation_edges_{train,val,test}.csv
```

## Stage 3: Weak-Tie Merge

Train the cluster-pair merge model and produce final merged clusters:

```bash
python scripts/run_stage3_merge.py \
  --pipeline-dir outputs/run_seed17/pipeline \
  --output-dir outputs/run_seed17/pipeline/merge_eval \
  --pairs-dir outputs/run_seed17/pipeline/pairs \
  --backend lightgbm \
  --merge-threshold 0.75
```

Main Stage 3 outputs:

```text
outputs/run_seed17/pipeline/pairs/cluster_merge_{train,val,test}_pairs.csv
outputs/run_seed17/pipeline/merge_eval/merge_eval_summary.json
outputs/run_seed17/pipeline/merge_eval/merged_clusters.csv
outputs/run_seed17/pipeline/merge_eval/merge_decisions.csv
outputs/run_seed17/pipeline/merge_eval/cluster_merge_test_scored.csv
```

## 9-Fold Evaluation

Run the full three-stage pipeline across 9 case-level folds:

```bash
python scripts/cross_validate.py \
  --output-root outputs/cv_9fold_seed17_gpu \
  --n-folds 9 \
  --random-state 17 \
  --epochs 40 \
  --patience 8
```

Final 9-fold outputs:

```text
outputs/cv_9fold_seed17_gpu/kfold_raw.csv
outputs/cv_9fold_seed17_gpu/kfold_agg.csv
outputs/cv_9fold_seed17_gpu/fold*/
```

In `kfold_agg.csv`, `purity` denotes the mean major-case share metric.

## Quick Smoke Test

Use this only to verify that the pipeline can run end-to-end:

```bash
python scripts/train.py \
  --output-dir outputs/smoke_run/gnn \
  --random-state 17 \
  --epochs 1 \
  --patience 1 \
  --num-workers 0 \
  --device cpu \
  --batches-per-epoch 1 \
  --eval-batch-size 128
```

Then run Stage 2 and Stage 3 with the smoke output paths shown above.
