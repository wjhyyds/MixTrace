"""Stage 3: build weak-tie pair data and merge strong-tie clusters."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixguard.clustering.pair_dataset import build_cluster_pair_dataset_bundle  # noqa: E402
from mixguard.clustering.weak_tie import run_cluster_merge  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/apply MixGuard Stage 3 weak-tie merge model.")
    parser.add_argument("--pipeline-dir", required=True, help="Directory produced by scripts/build_pipeline.py.")
    parser.add_argument("--output-dir", default=None, help="Merge output dir. Defaults to <pipeline-dir>/merge_eval.")
    parser.add_argument("--pairs-dir", default=None, help="Pair dataset dir. Defaults to <pipeline-dir>/pairs.")
    parser.add_argument("--backend", default="lightgbm", choices=["lightgbm", "random_forest", "logistic_regression", "xgboost"])
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--merge-threshold", type=float, default=0.75)
    parser.add_argument("--min-cross-edges", type=int, default=2)
    parser.add_argument("--min-top3-relation", type=float, default=0.65)
    parser.add_argument("--purity-threshold", type=float, default=0.80)
    parser.add_argument("--include-noise", action="store_true", help="Include noise clusters in pair training data.")
    args = parser.parse_args()

    pipeline_dir = Path(args.pipeline_dir)
    pairs_dir = Path(args.pairs_dir) if args.pairs_dir else pipeline_dir / "pairs"
    output_dir = Path(args.output_dir) if args.output_dir else pipeline_dir / "merge_eval"

    pair_manifest = build_cluster_pair_dataset_bundle(
        train_run_dir=pipeline_dir,
        val_run_dir=pipeline_dir,
        test_run_dir=pipeline_dir,
        output_dir=pairs_dir,
        purity_threshold=float(args.purity_threshold),
        exclude_noise=not bool(args.include_noise),
    )
    summary = run_cluster_merge(
        dataset_dir=pairs_dir,
        test_run_dir=pipeline_dir,
        output_dir=output_dir,
        test_split_name="test",
        backend=str(args.backend),
        random_state=int(args.random_state),
        merge_threshold=float(args.merge_threshold),
        min_cross_edges=int(args.min_cross_edges),
        min_top3_relation=float(args.min_top3_relation),
        feature_columns=None,
    )

    result = {
        "pair_manifest": pair_manifest,
        "merge_summary": summary,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
