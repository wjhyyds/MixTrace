"""Stage 3 (MixGuard-v2): Cross-Mixer Virtual Bridge pair construction & weak-tie cluster merge."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixguard.clustering.cross_mixer_bridge import run_cluster_merge_v2  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="MixGuard-v2 Stage 3 weak-tie merge with Cross-Mixer Virtual Bridge.")
    parser.add_argument("--pipeline-dir", required=True)
    parser.add_argument("--emb-csv", required=True, help="Stage 1 proj embeddings CSV.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--pairs-dir", default=None)
    parser.add_argument("--backend", default="lightgbm", choices=["lightgbm", "logistic_regression", "hist_gradient_boosting"])
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--merge-threshold", type=float, default=0.75)
    parser.add_argument("--use-val-threshold", action="store_true")
    parser.add_argument("--min-cross-edges", type=int, default=2)
    parser.add_argument("--min-top3-relation", type=float, default=0.65)
    parser.add_argument("--min-bridge-composite", type=float, default=0.62)
    parser.add_argument("--min-bridge-bip-sim", type=float, default=0.78)
    parser.add_argument("--purity-threshold", type=float, default=0.80)
    parser.add_argument("--no-virtual-pairs", action="store_true")
    args = parser.parse_args()

    pipeline_dir = Path(args.pipeline_dir)
    pairs_dir = Path(args.pairs_dir) if args.pairs_dir else pipeline_dir / "pairs_v2"
    output_dir = Path(args.output_dir) if args.output_dir else pipeline_dir / "merge_eval_v2"

    summary = run_cluster_merge_v2(
        pipeline_dir=pipeline_dir,
        emb_csv=args.emb_csv,
        pairs_dir=pairs_dir,
        output_dir=output_dir,
        backend=args.backend,
        random_state=args.random_state,
        merge_threshold=args.merge_threshold,
        use_val_threshold=args.use_val_threshold,
        min_cross_edges=args.min_cross_edges,
        min_top3_relation=args.min_top3_relation,
        min_bridge_composite=args.min_bridge_composite,
        min_bridge_bip_sim=args.min_bridge_bip_sim,
        purity_threshold=args.purity_threshold,
        add_virtual_bridge_pairs=not args.no_virtual_pairs,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
