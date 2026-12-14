"""9-fold case-level cross-validation for MixGuard-v2 (all 27 real-world laundering cases).

Uses the EXACT same component-aware 9-fold partition (`build_fold_splits`) and
metric definitions (`collect_fold_metrics`) as official `cross_validate.py`, ensuring
100% apples-to-apples comparison against `outputs/cv_9fold_seed17_gpu/kfold_raw.csv`.

For each fold 0..8:
  1. Stage 1: train_v2.py (EdgeResGAT + AttnPool + RoleAwareGatedFusion + Cross-Role/PU-Debiased SupCon)
  2. Stage 2: build_pipeline.py (exact official strong-tie clustering settings)
  3. Stage 3A (Ablation): original run_stage3_merge.py -> mixerguard/merge_eval_orig
  4. Stage 3B (Full MixGuard-v2): run_stage3_merge_v2.py (Dual-Branch Cross-Mixer Bridge) -> mixerguard/merge_eval
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cross_validate import build_fold_splits  # noqa: E402
from run_classic_clustering import (  # noqa: E402
    bcubed_prf,
    clustering_derived_detection,
    extra_clustering_metrics,
    pairwise_prf,
)


def run_cmd(cmd: list[str], *, log_path: Path, cwd: Path) -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{cwd / 'src'}:{env.get('PYTHONPATH', '')}"
    with open(log_path, "w") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(cwd), env=env)
    return p.returncode


def collect_metrics_for_eval_dir(artifact_dir: Path, merge_subdir: str, gnn_dir: Path) -> dict:
    merged_path = artifact_dir / merge_subdir / "merged_clusters.csv"
    pred_path = artifact_dir / "suspicious_pool_predictions_test.csv"
    if not merged_path.exists() or not pred_path.exists():
        return {}
    merged = pd.read_csv(merged_path)
    pred = pd.read_csv(pred_path)
    merged = merged.merge(pred[["sample_id", "label"]], on="sample_id", how="left")
    labels = pd.to_numeric(merged["merged_cluster_id"], errors="coerce").fillna(-1).astype(int).to_numpy()
    y_bin = merged["label"].astype(int).to_numpy()
    cases = merged["case_name"].astype(str).to_numpy()

    det = clustering_derived_detection(labels, y_bin)
    pair = pairwise_prf(labels, cases)
    bc = bcubed_prf(labels, cases)
    extra = extra_clustering_metrics(labels, cases)

    extra_from_summ: dict[str, float] = {}
    summ = artifact_dir / merge_subdir / "merge_eval_summary.json"
    if summ.exists():
        s = json.loads(summ.read_text())
        m = s.get("merged_metrics", {})
        for k in (
            "cluster_count",
            "ari",
            "nmi",
            "ami",
            "homogeneity",
            "best_cluster_coverage",
            "mean_top3_cluster_coverage",
            "mean_top5_cluster_coverage",
            "mean_top10_cluster_coverage",
            "near_full_recovery_rate_at_95_5",
            "near_full_recovery_rate_at_95_10",
            "mean_fragmentation_index",
            "mean_major_case_share",
        ):
            v = m.get(k)
            if isinstance(v, (int, float)):
                out_key = "purity" if k == "mean_major_case_share" else k
                extra_from_summ[out_key] = float(v)
        mt = s.get("merge_test_metrics", {})
        if isinstance(mt.get("merge_f1"), (int, float)):
            extra_from_summ["merge_f1"] = float(mt["merge_f1"])
        if isinstance(mt.get("merge_roc_auc"), (int, float)):
            extra_from_summ["merge_roc_auc"] = float(mt["merge_roc_auc"])

    gnn_summ = gnn_dir / "gnn_summary.json"
    if gnn_summ.exists():
        gs = json.loads(gnn_summ.read_text())
        if isinstance(gs.get("test_auroc"), (int, float)):
            extra_from_summ["gnn_test_auroc"] = float(gs["test_auroc"])
        if isinstance(gs.get("test_ap"), (int, float)):
            extra_from_summ["gnn_test_ap"] = float(gs["test_ap"])

    row: dict[str, float] = {}
    for d in (det, pair, bc, extra, extra_from_summ):
        row.update({k: float(v) for k, v in d.items() if isinstance(v, (int, float))})
    return row


def main():
    ap = argparse.ArgumentParser(description="9-fold CV for MixGuard-v2 across all 27 cases.")
    ap.add_argument("--random-state", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--min-epochs", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--cross-role-weight", type=float, default=1.2)
    ap.add_argument("--pu-debias-weight", type=float, default=0.35)
    ap.add_argument("--min-bridge-composite", type=float, default=0.68)
    ap.add_argument("--min-bridge-bip-sim", type=float, default=0.84)
    ap.add_argument("--output-root", type=str, default="outputs/cv9_mixguard_v2_seed17")
    ap.add_argument("--n-folds", type=int, default=9)
    ap.add_argument("--skip-training", action="store_true")
    args = ap.parse_args()

    root = ROOT
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    full_rows, orig_s3_rows = [], []
    t_total = time.time()

    for fold_idx in range(args.n_folds):
        splits = build_fold_splits(fold_idx)
        fold_dir = out_root / f"fold{fold_idx}"
        fold_dir.mkdir(exist_ok=True, parents=True)

        split_json = fold_dir / "case_split.json"
        split_json.write_text(json.dumps(splits, indent=2))
        print(f"\n===== FOLD {fold_idx}/{args.n_folds - 1} | test={splits['test']} =====", flush=True)

        gnn_dir = fold_dir / "gnn_v2"
        art_dir = fold_dir / "mixerguard"
        gnn_dir.mkdir(exist_ok=True, parents=True)
        art_dir.mkdir(exist_ok=True, parents=True)

        done_full = (art_dir / "merge_eval" / "merge_eval_summary.json").exists()
        done_orig = (art_dir / "merge_eval_orig" / "merge_eval_summary.json").exists()

        if done_full and done_orig:
            print("  existing fold outputs found; skipping", flush=True)
        elif not args.skip_training:
            if not (gnn_dir / "gnn_summary.json").exists():
                t0 = time.time()
                rc = run_cmd(
                    [
                        sys.executable,
                        "scripts/train_v2.py",
                        "--random-state", str(args.random_state),
                        "--epochs", str(args.epochs),
                        "--min-epochs", str(args.min_epochs),
                        "--patience", str(args.patience),
                        "--cross-role-weight", str(args.cross_role_weight),
                        "--pu-debias-weight", str(args.pu_debias_weight),
                        "--num-workers", "0",
                        "--device", "cuda",
                        "--output-dir", str(gnn_dir),
                        "--case-split-json", str(split_json),
                    ],
                    log_path=fold_dir / "train.log",
                    cwd=root,
                )
                print(f"  Stage 1 train_v2 rc={rc} elapsed={time.time() - t0:.0f}s", flush=True)
                if rc != 0:
                    print(f"  ! train_v2 failed; see {fold_dir}/train.log", flush=True)
                    continue

            if not (art_dir / "suspicious_pool_clusters_test.csv").exists():
                t0 = time.time()
                rc = run_cmd(
                    [
                        sys.executable,
                        "scripts/build_pipeline.py",
                        "--emb-csv", str(gnn_dir / "path_embeddings__gnn_v9_proj__case_holdout.csv"),
                        "--pred-csv", str(gnn_dir / "predictions_all_splits__gnn_v9__case_holdout.csv"),
                        "--method-tag", f"v2_fold{fold_idx}",
                        "--output-dir", str(art_dir),
                        "--relation-score-threshold", "0.90",
                        "--relation-neighbor-topk", "20",
                        "--relation-mutual-knn",
                    ],
                    log_path=fold_dir / "build.log",
                    cwd=root,
                )
                print(f"  Stage 2 build rc={rc} elapsed={time.time() - t0:.0f}s", flush=True)
                if rc != 0:
                    print(f"  ! build failed; see {fold_dir}/build.log", flush=True)
                    continue

            if not done_orig:
                t0 = time.time()
                rc = run_cmd(
                    [
                        sys.executable,
                        "scripts/run_stage3_merge.py",
                        "--pipeline-dir", str(art_dir),
                        "--pairs-dir", str(art_dir / "pairs_orig"),
                        "--output-dir", str(art_dir / "merge_eval_orig"),
                        "--backend", "lightgbm",
                        "--merge-threshold", "0.75",
                    ],
                    log_path=fold_dir / "merge_orig.log",
                    cwd=root,
                )
                print(f"  Stage 3A (Orig S3) rc={rc} elapsed={time.time() - t0:.0f}s", flush=True)

            if not done_full:
                t0 = time.time()
                rc = run_cmd(
                    [
                        sys.executable,
                        "scripts/run_stage3_merge_v2.py",
                        "--pipeline-dir", str(art_dir),
                        "--emb-csv", str(gnn_dir / "path_embeddings__gnn_v9_proj__case_holdout.csv"),
                        "--pairs-dir", str(art_dir / "pairs_v2"),
                        "--output-dir", str(art_dir / "merge_eval"),
                        "--backend", "lightgbm",
                        "--merge-threshold", "0.75",
                        "--min-bridge-composite", str(args.min_bridge_composite),
                        "--min-bridge-bip-sim", str(args.min_bridge_bip_sim),
                    ],
                    log_path=fold_dir / "merge_v2.log",
                    cwd=root,
                )
                print(f"  Stage 3B (Bridge S3) rc={rc} elapsed={time.time() - t0:.0f}s", flush=True)

        m_full = collect_metrics_for_eval_dir(art_dir, "merge_eval", gnn_dir)
        m_orig = collect_metrics_for_eval_dir(art_dir, "merge_eval_orig", gnn_dir)
        if m_full:
            full_rows.append({"fold": fold_idx, "test_cases": "|".join(splits["test"]), **m_full})
            print(
                f"  [Full v2] gnn_auroc={m_full.get('gnn_test_auroc', float('nan')):.4f} "
                f"det_auroc={m_full.get('det_auroc', float('nan')):.4f} det_f1={m_full.get('det_f1', float('nan')):.4f} "
                f"ari={m_full.get('ari', float('nan')):.4f} nmi={m_full.get('nmi', float('nan')):.4f} "
                f"t3={m_full.get('mean_top3_cluster_coverage', float('nan')):.4f} "
                f"t10={m_full.get('mean_top10_cluster_coverage', float('nan')):.4f} "
                f"pur={m_full.get('purity', float('nan')):.4f} pair_f1={m_full.get('pairwise_f1', float('nan')):.4f}",
                flush=True,
            )
        if m_orig:
            orig_s3_rows.append({"fold": fold_idx, "test_cases": "|".join(splits["test"]), **m_orig})

    def _save_and_agg(rows: list[dict], prefix: str) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        df.to_csv(out_root / f"{prefix}_raw.csv", index=False)
        num = df.select_dtypes("number").drop(columns=["fold"], errors="ignore")
        agg = pd.DataFrame({"mean": num.mean(), "std": num.std()}).round(4)
        agg.to_csv(out_root / f"{prefix}_agg.csv")
        return agg

    if full_rows:
        agg_full = _save_and_agg(full_rows, "kfold")
        agg_orig_s3 = _save_and_agg(orig_s3_rows, "kfold_v2s1_origs3") if orig_s3_rows else None

        base_raw_path = root / "outputs/cv_9fold_seed17_gpu/kfold_raw.csv"
        agg_base = None
        if base_raw_path.exists():
            bdf = pd.read_csv(base_raw_path)
            bnum = bdf.select_dtypes("number").drop(columns=["fold"], errors="ignore")
            agg_base = pd.DataFrame({"mean": bnum.mean(), "std": bnum.std()}).round(4)

        print(f"\n=== 9-FOLD CV COMPLETE ({time.time() - t_total:.0f}s total) ===")
        compare_cols = [
            "det_auroc",
            "det_ap",
            "det_f1",
            "det_precision",
            "det_recall",
            "pairwise_precision",
            "pairwise_recall",
            "pairwise_f1",
            "bcubed_f1",
            "ari",
            "nmi",
            "purity",
            "mean_top3_cluster_coverage",
            "mean_top5_cluster_coverage",
            "mean_top10_cluster_coverage",
            "near_full_recovery_rate_at_95_5",
            "near_full_recovery_rate_at_95_10",
            "mean_fragmentation_index",
        ]
        header = f"{'Metric':34s} | {'Official Baseline (9f)':22s} | {'v2 S1 + Orig S3 (9f)':22s} | {'Full MixGuard-v2 (9f)':22s}"
        print(header)
        print("-" * len(header))
        for col in compare_cols:
            def _fmt(a):
                if a is None or col not in a.index:
                    return "N/A".center(22)
                return f"{a.loc[col, 'mean']:.4f} ± {a.loc[col, 'std']:.4f}".center(22)
            print(f"{col:34s} | {_fmt(agg_base)} | {_fmt(agg_orig_s3)} | {_fmt(agg_full)}")


if __name__ == "__main__":
    raise SystemExit(main())
