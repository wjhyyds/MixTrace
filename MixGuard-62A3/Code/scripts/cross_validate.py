"""9-fold case-level cross-validation for v9 + mixerguard pipeline.

Partitions all 27 laundering cases into 9 disjoint folds of 3 cases each.
For each fold:
  - test = fold's 3 cases
  - val = 4 cases from the next fold (rotating)
  - train = the remaining 20 cases

Runs (seed=17 fixed):
  1. Train v9 with custom case split
  2. Build mixerguard pipeline artifacts
  3. Run merge scorer
  4. Collect merged_metrics + pair metrics

Aggregates 9-fold mean ± std.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


# 27 cases organized by "component" (connected sets that share canonical txs and
# must stay in the same split). 24 solo + 1 triple = 25 components.
LINKED_TRIPLE = ["arthur0x", "mgnr", "poly_play"]
SOLO_CASES = sorted([
    "25aug", "adjacent", "alexlab", "bondly_finance", "bzx_hack", "coinmetro",
    "derbit", "fantom_foundation", "garden_finance", "harmony_bridge", "hector",
    "htx_heco", "hugh_karp", "jp_thor", "kucoin", "liquid_global", "maverick",
    "okx_dex", "ronin_bridge", "shibarium", "steadefi_coinshift", "valr_api",
    "wazirx", "zigcoin",
])
ALL_CASES = sorted(SOLO_CASES + LINKED_TRIPLE)
assert len(ALL_CASES) == 27, f"expected 27 cases, got {len(ALL_CASES)}"
assert len(SOLO_CASES) == 24, f"expected 24 solo cases, got {len(SOLO_CASES)}"


def build_fold_splits(fold_idx: int, val_size: int = 4) -> dict:
    """Component-aware 9-fold:
      Fold 0: test = LINKED_TRIPLE (3 linked cases)
      Fold 1..8: test = 3 solo cases (solo_cases[(i-1)*3 : i*3])
      Val: 4 solo cases from the remaining pool (never splits the triple).
      Train: rest (includes the triple whenever the triple isn't in test).
    """
    assert 0 <= fold_idx < 9
    if fold_idx == 0:
        test = list(LINKED_TRIPLE)
        remaining_solo = list(SOLO_CASES)
        val = remaining_solo[:val_size]
        train = [c for c in SOLO_CASES if c not in val]
    else:
        test = SOLO_CASES[(fold_idx - 1) * 3 : fold_idx * 3]
        remaining_solo = [c for c in SOLO_CASES if c not in test]
        # Pick val from remaining solo (avoid touching triple to keep it atomic)
        # Rotate val so different folds don't share the exact same val set
        val_start = (fold_idx - 1) * val_size % len(remaining_solo)
        val = [remaining_solo[(val_start + j) % len(remaining_solo)] for j in range(val_size)]
        train = [c for c in remaining_solo if c not in val] + list(LINKED_TRIPLE)
    assert len(train) + len(val) + len(test) == 27, f"fold {fold_idx}: size mismatch"
    assert set(train).isdisjoint(val) and set(train).isdisjoint(test) and set(val).isdisjoint(test)
    return {"train": train, "val": val, "test": test}


def run_cmd(cmd: list[str], *, log_path: Path, cwd: Path) -> int:
    with open(log_path, "w") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(cwd))
    return p.returncode


def collect_fold_metrics(artifact_dir: Path) -> dict:
    import sys as _sys; _sys.path.insert(0, str(ROOT / "scripts"))
    from run_classic_clustering import (
        clustering_derived_detection, pairwise_prf, bcubed_prf, extra_clustering_metrics,
    )

    merged_path = artifact_dir / "merge_eval" / "merged_clusters.csv"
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

    summ = artifact_dir / "merge_eval" / "merge_eval_summary.json"
    extra_from_summ = {}
    if summ.exists():
        s = json.loads(summ.read_text())
        m = s.get("merged_metrics", {})
        for k in ("ari", "nmi", "ami", "homogeneity",
                  "mean_top3_cluster_coverage", "mean_top5_cluster_coverage",
                  "mean_top10_cluster_coverage",
                  "near_full_recovery_rate_at_95_5", "near_full_recovery_rate_at_95_10",
                  "mean_fragmentation_index", "mean_major_case_share"):
            v = m.get(k)
            if isinstance(v, (int, float)):
                out_key = "purity" if k == "mean_major_case_share" else k
                extra_from_summ[out_key] = float(v)
        extra_from_summ["merge_f1"] = s.get("merge_test_metrics", {}).get("merge_f1")
        extra_from_summ["merge_roc_auc"] = s.get("merge_test_metrics", {}).get("merge_roc_auc")

    row = {}
    row.update({k: v for k, v in det.items() if isinstance(v, (int, float))})
    row.update({k: v for k, v in pair.items() if isinstance(v, (int, float))})
    row.update({k: v for k, v in bc.items() if isinstance(v, (int, float))})
    row.update({k: v for k, v in extra.items() if isinstance(v, (int, float))})
    row.update({k: v for k, v in extra_from_summ.items() if isinstance(v, (int, float))})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random-state", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--output-root", type=str, default="outputs/v9_kfold")
    ap.add_argument("--n-folds", type=int, default=9)
    ap.add_argument("--skip-training", action="store_true",
                    help="Assume trainings are done, just aggregate.")
    ap.add_argument("--supcon-mode", default="masked", choices=["masked", "standard"],
                    help="Forwarded to train.py; 'standard' is the Masked-SupCon ablation.")
    ap.add_argument("--disable-view", default=None, choices=["portrait", "flow", "graph"],
                    help="Forwarded as --disable-<view> to train.py, and triggers view-aware "
                         "pair-feature filtering at merge time (drop addr_*/flow_*/structure_*).")
    args = ap.parse_args()

    root = ROOT  # repo root for subprocess cwd
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    fold_rows = []
    for fold_idx in range(args.n_folds):
        splits = build_fold_splits(fold_idx)
        fold_dir = out_root / f"fold{fold_idx}"
        fold_dir.mkdir(exist_ok=True, parents=True)

        # Write split JSON
        split_json = fold_dir / "case_split.json"
        split_json.write_text(json.dumps(splits, indent=2))
        print(f"\n===== FOLD {fold_idx} =====")
        print(f"  test cases ({len(splits['test'])}): {splits['test']}")
        print(f"  val cases ({len(splits['val'])}): {splits['val']}")

        v9_run_dir = fold_dir / "gnn_v9"
        artifact_dir = fold_dir / "mixerguard"
        v9_run_dir.mkdir(exist_ok=True, parents=True)
        artifact_dir.mkdir(exist_ok=True, parents=True)

        fold_complete = (artifact_dir / "merge_eval" / "merge_eval_summary.json").exists()
        if fold_complete:
            print("  existing merge_eval found; skipping train/build/merge")
        elif not args.skip_training:
            t0 = time.time()
            print(f"  training v9 ...")
            train_cmd = [
                sys.executable, "scripts/train.py",
                "--random-state", str(args.random_state),
                "--epochs", str(args.epochs), "--patience", str(args.patience),
                "--num-workers", "4",
                "--output-dir", str(v9_run_dir),
                "--case-split-json", str(split_json),
                "--supcon-mode", args.supcon_mode,
            ]
            if args.disable_view:
                train_cmd.append(f"--disable-{args.disable_view}")
            rc = run_cmd(train_cmd, log_path=fold_dir / "train.log", cwd=root)
            print(f"  v9 train rc={rc} elapsed={time.time()-t0:.0f}s")
            if rc != 0:
                print(f"  ! train failed; see {fold_dir}/train.log")
                continue

            t0 = time.time()
            print(f"  building pipeline artifacts ...")
            rc = run_cmd([
                sys.executable, "scripts/build_pipeline.py",
                "--emb-csv", str(v9_run_dir / "path_embeddings__gnn_v9_proj__case_holdout.csv"),
                "--pred-csv", str(v9_run_dir / "predictions_all_splits__gnn_v9__case_holdout.csv"),
                "--method-tag", f"v9_fold{fold_idx}",
                "--output-dir", str(artifact_dir),
                "--relation-score-threshold", "0.90",
                "--relation-neighbor-topk", "20",
                "--relation-mutual-knn",
            ], log_path=fold_dir / "build.log", cwd=root)
            print(f"  build rc={rc} elapsed={time.time()-t0:.0f}s")
            if rc != 0:
                print(f"  ! build failed")
                continue

            t0 = time.time()
            print(f"  merge scorer ...")
            pairs_dir = artifact_dir / "pairs"
            pairs_dir.mkdir(exist_ok=True, parents=True)
            # View-aware pair-feature filter: drop pair features derived from the ablated view.
            view_to_drop = {"flow": "flow_", "portrait": "addr_", "graph": "structure_"}
            drop_prefix = view_to_drop.get(args.disable_view) if args.disable_view else None
            merge_snippet = (
                "import sys; sys.path.insert(0, 'src')\n"
                "from mixguard.clustering.pair_dataset import build_cluster_pair_dataset_bundle\n"
                "from mixguard.clustering.weak_tie import run_cluster_merge\n"
                "from mixguard.clustering.pair_features import default_merge_feature_columns\n"
                "import pandas as pd\n"
                f"d = '{artifact_dir}'\n"
                f"pd_ = '{pairs_dir}'\n"
                "build_cluster_pair_dataset_bundle(train_run_dir=d, val_run_dir=d, test_run_dir=d, output_dir=pd_)\n"
                "train_df = pd.read_csv(pd_ + '/cluster_merge_train_pairs.csv', encoding='utf-8-sig')\n"
                "feats = default_merge_feature_columns(train_df)\n"
            )
            if drop_prefix:
                merge_snippet += f"feats = [c for c in feats if not c.startswith({drop_prefix!r})]\n"
                merge_snippet += "print('  view-aware filter kept', len(feats), 'features')\n"
            merge_snippet += (
                "run_cluster_merge(dataset_dir=pd_, test_run_dir=d, output_dir=d+'/merge_eval',\n"
                "    test_split_name='test', backend='lightgbm', random_state=42, "
                "merge_threshold=0.75, feature_columns=feats)\n"
            )
            rc = run_cmd([sys.executable, "-c", merge_snippet],
                         log_path=fold_dir / "merge.log", cwd=root)
            print(f"  merge rc={rc} elapsed={time.time()-t0:.0f}s")

        # Collect metrics for this fold
        metrics = collect_fold_metrics(artifact_dir)
        if metrics:
            row = {"fold": fold_idx,
                   "test_cases": "|".join(splits["test"]),
                   **metrics}
            fold_rows.append(row)
            print(f"  fold {fold_idx} metrics: det_f1={metrics.get('det_f1'):.3f} "
                  f"ari={metrics.get('ari'):.3f} nfr10={metrics.get('near_full_recovery_rate_at_95_10'):.3f}")

    if fold_rows:
        df = pd.DataFrame(fold_rows)
        df.to_csv(out_root / "kfold_raw.csv", index=False)
        # Aggregate (exclude 'fold' and 'test_cases' from numeric mean)
        num = df.select_dtypes("number").drop(columns=["fold"], errors="ignore")
        agg = pd.DataFrame({"mean": num.mean(), "std": num.std()}).round(4)
        agg.to_csv(out_root / "kfold_agg.csv")
        print("\n=== 9-fold CV mean ± std ===")
        key_cols = ["det_auroc", "det_f1", "ari", "nmi", "purity",
                    "mean_top5_cluster_coverage", "mean_top10_cluster_coverage",
                    "near_full_recovery_rate_at_95_10",
                    "merge_f1", "pairwise_f1", "bcubed_f1"]
        for c in key_cols:
            if c in agg.index:
                m, s = agg.loc[c, "mean"], agg.loc[c, "std"]
                print(f"  {c:40s}  {m:.4f} ± {s:.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
