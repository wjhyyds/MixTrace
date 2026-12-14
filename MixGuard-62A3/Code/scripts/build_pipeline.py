"""Method-agnostic: turn ANY embedding + predictions CSV into mixerguard's 4-artifact pool format.

Supports two modes:
  (A) Legacy v9 layout:   --v9-run-dir outputs/gnn_v9_s17
  (B) Generic:            --emb-csv <path> --pred-csv <path> --method-tag <name>

Generic mode lets v1_fixed, v8, v9-alpha=0, ML-LR, DenseFlow-adapted, etc. all go through
the same pipeline by supplying their (embedding, predictions_all_splits) CSV pair.

For each split (train/val/test), emits:
  suspicious_pool_predictions_{split}.csv
  suspicious_pool_clusters_{split}.csv
  suspicious_pool_relation_candidates_{split}.csv
  suspicious_pool_relation_edges_{split}.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixguard.data.loaders import (  # noqa: E402
    build_detection_modeling_table,
    default_detection_input_paths,
)
from mixguard.clustering.strong_tie import cluster_suspicious_pool_grouped_path  # noqa: E402
from mixguard.data.sample_id import attach_tri_task_sample_ids  # noqa: E402


EMB_PREFIX = "seq_"


# ---------------- Fast kNN + CC pool build (default path) ----------------

def fast_cluster_and_relations(
    split_df: pd.DataFrame,
    *,
    emb_cols,
    k: int,
    tau: float,
    mutual_knn: bool = True,
    strong_embed_threshold: float = 0.95,
) -> dict:
    """sklearn NearestNeighbors(brute, cosine) + optional mutual-kNN + CC.

    Produces the same artifact shapes as ``cluster_suspicious_pool_grouped_path``
    but ~10x faster for N ~ 20k because we avoid allocating a full NxN matrix.
    Structure/time similarities are zeroed out (we only score on embeddings).
    """
    from sklearn.neighbors import NearestNeighbors
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(split_df)
    sample_ids = split_df["sample_id"].astype(str).to_numpy()
    case_names = split_df["case_name"].astype(str).to_numpy()
    role_types = split_df["role_type"].astype(str).to_numpy() if "role_type" in split_df.columns else np.array([""] * n)
    seed_times = pd.to_numeric(split_df.get("seed_time", pd.Series([np.nan] * n)), errors="coerce").to_numpy() if "seed_time" in split_df.columns else np.full(n, np.nan)

    emb = split_df[emb_cols].to_numpy(dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_n = emb / norms

    t0 = time.time()
    eff_k = min(k + 1, n)
    nn_model = NearestNeighbors(n_neighbors=eff_k, metric="cosine", algorithm="brute", n_jobs=-1)
    nn_model.fit(emb_n)
    dist, idx = nn_model.kneighbors(emb_n)
    sim = 1.0 - dist
    # Drop self (column 0)
    idx = idx[:, 1:].astype(np.int64)
    sim = sim[:, 1:].astype(np.float32)
    t_knn = time.time() - t0
    print(f"  kNN: n={n} k={idx.shape[1]} in {t_knn:.1f}s")

    # Mutual-kNN mask: for each (i, j) in i's top-k, require i in j's top-k too.
    if mutual_knn:
        neighbor_sets = [set(row.tolist()) for row in idx]
        mutual_mask = np.zeros(idx.shape, dtype=bool)
        for i in range(n):
            row_i = idx[i]
            for j_pos, j in enumerate(row_i):
                if i in neighbor_sets[j]:
                    mutual_mask[i, j_pos] = True
    else:
        mutual_mask = np.ones(idx.shape, dtype=bool)

    # Two separate masks:
    #   keep_mask: mutual + sim >= tau  → clustering (CC-forming) edges
    #   cand_mask: all top-k pairs (kept or not)  → merge-scorer candidates (includes weaker + cross-cluster)
    tau_mask = sim >= tau
    keep_mask = mutual_mask & tau_mask

    # Collect candidate edges (all top-k pairs, i<j) with sim + cluster-edge flag
    cand_i_list, cand_j_list, cand_sim_list, cand_kept_list = [], [], [], []
    for i in range(n):
        row_i = idx[i]
        row_sim = sim[i]
        row_keep = keep_mask[i]
        for j_pos in range(row_i.size):
            j = int(row_i[j_pos])
            if i >= j:
                continue
            cand_i_list.append(i)
            cand_j_list.append(j)
            cand_sim_list.append(float(row_sim[j_pos]))
            cand_kept_list.append(bool(row_keep[j_pos]))

    cand_i = np.asarray(cand_i_list, dtype=np.int64)
    cand_j = np.asarray(cand_j_list, dtype=np.int64)
    cand_sim = np.asarray(cand_sim_list, dtype=np.float32)
    cand_kept = np.asarray(cand_kept_list, dtype=bool)
    n_candidates = len(cand_sim)

    # Clustering uses only kept edges
    rows_i = cand_i[cand_kept]
    cols_j = cand_j[cand_kept]
    sims = cand_sim[cand_kept]
    n_edges = len(sims)

    # Connected components over the undirected graph
    if n_edges == 0:
        labels = np.arange(n, dtype=np.int64)
        n_components = n
    else:
        all_i = np.concatenate([rows_i, cols_j])
        all_j = np.concatenate([cols_j, rows_i])
        adj = csr_matrix((np.ones(2 * n_edges, dtype=np.float32), (all_i, all_j)), shape=(n, n))
        n_components, labels = connected_components(adj, directed=False)

    cluster_sizes = pd.Series(labels).value_counts().to_dict()
    clusters_df = pd.DataFrame({
        "case_name": case_names,
        "sample_id": sample_ids,
        "cluster_id": labels.astype(int),
        "cluster_size": [int(cluster_sizes[l]) for l in labels],
        "is_noise": [False] * n,
    })

    # Candidates = all i<j top-k pairs, with kept_edge=True only for clustering-contributing ones.
    if n_candidates == 0:
        empty_cols = [
            "left_sample_id", "right_sample_id", "left_case_name", "right_case_name",
            "left_role_type", "right_role_type", "left_seed_time", "right_seed_time",
            "embed_similarity", "structure_exact_similarity", "structure_topology_similarity",
            "structure_service_similarity", "structure_path_similarity", "structure_rarity_similarity",
            "structure_similarity", "time_similarity", "relation_score",
            "gate_pass", "gate_reason", "benign_penalty", "kept_edge", "edge_type",
        ]
        cand_df = pd.DataFrame({c: [] for c in empty_cols})
        edges_df = cand_df
    else:
        zeros_c = np.zeros(n_candidates, dtype=np.float32)
        cand_df = pd.DataFrame({
            "left_sample_id": sample_ids[cand_i],
            "right_sample_id": sample_ids[cand_j],
            "left_case_name": case_names[cand_i],
            "right_case_name": case_names[cand_j],
            "left_role_type": role_types[cand_i],
            "right_role_type": role_types[cand_j],
            "left_seed_time": seed_times[cand_i],
            "right_seed_time": seed_times[cand_j],
            "embed_similarity": cand_sim,
            "structure_exact_similarity": zeros_c,
            "structure_topology_similarity": zeros_c,
            "structure_service_similarity": zeros_c,
            "structure_path_similarity": zeros_c,
            "structure_rarity_similarity": zeros_c,
            "structure_similarity": zeros_c,
            "time_similarity": zeros_c,
            "relation_score": cand_sim,
            "gate_pass": np.ones(n_candidates, dtype=bool),
            "gate_reason": [""] * n_candidates,
            "benign_penalty": zeros_c,
            "kept_edge": cand_kept,
            "edge_type": np.where(cand_sim >= strong_embed_threshold, "strong", "bridge"),
        })
        # edges_df = only kept edges (what formed clusters)
        edges_df = cand_df[cand_df["kept_edge"]].reset_index(drop=True)

    metrics = {
        "sample_count": int(n),
        "cluster_count": int(n_components),
        "edge_count": int(n_edges),
        "candidate_count": int(n_candidates),
        "knn_seconds": float(t_knn),
    }
    return {
        "assignments": clusters_df,
        "relation_edges": edges_df,
        "relation_candidates": cand_df,
        "metrics": metrics,
    }


def load_v9_run(run_dir: Path, *, split_mode: str, emb_kind: str = "proj") -> dict:
    """Back-compat: load v9-style (legacy layout) files from a run dir."""
    emb_path = run_dir / f"path_embeddings__gnn_v9_{emb_kind}__{split_mode}.csv"
    all_preds_path = run_dir / f"predictions_all_splits__gnn_v9__{split_mode}.csv"
    test_preds_path = run_dir / f"test_predictions__gnn_v9__{split_mode}.csv"
    if not emb_path.exists():
        raise FileNotFoundError(emb_path)
    emb_df = pd.read_csv(emb_path)
    emb_cols = [c for c in emb_df.columns if c.startswith(EMB_PREFIX)]
    if all_preds_path.exists():
        pred_df = pd.read_csv(all_preds_path)
        pred_source = "all_splits"
    elif test_preds_path.exists():
        pred_df = pd.read_csv(test_preds_path)
        pred_df["split"] = "test"
        pred_source = "test_only"
    else:
        raise FileNotFoundError(f"neither {all_preds_path} nor {test_preds_path} found")
    return {
        "emb_df": emb_df,
        "pred_df": pred_df,
        "emb_cols": emb_cols,
        "run_dir": run_dir,
        "pred_source": pred_source,
    }


def load_generic_run(*, emb_csv: Path, pred_csv: Path | None) -> dict:
    """Method-agnostic: accept any embedding CSV + any predictions CSV.

    emb_csv must have: sample_id, split, case_name, label, seq_0..seq_{d-1}
    pred_csv must have: sample_id, split, pred_proba (and ideally case_name, label)
    If pred_csv is missing or missing a split, detection_score will NaN for those rows.
    """
    if not emb_csv.exists():
        raise FileNotFoundError(emb_csv)
    emb_df = pd.read_csv(emb_csv)
    emb_cols = [c for c in emb_df.columns if c.startswith(EMB_PREFIX)]
    if not emb_cols:
        raise ValueError(f"No seq_* columns in {emb_csv}")
    if pred_csv is not None and pred_csv.exists():
        pred_df = pd.read_csv(pred_csv)
        if "split" not in pred_df.columns:
            pred_df["split"] = "test"
        pred_source = "supplied"
    else:
        pred_df = pd.DataFrame({"sample_id": [], "split": [], "pred_proba": []})
        pred_source = "missing"
    return {
        "emb_df": emb_df,
        "pred_df": pred_df,
        "emb_cols": emb_cols,
        "run_dir": emb_csv.parent,
        "pred_source": pred_source,
    }


def build_prediction_lookup(pool_df: pd.DataFrame, emb_cols) -> dict:
    """Map sample_id → {detection_score, embedding (np.ndarray)}."""
    lookup = {}
    emb = pool_df[emb_cols].to_numpy(dtype=np.float32)
    for i, sid in enumerate(pool_df["sample_id"].astype(str)):
        lookup[sid] = {
            "detection_score": float(pool_df.iloc[i].get("detection_score", 0.0) or 0.0),
            "embedding": emb[i].astype(np.float32),
        }
    return lookup


def main():
    ap = argparse.ArgumentParser()
    # Input mode: either (legacy) v9 run dir OR (generic) emb + pred CSVs
    ap.add_argument("--v9-run-dir", default=None, help="Legacy mode: e.g. outputs/gnn_v9_s17")
    ap.add_argument("--emb-csv", default=None,
                    help="Generic mode: path to any embedding CSV with seq_* columns")
    ap.add_argument("--pred-csv", default=None,
                    help="Generic mode: path to any predictions CSV with sample_id/split/pred_proba. "
                         "Optional; if missing, detection_score falls back to label (deprecated, warns).")
    ap.add_argument("--method-tag", default="gnn_v9",
                    help="Short name to prefix output artifact naming conflicts. Ignored in legacy v9 mode.")
    ap.add_argument("--split-mode", default="case_holdout", choices=["case_holdout", "per_case_ratio"])
    ap.add_argument("--emb-kind", default="proj", choices=["proj", "fused"])
    ap.add_argument("--output-dir", required=True, help="Where suspicious_pool_*_{split}.csv land")
    # Core clustering knobs (relaxed for v9's tight embedding space)
    ap.add_argument("--relation-neighbor-topk", type=int, default=50)
    ap.add_argument("--relation-score-threshold", type=float, default=0.50)
    ap.add_argument("--relation-embed-weight", type=float, default=1.0)
    ap.add_argument("--relation-structure-weight", type=float, default=0.0)
    ap.add_argument("--relation-time-weight", type=float, default=0.0)
    ap.add_argument("--relation-mutual-knn", action="store_true",
                    help="Only keep edges where both endpoints see each other in their topk.")
    # Filter: keep only positives (label=1) + top-K benigns by detection_score.
    ap.add_argument("--max-benigns-per-split", type=int, default=0,
                    help="0 = keep ALL benigns; else keep top-K by detection_score")
    # Fast path using sklearn brute kNN (skips grouped_path's full NxN matrix).
    ap.add_argument("--fast", action="store_true", default=True,
                    help="Use fast sklearn kNN pool build (default). "
                         "Pass --no-fast to use the legacy grouped_path path.")
    ap.add_argument("--no-fast", dest="fast", action="store_false")
    ap.add_argument("--strong-embed-threshold", type=float, default=0.95,
                    help="Edges with embed_sim >= this get edge_type='strong', else 'bridge'.")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.v9_run_dir and not args.emb_csv:
        run = load_v9_run(Path(args.v9_run_dir), split_mode=args.split_mode, emb_kind=args.emb_kind)
    elif args.emb_csv:
        run = load_generic_run(
            emb_csv=Path(args.emb_csv),
            pred_csv=Path(args.pred_csv) if args.pred_csv else None,
        )
    else:
        raise ValueError("Must specify either --v9-run-dir (legacy) or --emb-csv (generic)")

    emb_df = run["emb_df"]
    emb_cols = run["emb_cols"]
    pred_df = run["pred_df"]

    print(f"method_tag={args.method_tag}  pred_source={run['pred_source']}")
    print(f"Loaded {len(emb_df)} rows of embeddings (dim={len(emb_cols)})")
    print(f"Loaded {len(pred_df)} prediction rows")

    print("Building modeling table for metadata + structure columns...")
    modeling_df = build_detection_modeling_table(**default_detection_input_paths())
    modeling_df = attach_tri_task_sample_ids(modeling_df)

    # Merge embeddings + metadata on sample_id (cast as str)
    emb_df = emb_df.copy()
    emb_df["sample_id"] = emb_df["sample_id"].astype(str)
    modeling_df = modeling_df.copy()
    modeling_df["sample_id"] = modeling_df["sample_id"].astype(str)

    merged = emb_df.merge(
        modeling_df.drop(columns=[c for c in ["role_type", "case_name", "label"] if c in modeling_df.columns]),
        on="sample_id",
        how="left",
    )
    print(f"After merging metadata: {len(merged)} rows")
    missing = merged["chain"].isna().sum() if "chain" in merged.columns else -1
    print(f"  missing chain: {missing}")

    # Attach detection_score from per-split predictions file (key by sample_id+split to avoid collisions).
    pred_df = pred_df.copy()
    pred_df["sample_id"] = pred_df["sample_id"].astype(str)
    pred_df["split"] = pred_df.get("split", pd.Series(["test"] * len(pred_df))).astype(str)
    pred_key = pred_df["sample_id"] + "::" + pred_df["split"]
    pred_map = dict(zip(pred_key, pred_df["pred_proba"].astype(float)))
    merged["detection_score"] = [
        float(pred_map.get(f"{sid}::{sp}", float("nan")))
        for sid, sp in zip(merged["sample_id"].astype(str), merged["split"].astype(str))
    ]
    n_missing = int(merged["detection_score"].isna().sum())
    if n_missing > 0:
        if run["pred_source"] == "test_only":
            # Legacy behavior: fall back to label proxy ONLY if we never had train/val predictions.
            missing_mask = merged["detection_score"].isna()
            merged.loc[missing_mask, "detection_score"] = merged.loc[missing_mask, "label"].astype(float)
            print(f"WARNING: {n_missing} samples had no pred_proba; fell back to label proxy "
                  f"(source={run['pred_source']}). Re-run v9 to produce predictions_all_splits file.")
        else:
            raise ValueError(f"{n_missing} samples have no pred_proba in per-split predictions file")
    else:
        print(f"All detection_scores loaded from pred_source={run['pred_source']}")

    print(f"detection_score summary: "
          f"mean={merged['detection_score'].mean():.3f}  "
          f"by split mean: {merged.groupby('split')['detection_score'].mean().to_dict()}")

    split_summary = {}
    for split_name in ("train", "val", "test"):
        split_df = merged[merged["split"] == split_name].copy().reset_index(drop=True)
        if split_df.empty:
            print(f"[{split_name}] empty; skipping")
            continue

        # Optional benign subsampling to keep runs tractable
        if args.max_benigns_per_split > 0:
            positives = split_df[split_df["label"] == 1]
            benigns = split_df[split_df["label"] == 0]
            if len(benigns) > args.max_benigns_per_split:
                benigns = benigns.sort_values("detection_score", ascending=False).head(args.max_benigns_per_split)
            split_df = pd.concat([positives, benigns], ignore_index=True)

        print(f"[{split_name}] pool size={len(split_df)}  pos={int((split_df.label==1).sum())}")

        t0 = time.time()
        if args.fast:
            result = fast_cluster_and_relations(
                split_df,
                emb_cols=emb_cols,
                k=int(args.relation_neighbor_topk),
                tau=float(args.relation_score_threshold),
                mutual_knn=bool(args.relation_mutual_knn),
                strong_embed_threshold=float(args.strong_embed_threshold),
            )
        else:
            prediction_lookup = build_prediction_lookup(split_df, emb_cols)
            result = cluster_suspicious_pool_grouped_path(
                split_df,
                prediction_lookup=prediction_lookup,
                clustering_feature_mode="embedding",
                clustering_structure_weight=0.0,
                relation_neighbor_topk=int(args.relation_neighbor_topk),
                relation_score_threshold=float(args.relation_score_threshold),
                relation_embed_weight=float(args.relation_embed_weight),
                relation_structure_weight=float(args.relation_structure_weight),
                relation_time_weight=float(args.relation_time_weight),
                relation_mutual_knn=bool(args.relation_mutual_knn),
            )
        print(f"  pool build ({'fast' if args.fast else 'grouped_path'}) took {time.time()-t0:.1f}s")

        # Write the 4 artifacts
        pred_cols_to_keep = [
            "sample_id", "case_name", "role_type", "label", "detection_score",
            "seed_time", "seed_value", "chain", "asset_symbol", "pool_label",
        ]
        # Include structure columns for cluster signatures
        sig_cols_present = [c for c in [
            "addr_mix_tx_share", "addr_bridge_fractional_share", "addr_swap_fractional_share",
            "addr_split_fractional_share", "addr_aggregate_fractional_share",
            "flow_bridge_fractional_share", "flow_swap_fractional_share",
            "flow_split_fractional_share", "flow_aggregate_fractional_share",
            "flow_max_hop", "flow_tx_hash_count", "flow_path_duration_hours", "flow_avg_tx_per_hour",
        ] if c in split_df.columns]
        pred_out_df = split_df[[c for c in (pred_cols_to_keep + sig_cols_present) if c in split_df.columns]].copy()
        pred_out_df.to_csv(out_dir / f"suspicious_pool_predictions_{split_name}.csv", index=False, encoding="utf-8-sig")

        clusters_df = result["assignments"].copy()
        # Make sure we have sample_id, cluster_id, is_noise, case_name
        if "sample_id" not in clusters_df.columns and "sample_id_column" in clusters_df.columns:
            clusters_df.rename(columns={"sample_id_column": "sample_id"}, inplace=True)
        if "case_name" not in clusters_df.columns:
            clusters_df = clusters_df.merge(
                split_df[["sample_id", "case_name"]], on="sample_id", how="left",
            )
        if "is_noise" not in clusters_df.columns:
            clusters_df["is_noise"] = False
        clusters_df.to_csv(out_dir / f"suspicious_pool_clusters_{split_name}.csv", index=False, encoding="utf-8-sig")

        result.get("relation_edges", pd.DataFrame()).to_csv(
            out_dir / f"suspicious_pool_relation_edges_{split_name}.csv", index=False, encoding="utf-8-sig")
        result.get("relation_candidates", pd.DataFrame()).to_csv(
            out_dir / f"suspicious_pool_relation_candidates_{split_name}.csv", index=False, encoding="utf-8-sig")

        metrics = result.get("metrics", {})
        print(f"  clusters={metrics.get('cluster_count')}  "
              f"relation_edges={len(result.get('relation_edges', pd.DataFrame()))}  "
              f"relation_candidates={len(result.get('relation_candidates', pd.DataFrame()))}")
        split_summary[split_name] = {
            "pool_size": int(len(split_df)),
            "positive_count": int((split_df.label == 1).sum()),
            "cluster_count": int(metrics.get("cluster_count", 0)),
            "relation_edges": int(len(result.get("relation_edges", pd.DataFrame()))),
            "relation_candidates": int(len(result.get("relation_candidates", pd.DataFrame()))),
            "metrics": {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in metrics.items()},
        }

    (out_dir / "build_summary.json").write_text(json.dumps({
        "method_tag": args.method_tag,
        "v9_run_dir": str(args.v9_run_dir) if args.v9_run_dir else None,
        "emb_csv": str(args.emb_csv) if args.emb_csv else None,
        "pred_csv": str(args.pred_csv) if args.pred_csv else None,
        "pred_source": run["pred_source"],
        "split_mode": args.split_mode,
        "emb_kind": args.emb_kind,
        "relation_neighbor_topk": args.relation_neighbor_topk,
        "relation_score_threshold": args.relation_score_threshold,
        "relation_embed_weight": args.relation_embed_weight,
        "relation_structure_weight": args.relation_structure_weight,
        "relation_time_weight": args.relation_time_weight,
        "per_split": split_summary,
    }, indent=2, default=str))
    print(f"\nSaved artifacts to {out_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
