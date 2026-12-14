"""Classic clustering baselines for case-assembly evaluation.

Takes an embedding CSV (any method producing seq_* columns) and runs
  HDBSCAN / K-means / Agglomerative / Louvain
on each split, then reports the same metric suite used by the main
pipeline's ``evaluate_cluster_assignments``.

This replaces Stage 2 + Stage 3 entirely — there is no merge scorer.
Used to show whether our two-stage design adds value over one-shot
clustering on the same representation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixguard.clustering.pair_features import evaluate_cluster_assignments  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

EMB_PREFIX = "seq_"


def _valid_laundering_mask(case_names: np.ndarray) -> np.ndarray:
    """Match evaluate_cluster_assignments' exclusion of benign-substring cases."""
    return ~pd.Series(case_names).astype(str).str.contains("benign", case=False, na=False).to_numpy()


def pairwise_prf(cluster_ids: np.ndarray, case_names: np.ndarray) -> dict:
    """Pairwise F1 over all sample pairs within laundering subset.

    Predicted: same_cluster(i,j); GT: same_case(i,j). Returns {precision, recall, f1}.
    Mirrors merge_scorer F1 semantically but at sample-pair (not cluster-pair) level.
    """
    mask = _valid_laundering_mask(case_names)
    c = cluster_ids[mask]
    k = case_names[mask]
    n = len(c)
    if n < 2:
        return {"pairwise_precision": float("nan"), "pairwise_recall": float("nan"), "pairwise_f1": float("nan")}
    # Same-cluster matrix: c[:,None] == c[None,:], ignore diagonal and lower triangle
    same_c = (c[:, None] == c[None, :])
    same_k = (k[:, None] == k[None, :])
    triu = np.triu(np.ones((n, n), dtype=bool), k=1)
    sc = same_c & triu
    sk = same_k & triu
    tp = int((sc & sk).sum())
    fp = int((sc & ~sk).sum())
    fn = int((~sc & sk).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"pairwise_precision": float(precision), "pairwise_recall": float(recall), "pairwise_f1": float(f1),
            "pairwise_tp": tp, "pairwise_fp": fp, "pairwise_fn": fn}


def bcubed_prf(cluster_ids: np.ndarray, case_names: np.ndarray) -> dict:
    """BCubed sample-level precision/recall/F1 on laundering subset."""
    mask = _valid_laundering_mask(case_names)
    c = cluster_ids[mask]
    k = case_names[mask]
    n = len(c)
    if n == 0:
        return {"bcubed_precision": float("nan"), "bcubed_recall": float("nan"), "bcubed_f1": float("nan")}
    same_c = (c[:, None] == c[None, :])
    same_k = (k[:, None] == k[None, :])
    both = same_c & same_k
    p_per = both.sum(axis=1) / np.clip(same_c.sum(axis=1), 1, None)
    r_per = both.sum(axis=1) / np.clip(same_k.sum(axis=1), 1, None)
    p = float(p_per.mean()); r = float(r_per.mean())
    f1 = 2 * p * r / max(p + r, 1e-12)
    return {"bcubed_precision": p, "bcubed_recall": r, "bcubed_f1": float(f1)}


def clustering_derived_detection(cluster_ids: np.ndarray, labels: np.ndarray) -> dict:
    """Convert clustering output into binary detection: if a cluster is majority-laundering,
    predict all its members as laundering. Uses ground-truth `labels` (0/1) for the
    majority-vote labeling (oracle cluster-labeling).

    Per-sample score = fraction of laundering (label=1) samples in its cluster (for AUROC).
    Per-sample pred  = 1 if its cluster has >=50% laundering samples.
    Noise cluster (-1) → treated as benign (score=0, pred=0).

    Returns detection AUROC / AP / F1 / precision / recall against ground-truth `labels`.
    """
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

    n = len(cluster_ids)
    if n == 0 or labels.sum() == 0 or labels.sum() == n:
        return {"det_auroc": float("nan"), "det_ap": float("nan"), "det_f1": float("nan"),
                "det_precision": float("nan"), "det_recall": float("nan")}

    df = pd.DataFrame({"c": cluster_ids, "y": labels})
    cluster_laund_frac = df[df["c"] != -1].groupby("c")["y"].mean().to_dict()
    score = np.asarray([cluster_laund_frac.get(int(c), 0.0) if int(c) != -1 else 0.0 for c in cluster_ids], dtype=float)
    pred = (score >= 0.5).astype(int)

    return {
        "det_auroc": float(roc_auc_score(labels, score)),
        "det_ap": float(average_precision_score(labels, score)),
        "det_f1": float(f1_score(labels, pred, zero_division=0)),
        "det_precision": float(precision_score(labels, pred, zero_division=0)),
        "det_recall": float(recall_score(labels, pred, zero_division=0)),
    }


def extra_clustering_metrics(
    cluster_ids: np.ndarray, case_names: np.ndarray,
) -> dict:
    """V-measure / completeness / Fowlkes-Mallows / Silhouette-free metrics on laundering subset."""
    from sklearn.metrics import (
        completeness_score, fowlkes_mallows_score, homogeneity_score, v_measure_score,
    )

    mask = _valid_laundering_mask(case_names)
    if mask.sum() < 2:
        return {}
    c = cluster_ids[mask]
    k = case_names[mask]
    if pd.Series(c).nunique() < 2 or pd.Series(k).nunique() < 2:
        return {"completeness": float("nan"), "v_measure": float("nan"), "fowlkes_mallows": float("nan")}
    return {
        "completeness": float(completeness_score(k, c)),
        "v_measure": float(v_measure_score(k, c)),
        "fowlkes_mallows": float(fowlkes_mallows_score(k, c)),
    }


def silhouette_on_embedding(emb: np.ndarray, cluster_ids: np.ndarray) -> float:
    """Silhouette score on the embedding. Uses cosine distance. Returns NaN if < 2 clusters."""
    from sklearn.metrics import silhouette_score
    uniq = pd.Series(cluster_ids).nunique()
    if uniq < 2 or uniq >= len(cluster_ids):
        return float("nan")
    try:
        return float(silhouette_score(emb, cluster_ids, metric="cosine", sample_size=min(2000, len(emb))))
    except Exception:
        return float("nan")


def clustering_derived_detection_by_score(
    cluster_ids: np.ndarray, labels: np.ndarray, detection_scores: np.ndarray,
) -> dict:
    """Score-based cluster labeling: cluster's mean detection_score is its "laundering-ness".
    Per-sample score = its cluster's mean detection_score. Per-sample pred = score >= 0.5.
    Uses ONLY detection_score (no ground truth for labeling).
    """
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

    n = len(cluster_ids)
    if n == 0 or labels.sum() == 0 or labels.sum() == n:
        return {"det_bystore_auroc": float("nan"), "det_byscore_ap": float("nan"),
                "det_byscore_f1": float("nan"), "det_byscore_precision": float("nan"),
                "det_byscore_recall": float("nan")}

    df = pd.DataFrame({"c": cluster_ids, "s": detection_scores})
    cluster_mean_score = df[df["c"] != -1].groupby("c")["s"].mean().to_dict()
    # For noise samples use their own raw detection_score (conservative)
    score = np.asarray([cluster_mean_score.get(int(c), float(s_raw)) if int(c) != -1 else float(s_raw)
                        for c, s_raw in zip(cluster_ids, detection_scores)], dtype=float)
    pred = (score >= 0.5).astype(int)

    return {
        "det_byscore_auroc": float(roc_auc_score(labels, score)),
        "det_byscore_ap": float(average_precision_score(labels, score)),
        "det_byscore_f1": float(f1_score(labels, pred, zero_division=0)),
        "det_byscore_precision": float(precision_score(labels, pred, zero_division=0)),
        "det_byscore_recall": float(recall_score(labels, pred, zero_division=0)),
    }


def pair_auroc(emb: np.ndarray, case_names: np.ndarray, *, rng: np.random.Generator,
               max_pos: int = 5000, max_neg: int = 5000) -> float:
    """Embedding-level pair AUROC: can cosine similarity separate same-case from different-case pairs?

    Random subsample of laundering pairs for scalability.
    """
    mask = _valid_laundering_mask(case_names)
    idx = np.where(mask)[0]
    if len(idx) < 4:
        return float("nan")
    emb_n = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6, None)
    # Generate positive pairs (same case) + negative pairs (different case)
    cases = case_names[idx]
    uniq, counts = np.unique(cases, return_counts=True)
    pos_pairs = []
    for c in uniq[counts >= 2]:
        members = idx[cases == c]
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pos_pairs.append((int(members[i]), int(members[j])))
    if not pos_pairs:
        return float("nan")
    pos_pairs = [pos_pairs[p] for p in rng.permutation(len(pos_pairs))[:max_pos]]
    neg_pairs = []
    tries = 0
    while len(neg_pairs) < min(max_neg, len(pos_pairs) * 2) and tries < len(pos_pairs) * 20:
        a, b = rng.choice(idx, size=2, replace=False)
        if case_names[a] != case_names[b]:
            neg_pairs.append((int(a), int(b)))
        tries += 1
    if len(pos_pairs) < 2 or len(neg_pairs) < 2:
        return float("nan")
    sims = []
    labels_arr = []
    for a, b in pos_pairs:
        sims.append(float(np.dot(emb_n[a], emb_n[b]))); labels_arr.append(1)
    for a, b in neg_pairs:
        sims.append(float(np.dot(emb_n[a], emb_n[b]))); labels_arr.append(0)
    return float(roc_auc_score(labels_arr, sims))


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def cluster_hdbscan(emb: np.ndarray, min_cluster_size: int = 5) -> np.ndarray:
    import hdbscan
    model = hdbscan.HDBSCAN(
        min_cluster_size=int(min_cluster_size),
        metric="euclidean",  # on L2-normalized vectors, euclidean ~ cosine
        cluster_selection_method="eom",
    )
    return model.fit_predict(emb).astype(int)


def cluster_kmeans(emb: np.ndarray, k: int, random_state: int = 42) -> np.ndarray:
    from sklearn.cluster import KMeans
    model = KMeans(n_clusters=int(k), n_init=10, random_state=int(random_state))
    return model.fit_predict(emb).astype(int)


def cluster_agglomerative(emb: np.ndarray, k: int) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering
    model = AgglomerativeClustering(n_clusters=int(k), metric="cosine", linkage="average")
    return model.fit_predict(emb).astype(int)


def cluster_louvain(emb: np.ndarray, k_neighbors: int = 20, random_state: int = 42) -> np.ndarray:
    import networkx as nx
    from networkx.algorithms.community import louvain_communities
    from sklearn.neighbors import NearestNeighbors

    n = emb.shape[0]
    nn = NearestNeighbors(n_neighbors=min(k_neighbors + 1, n), metric="cosine", algorithm="brute", n_jobs=-1).fit(emb)
    dist, idx = nn.kneighbors(emb)
    sim = 1.0 - dist
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for p in range(1, idx.shape[1]):
            j = int(idx[i, p])
            if i < j:
                G.add_edge(i, j, weight=max(float(sim[i, p]), 1e-6))
    communities = louvain_communities(G, weight="weight", seed=int(random_state))
    labels = np.full(n, -1, dtype=int)
    for c_id, nodes in enumerate(communities):
        for node in nodes:
            labels[node] = c_id
    return labels


def run_method(method: str, emb: np.ndarray, *, oracle_k: int, seed: int) -> tuple[np.ndarray, float]:
    t0 = time.time()
    if method == "hdbscan":
        labels = cluster_hdbscan(emb)
    elif method == "kmeans":
        labels = cluster_kmeans(emb, oracle_k, random_state=seed)
    elif method == "agglomerative":
        labels = cluster_agglomerative(emb, oracle_k)
    elif method == "louvain":
        labels = cluster_louvain(emb, random_state=seed)
    else:
        raise ValueError(f"unknown method: {method}")
    return labels, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-csv", required=True,
                    help="CSV with columns: sample_id, split, case_name, label, seq_0..seq_{d-1}")
    ap.add_argument("--method-tag", required=True,
                    help="Short name for the embedding source, e.g. v9_proj / v1_fixed / ml_raw")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--methods", default="hdbscan,kmeans,agglomerative,louvain")
    ap.add_argument("--splits", default="test")
    ap.add_argument("--seed", type=int, default=42,
                    help="random_state for K-means / Louvain")
    ap.add_argument("--benign-as-noise", action="store_true", default=True,
                    help="Treat benign samples' case_name as-is (e.g. 'benign_*'). evaluate_cluster_assignments ignores them via case-name substring.")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading embeddings from {args.emb_csv}...")
    emb_df = pd.read_csv(args.emb_csv)
    emb_cols = [c for c in emb_df.columns if c.startswith(EMB_PREFIX)]
    if not emb_cols:
        raise ValueError(f"No seq_* columns in {args.emb_csv}")
    print(f"  rows={len(emb_df)}  emb_dim={len(emb_cols)}  "
          f"split counts={emb_df['split'].value_counts().to_dict()}")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    all_rows = []
    for split_name in splits:
        s_df = emb_df[emb_df["split"] == split_name].copy().reset_index(drop=True)
        if s_df.empty:
            continue

        emb = s_df[emb_cols].to_numpy(dtype=np.float32)
        emb_n = _l2_normalize(emb)

        pred_df = s_df.loc[:, ["sample_id", "case_name"]].copy()
        pred_df["sample_id"] = pred_df["sample_id"].astype(str)

        k_true = int(s_df[~s_df["case_name"].astype(str).str.contains("benign", case=False, na=False)]["case_name"].nunique())
        case_names_arr = s_df["case_name"].astype(str).to_numpy()

        # Embedding-level pair AUROC (independent of clustering method)
        rng = np.random.default_rng(int(args.seed))
        emb_pair_auc = pair_auroc(emb_n, case_names_arr, rng=rng)
        print(f"\n=== split={split_name} n={len(s_df)} true laundering cases={k_true} "
              f"emb_pair_auroc={emb_pair_auc:.4f} ===")

        for method in methods:
            labels, elapsed = run_method(method, emb_n, oracle_k=max(k_true, 2), seed=args.seed)
            # Compose assignments_df
            assignments_df = pd.DataFrame({
                "sample_id": s_df["sample_id"].astype(str),
                "cluster_id": labels,
                "is_noise": (labels == -1),
                "case_name": s_df["case_name"].astype(str),
            })
            eval_out = evaluate_cluster_assignments(
                assignments_df, predictions_df=pred_df, cluster_column="cluster_id",
            )
            metrics = eval_out["metrics"]

            # Pair-level F1 (analog of merge_f1 at sample-pair level) and BCubed
            pair_metrics = pairwise_prf(labels, case_names_arr)
            bcubed_metrics = bcubed_prf(labels, case_names_arr)
            metrics.update(pair_metrics)
            metrics.update(bcubed_metrics)
            metrics["embedding_pair_auroc"] = emb_pair_auc
            # Clustering-derived detection metrics
            y_bin = s_df["label"].astype(int).to_numpy() if "label" in s_df.columns else None
            if y_bin is not None:
                det_metrics = clustering_derived_detection(labels, y_bin)
                metrics.update(det_metrics)

            # Extra clustering-comparison metrics: v-measure, completeness, FMI
            metrics.update(extra_clustering_metrics(labels, case_names_arr))
            # Silhouette on the embedding
            metrics["silhouette_cosine"] = silhouette_on_embedding(emb_n, labels)

            # Save
            method_out = out_dir / f"{args.method_tag}__{method}__{split_name}"
            method_out.mkdir(parents=True, exist_ok=True)
            assignments_df.to_csv(method_out / "clusters.csv", index=False)
            (method_out / "metrics.json").write_text(json.dumps({
                "method_tag": args.method_tag, "method": method, "split": split_name,
                "elapsed_seconds": float(elapsed),
                "n_samples": int(len(s_df)), "n_clusters_raw": int(pd.Series(labels).nunique()),
                "oracle_k": int(k_true),
                "metrics": metrics,
            }, indent=2, default=str))
            def _fmt(v):
                return f"{v:.4f}" if isinstance(v, (int, float)) and v == v else "  nan"
            print(f"  [{method:14s}] n_clusters={pd.Series(labels).nunique():4d}  "
                  f"det_F1={_fmt(metrics.get('det_f1'))} "
                  f"det_AUROC={_fmt(metrics.get('det_auroc'))} "
                  f"pairF1={_fmt(metrics.get('pairwise_f1'))} "
                  f"bcubedF1={_fmt(metrics.get('bcubed_f1'))} "
                  f"ari={_fmt(metrics.get('ari'))} "
                  f"top5={_fmt(metrics.get('mean_top5_cluster_coverage'))} "
                  f"purity={_fmt(metrics.get('purity'))} "
                  f"[{elapsed:.1f}s]")

            row = {
                "method_tag": args.method_tag, "method": method, "split": split_name,
                "seed": args.seed, "n_clusters": int(pd.Series(labels).nunique()),
                "oracle_k_used": int(k_true) if method in ("kmeans", "agglomerative") else None,
                "elapsed_seconds": float(elapsed),
            }
            row.update({k: v for k, v in metrics.items() if isinstance(v, (int, float)) or v is None})
            all_rows.append(row)

    if all_rows:
        pd.DataFrame(all_rows).to_csv(out_dir / f"summary__{args.method_tag}.csv", index=False)
        print(f"\nSaved per-method summary to {out_dir}/summary__{args.method_tag}.csv")


if __name__ == "__main__":
    raise SystemExit(main())
