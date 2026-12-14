"""Lightweight metric helpers used by cross_validate.py.

This file intentionally contains only dependency-light helpers required by the
clean MixGuard_2026 layout. It avoids importing the legacy `modeling` package.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    completeness_score,
    f1_score,
    fowlkes_mallows_score,
    precision_score,
    recall_score,
    roc_auc_score,
    v_measure_score,
)


def _valid_laundering_mask(case_names: np.ndarray) -> np.ndarray:
    return ~pd.Series(case_names).astype(str).str.contains("benign", case=False, na=False).to_numpy()


def pairwise_prf(cluster_ids: np.ndarray, case_names: np.ndarray) -> dict:
    mask = _valid_laundering_mask(case_names)
    c = cluster_ids[mask]
    k = case_names[mask]
    n = len(c)
    if n < 2:
        return {"pairwise_precision": float("nan"), "pairwise_recall": float("nan"), "pairwise_f1": float("nan")}
    same_c = c[:, None] == c[None, :]
    same_k = k[:, None] == k[None, :]
    triu = np.triu(np.ones((n, n), dtype=bool), k=1)
    sc = same_c & triu
    sk = same_k & triu
    tp = int((sc & sk).sum())
    fp = int((sc & ~sk).sum())
    fn = int((~sc & sk).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "pairwise_precision": float(precision),
        "pairwise_recall": float(recall),
        "pairwise_f1": float(f1),
        "pairwise_tp": tp,
        "pairwise_fp": fp,
        "pairwise_fn": fn,
    }


def bcubed_prf(cluster_ids: np.ndarray, case_names: np.ndarray) -> dict:
    mask = _valid_laundering_mask(case_names)
    c = cluster_ids[mask]
    k = case_names[mask]
    n = len(c)
    if n == 0:
        return {"bcubed_precision": float("nan"), "bcubed_recall": float("nan"), "bcubed_f1": float("nan")}
    same_c = c[:, None] == c[None, :]
    same_k = k[:, None] == k[None, :]
    both = same_c & same_k
    p_per = both.sum(axis=1) / np.clip(same_c.sum(axis=1), 1, None)
    r_per = both.sum(axis=1) / np.clip(same_k.sum(axis=1), 1, None)
    p = float(p_per.mean())
    r = float(r_per.mean())
    f1 = 2 * p * r / max(p + r, 1e-12)
    return {"bcubed_precision": p, "bcubed_recall": r, "bcubed_f1": float(f1)}


def clustering_derived_detection(cluster_ids: np.ndarray, labels: np.ndarray) -> dict:
    n = len(cluster_ids)
    if n == 0 or labels.sum() == 0 or labels.sum() == n:
        return {
            "det_auroc": float("nan"),
            "det_ap": float("nan"),
            "det_f1": float("nan"),
            "det_precision": float("nan"),
            "det_recall": float("nan"),
        }
    df = pd.DataFrame({"c": cluster_ids, "y": labels})
    cluster_laund_frac = df[df["c"] != -1].groupby("c")["y"].mean().to_dict()
    score = np.asarray(
        [cluster_laund_frac.get(int(c), 0.0) if int(c) != -1 else 0.0 for c in cluster_ids],
        dtype=float,
    )
    pred = (score >= 0.5).astype(int)
    return {
        "det_auroc": float(roc_auc_score(labels, score)),
        "det_ap": float(average_precision_score(labels, score)),
        "det_f1": float(f1_score(labels, pred, zero_division=0)),
        "det_precision": float(precision_score(labels, pred, zero_division=0)),
        "det_recall": float(recall_score(labels, pred, zero_division=0)),
    }


def extra_clustering_metrics(cluster_ids: np.ndarray, case_names: np.ndarray) -> dict:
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
