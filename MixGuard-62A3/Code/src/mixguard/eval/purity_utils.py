from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
try:
    from scipy import sparse as scipy_sparse
except ImportError:  # pragma: no cover - optional dependency
    scipy_sparse = None
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def _coerce_embedding_matrix(embeddings) -> np.ndarray:
    if scipy_sparse is not None and scipy_sparse.issparse(embeddings):
        matrix = embeddings.toarray()
    else:
        matrix = np.asarray(embeddings)
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("embeddings must be a 2D array")
    return matrix


def _cluster_single_case(case_embeddings: np.ndarray, k_max: int) -> np.ndarray:
    sample_count = int(case_embeddings.shape[0])
    if sample_count <= 1:
        return np.zeros(sample_count, dtype=int)
    if sample_count == 2:
        distance = float(np.linalg.norm(case_embeddings[0] - case_embeddings[1]))
        return np.asarray([0, 0], dtype=int) if distance <= 1.0 else np.asarray([0, 1], dtype=int)

    best_labels = np.zeros(sample_count, dtype=int)
    best_score = float("-inf")
    max_clusters = min(int(k_max), sample_count - 1)

    for n_clusters in range(2, max_clusters + 1):
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
        labels = model.fit_predict(case_embeddings)
        if len(set(labels.tolist())) < 2:
            continue
        score = float(silhouette_score(case_embeddings, labels))
        if score > best_score:
            best_score = score
            best_labels = labels.astype(int)

    return best_labels


def _cluster_globally(embeddings: np.ndarray, k_max: int) -> np.ndarray:
    sample_count = int(embeddings.shape[0])
    if sample_count <= 1:
        return np.zeros(sample_count, dtype=int)
    if sample_count == 2:
        distance = float(np.linalg.norm(embeddings[0] - embeddings[1]))
        return np.asarray([0, 0], dtype=int) if distance <= 1.0 else np.asarray([0, 1], dtype=int)

    best_labels = np.zeros(sample_count, dtype=int)
    best_score = float("-inf")
    max_clusters = min(int(k_max), sample_count - 1)

    for n_clusters in range(2, max_clusters + 1):
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
        labels = model.fit_predict(embeddings)
        if len(set(labels.tolist())) < 2:
            continue
        score = float(silhouette_score(embeddings, labels))
        if score > best_score:
            best_score = score
            best_labels = labels.astype(int)

    return best_labels


def _normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    matrix = _coerce_embedding_matrix(embeddings)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return matrix / norms


def _cluster_purity_score(true_labels: np.ndarray, predicted_labels: np.ndarray) -> float:
    if len(true_labels) == 0:
        return 0.0

    purity_sum = 0
    for cluster_id in pd.Series(predicted_labels).unique():
        cluster_mask = predicted_labels == cluster_id
        cluster_true_labels = true_labels[cluster_mask]
        if len(cluster_true_labels) == 0:
            continue
        _, counts = np.unique(cluster_true_labels, return_counts=True)
        purity_sum += int(counts.max())

    return float(purity_sum / len(true_labels))


def evaluate_case_retrieval_metrics(
    *,
    laundering_df: pd.DataFrame,
    embeddings: np.ndarray,
    case_column: str = "case_name",
    k_values: tuple[int, ...] = (1, 5, 10),
) -> dict:
    embedding_matrix = _coerce_embedding_matrix(embeddings)
    if len(laundering_df) != int(embedding_matrix.shape[0]):
        raise ValueError("laundering_df and embeddings must have the same length")

    indexed = laundering_df.reset_index(drop=True)
    labels = indexed[case_column].astype(str).to_numpy()
    sample_count = int(len(indexed))
    unique_case_count = int(pd.Series(labels).nunique()) if sample_count > 0 else 0
    ordered_k_values = tuple(sorted({int(k) for k in k_values if int(k) > 0}))
    metrics = {
        "sample_count": sample_count,
        "case_label_count": unique_case_count,
        "evaluable_query_count": 0,
        "map": None,
    }
    for k in ordered_k_values:
        metrics[f"precision_at_{k}"] = None
        metrics[f"hit_at_{k}"] = None
        metrics[f"recall_at_{k}"] = None

    if sample_count <= 1:
        return metrics

    normalized = _normalize_embeddings(embedding_matrix)
    similarities = np.matmul(normalized, normalized.T)
    np.fill_diagonal(similarities, -np.inf)

    precision_sums = {k: 0.0 for k in ordered_k_values}
    hit_sums = {k: 0.0 for k in ordered_k_values}
    recall_sums = {k: 0.0 for k in ordered_k_values}
    average_precisions: List[float] = []
    evaluable_count = 0

    for index in range(sample_count):
        relevant_mask = labels == labels[index]
        relevant_mask[index] = False
        relevant_total = int(np.sum(relevant_mask))
        if relevant_total <= 0:
            continue

        evaluable_count += 1
        ranked_indices = np.argsort(-similarities[index], kind="stable")
        relevant_ranked = relevant_mask[ranked_indices]
        cumulative_hits = np.cumsum(relevant_ranked.astype(np.int32))

        for k in ordered_k_values:
            effective_k = min(int(k), sample_count - 1)
            topk_relevant = int(np.sum(relevant_ranked[:effective_k]))
            precision_sums[k] += float(topk_relevant / effective_k)
            hit_sums[k] += float(topk_relevant > 0)
            recall_sums[k] += float(topk_relevant / relevant_total)

        relevant_positions = np.flatnonzero(relevant_ranked)
        if len(relevant_positions) == 0:
            continue
        precisions = [float(cumulative_hits[pos] / float(pos + 1)) for pos in relevant_positions.tolist()]
        average_precisions.append(float(np.sum(precisions) / relevant_total))

    metrics["evaluable_query_count"] = int(evaluable_count)
    if evaluable_count == 0:
        return metrics

    for k in ordered_k_values:
        metrics[f"precision_at_{k}"] = float(precision_sums[k] / evaluable_count)
        metrics[f"hit_at_{k}"] = float(hit_sums[k] / evaluable_count)
        metrics[f"recall_at_{k}"] = float(recall_sums[k] / evaluable_count)
    metrics["map"] = float(np.mean(average_precisions)) if average_precisions else 0.0
    return metrics


def cluster_embeddings_within_case(
    *,
    laundering_df: pd.DataFrame,
    embeddings: np.ndarray,
    case_column: str = "case_name",
    sample_id_column: str = "seed_deposit_hash",
    k_max: int = 6,
) -> pd.DataFrame:
    embedding_matrix = _coerce_embedding_matrix(embeddings)
    if len(laundering_df) != int(embedding_matrix.shape[0]):
        raise ValueError("laundering_df and embeddings must have the same length")

    rows: List[dict] = []
    indexed = laundering_df.reset_index(drop=True)

    for case_name, group in indexed.groupby(case_column, sort=True):
        indices = group.index.to_numpy()
        case_embeddings = embedding_matrix[indices]
        labels = _cluster_single_case(case_embeddings, k_max=k_max)
        cluster_sizes = pd.Series(labels).value_counts().to_dict()

        for offset, (_, row) in enumerate(group.iterrows()):
            cluster_id = int(labels[offset])
            rows.append(
                {
                    case_column: case_name,
                    sample_id_column: row[sample_id_column],
                    "cluster_id": cluster_id,
                    "cluster_size": int(cluster_sizes.get(cluster_id, 0)),
                }
            )

    return pd.DataFrame(rows).sort_values(
        by=[case_column, "cluster_id", sample_id_column],
        kind="stable",
    ).reset_index(drop=True)


def cluster_embeddings_globally(
    *,
    laundering_df: pd.DataFrame,
    embeddings: np.ndarray,
    case_column: str = "case_name",
    sample_id_column: str = "seed_deposit_hash",
    k_max: int = 12,
) -> pd.DataFrame:
    embedding_matrix = _coerce_embedding_matrix(embeddings)
    if len(laundering_df) != int(embedding_matrix.shape[0]):
        raise ValueError("laundering_df and embeddings must have the same length")

    indexed = laundering_df.reset_index(drop=True)
    labels = _cluster_globally(embedding_matrix, k_max=k_max)
    cluster_sizes = pd.Series(labels).value_counts().to_dict()

    rows: List[dict] = []
    for index, row in indexed.iterrows():
        cluster_id = int(labels[index])
        rows.append(
            {
                case_column: row[case_column],
                sample_id_column: row[sample_id_column],
                "cluster_id": cluster_id,
                "cluster_size": int(cluster_sizes.get(cluster_id, 0)),
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["cluster_id", case_column, sample_id_column],
        kind="stable",
    ).reset_index(drop=True)


def _global_cluster_assignments_from_labels(
    *,
    laundering_df: pd.DataFrame,
    predicted_labels: np.ndarray,
    case_column: str,
    sample_id_column: str,
) -> pd.DataFrame:
    indexed = laundering_df.reset_index(drop=True)
    cluster_sizes = pd.Series(predicted_labels).value_counts().to_dict()

    rows: List[dict] = []
    for index, row in indexed.iterrows():
        cluster_id = int(predicted_labels[index])
        rows.append(
            {
                case_column: row[case_column],
                sample_id_column: row[sample_id_column],
                "cluster_id": cluster_id,
                "cluster_size": int(cluster_sizes.get(cluster_id, 0)),
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["cluster_id", case_column, sample_id_column],
        kind="stable",
    ).reset_index(drop=True)


def evaluate_global_case_clustering(
    *,
    laundering_df: pd.DataFrame,
    embeddings: np.ndarray,
    case_column: str = "case_name",
    sample_id_column: str = "seed_deposit_hash",
    k_max: int = 12,
    retrieval_k_values: tuple[int, ...] = (1, 5, 10),
    retrieval_metrics: Optional[dict] = None,
) -> dict:
    indexed = laundering_df.reset_index(drop=True)
    true_labels = indexed[case_column].astype(str).to_numpy()
    embedding_matrix = _coerce_embedding_matrix(embeddings)
    predicted_labels = _cluster_globally(embedding_matrix, k_max=k_max)
    assignments = _global_cluster_assignments_from_labels(
        laundering_df=indexed,
        predicted_labels=predicted_labels,
        case_column=case_column,
        sample_id_column=sample_id_column,
    )

    metrics = {
        "sample_count": int(len(indexed)),
        "case_label_count": int(pd.Series(true_labels).nunique()),
        "cluster_count": int(assignments["cluster_id"].nunique()) if not assignments.empty else 0,
        "ari": None,
        "nmi": None,
        "ami": None,
        "purity": None,
        "homogeneity": None,
    }

    if len(indexed) > 0:
        metrics["purity"] = float(_cluster_purity_score(true_labels, predicted_labels))
        metrics["homogeneity"] = float(homogeneity_score(true_labels, predicted_labels))

    if len(indexed) >= 2 and metrics["case_label_count"] >= 2 and metrics["cluster_count"] >= 2:
        metrics["ari"] = float(adjusted_rand_score(true_labels, predicted_labels))
        metrics["nmi"] = float(normalized_mutual_info_score(true_labels, predicted_labels))
        metrics["ami"] = float(adjusted_mutual_info_score(true_labels, predicted_labels))

    resolved_retrieval_metrics = retrieval_metrics or evaluate_case_retrieval_metrics(
        laundering_df=indexed,
        embeddings=embedding_matrix,
        case_column=case_column,
        k_values=retrieval_k_values,
    )
    for key, value in resolved_retrieval_metrics.items():
        if key in {"sample_count", "case_label_count"}:
            continue
        metrics[key] = value

    return {
        "metrics": metrics,
        "assignments": assignments,
    }
