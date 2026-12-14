from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
try:
    from scipy import sparse as scipy_sparse
    from scipy.sparse.csgraph import connected_components as scipy_connected_components
except ImportError:  # pragma: no cover
    scipy_sparse = None
    scipy_connected_components = None

from mixguard.eval.cluster_metrics import build_clustering_error_analysis_outputs
from mixguard.clustering.structure_features import (
    build_structure_similarity_context,
    compute_pairwise_structure_similarity_bundle,
)
from mixguard.eval.purity_utils import _cluster_purity_score, _global_cluster_assignments_from_labels


CLUSTERING_STRUCTURE_FEATURE_COLUMNS = [
    "role_withdrawal_flag",
    "is_deposit_addr",
    "is_withdrawal_addr",
    "deposit_mix_count",
    "withdrawal_mix_count",
    "addr_mix_count",
    "addr_reused_flag",
    "addr_freshness_days",
    "addr_lifespan_days",
    "addr_tx_hash_count",
    "addr_in_tx_hash_count",
    "addr_out_tx_hash_count",
    "addr_counterparty_diversity",
    "addr_fan_in_addr_count",
    "addr_fan_out_addr_count",
    "addr_mix_tx_share",
    "addr_deposit_tx_share",
    "addr_withdrawal_tx_share",
    "addr_fast_tx_share_10m",
    "addr_fast_tx_share_1h",
    "addr_swap_fractional_share",
    "addr_bridge_fractional_share",
    "addr_tornado_cash_fractional_share",
    "addr_railgun_fractional_share",
    "addr_split_fractional_share",
    "addr_aggregate_fractional_share",
    "addr_strict_loop_fractional_share",
    "addr_direct_transfer_fractional_share",
    "flow_tx_hash_count",
    "flow_path_duration_hours",
    "flow_avg_tx_per_hour",
    "flow_mean_inter_tx_gap_minutes",
    "flow_median_inter_tx_gap_minutes",
    "flow_p90_inter_tx_gap_minutes",
    "flow_fast_gap_share_10m",
    "flow_fast_gap_share_1h",
    "flow_max_hop",
    "flow_fan_in_addr_count",
    "flow_fan_in_tx_count",
    "flow_fan_out_addr_count",
    "flow_fan_out_tx_count",
    "flow_max_local_fan_in_addr_count",
    "flow_max_local_fan_in_tx_count",
    "flow_max_local_fan_out_addr_count",
    "flow_max_local_fan_out_tx_count",
    "flow_swap_fractional_share",
    "flow_split_fractional_share",
    "flow_aggregate_fractional_share",
    "flow_bridge_fractional_share",
    "flow_strict_loop_fractional_share",
    "flow_direct_transfer_fractional_share",
    "flow_multi_label_tx_share",
    "flow_avg_label_count_per_tx",
    "flow_near_hop_boundary",
]


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _safe_metric(metric_fn, y_true: np.ndarray, y_score: np.ndarray):
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return None
    return float(metric_fn(y_true, y_score))


def _standardize_feature_matrix(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.asarray(matrix, dtype=np.float32)
    array = np.asarray(matrix, dtype=np.float32)
    mean = np.nanmean(array, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    centered = np.nan_to_num(array - mean, nan=0.0, posinf=0.0, neginf=0.0)
    scale = np.nanstd(array, axis=0)
    scale = np.where(np.isfinite(scale) & (scale >= 1e-6), scale, 1.0).astype(np.float32)
    return (centered / scale).astype(np.float32)


def _build_clustering_feature_matrix(
    suspicious_df: pd.DataFrame,
    *,
    prediction_lookup,
    feature_mode: str,
    structure_weight: float,
) -> np.ndarray:
    embeddings = np.vstack(
        [np.asarray(prediction_lookup[str(sample_id)]["embedding"], dtype=np.float32) for sample_id in suspicious_df["sample_id"].astype(str).tolist()]
    ).astype(np.float32)
    resolved_mode = str(feature_mode or "embedding").strip().lower()
    if resolved_mode == "embedding":
        return embeddings
    available_columns = [column for column in CLUSTERING_STRUCTURE_FEATURE_COLUMNS if column in suspicious_df.columns]
    if not available_columns:
        return embeddings
    structure_frame = suspicious_df.loc[:, available_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    structure_matrix = _standardize_feature_matrix(structure_frame.to_numpy(dtype=np.float32))
    weighted_structure = structure_matrix * float(structure_weight)
    return np.concatenate([embeddings, weighted_structure], axis=1).astype(np.float32)


def _evaluate_cluster_assignments(
    suspicious_df: pd.DataFrame,
    *,
    predicted_labels: np.ndarray,
    case_column: str,
    sample_id_column: str,
) -> dict:
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, homogeneity_score, normalized_mutual_info_score

    assignments = _global_cluster_assignments_from_labels(
        laundering_df=suspicious_df,
        predicted_labels=predicted_labels,
        case_column=case_column,
        sample_id_column=sample_id_column,
    )
    true_labels = suspicious_df[case_column].astype(str).to_numpy()
    valid_mask = predicted_labels >= 0
    cluster_count = int(pd.Series(predicted_labels[predicted_labels >= 0]).nunique()) if np.any(predicted_labels >= 0) else 0
    metrics = {
        "sample_count": int(len(suspicious_df)),
        "cluster_count": cluster_count,
        "noise_count": int(np.sum(predicted_labels < 0)),
        "case_label_count": int(pd.Series(true_labels).nunique()),
        "purity": None,
        "homogeneity": None,
        "ari": None,
        "nmi": None,
        "ami": None,
    }
    if np.any(valid_mask):
        metrics["purity"] = float(_cluster_purity_score(true_labels[valid_mask], predicted_labels[valid_mask]))
        metrics["homogeneity"] = float(homogeneity_score(true_labels[valid_mask], predicted_labels[valid_mask]))
        if metrics["case_label_count"] >= 2 and cluster_count >= 2:
            metrics["ari"] = float(adjusted_rand_score(true_labels[valid_mask], predicted_labels[valid_mask]))
            metrics["nmi"] = float(normalized_mutual_info_score(true_labels[valid_mask], predicted_labels[valid_mask]))
            metrics["ami"] = float(adjusted_mutual_info_score(true_labels[valid_mask], predicted_labels[valid_mask]))
    assignments["is_noise"] = assignments["cluster_id"].astype(int) < 0
    return {"metrics": metrics, "assignments": assignments}


def _compute_pairwise_time_similarity(
    suspicious_df: pd.DataFrame,
    *,
    left_index: int,
    right_index: int,
    relation_time_mode: str,
    embed_similarity: float = 0.0,
    structure_similarity: float = 0.0,
    strong_edge_embed_threshold: float = 0.98,
    strong_edge_structure_threshold: float = 0.70,
    soft_time_floor: float = 0.30,
) -> float:
    if "seed_time" not in suspicious_df.columns:
        return 0.0
    left_time = pd.to_numeric(pd.Series([suspicious_df.iloc[left_index].get("seed_time")]), errors="coerce").iloc[0]
    right_time = pd.to_numeric(pd.Series([suspicious_df.iloc[right_index].get("seed_time")]), errors="coerce").iloc[0]
    if pd.isna(left_time) or pd.isna(right_time):
        return 0.0
    gap_hours = abs(float(left_time) - float(right_time)) / 3600.0
    base_score = float(1.0 / (1.0 + np.log1p(max(gap_hours, 0.0))))
    resolved_mode = str(relation_time_mode or "basic").strip().lower()
    if resolved_mode == "basic":
        return base_score

    left_role = str(suspicious_df.iloc[left_index].get("role_type", "") or "").strip().lower()
    right_role = str(suspicious_df.iloc[right_index].get("role_type", "") or "").strip().lower()
    strong_edge = (
        float(embed_similarity) >= float(strong_edge_embed_threshold)
        and float(structure_similarity) >= float(strong_edge_structure_threshold)
    )

    if resolved_mode == "constraint":
        if gap_hours <= 24:
            return 1.0
        if gap_hours <= 24 * 3:
            return 0.8
        if gap_hours <= 24 * 7:
            return 0.5
        if gap_hours <= 24 * 14:
            return 0.2
        return 0.0

    if resolved_mode == "role_aware_constraint":
        penalty_score = 1.0
        if gap_hours <= 24:
            penalty_score = 1.0
        elif gap_hours <= 24 * 3:
            penalty_score = 0.8
        elif gap_hours <= 24 * 7:
            penalty_score = 0.5
        elif gap_hours <= 24 * 14:
            penalty_score = 0.2
        else:
            penalty_score = 0.0

        if left_role and right_role and left_role == right_role:
            if gap_hours > 24 * 7:
                penalty_score = min(penalty_score, 0.5)
            return penalty_score

        if {left_role, right_role} == {"deposit", "withdrawal"}:
            deposit_time = float(left_time) if left_role == "deposit" else float(right_time)
            withdrawal_time = float(left_time) if left_role == "withdrawal" else float(right_time)
            if deposit_time <= withdrawal_time:
                if gap_hours <= 24 * 3:
                    return penalty_score
                if gap_hours <= 24 * 14:
                    return min(penalty_score, 0.5)
                return min(penalty_score, 0.2)
            return 0.0

        return min(penalty_score, 0.5)

    if resolved_mode == "role_aware_soft_constraint":
        penalty_score = 1.0
        if gap_hours <= 24:
            penalty_score = 1.0
        elif gap_hours <= 24 * 3:
            penalty_score = 0.8
        elif gap_hours <= 24 * 7:
            penalty_score = 0.5
        elif gap_hours <= 24 * 14:
            penalty_score = 0.2
        else:
            penalty_score = 0.0

        time_floor = max(0.0, min(1.0, float(soft_time_floor)))
        if left_role and right_role and left_role == right_role:
            if strong_edge:
                return max(penalty_score, time_floor)
            if gap_hours > 24 * 7:
                penalty_score = min(penalty_score, 0.5)
            return penalty_score

        if {left_role, right_role} == {"deposit", "withdrawal"}:
            deposit_time = float(left_time) if left_role == "deposit" else float(right_time)
            withdrawal_time = float(left_time) if left_role == "withdrawal" else float(right_time)
            if deposit_time <= withdrawal_time:
                if strong_edge:
                    if gap_hours <= 24 * 3:
                        return max(penalty_score, time_floor)
                    if gap_hours <= 24 * 14:
                        return max(min(penalty_score, 0.5), min(1.0, time_floor * 0.8))
                    return max(min(penalty_score, 0.2), min(1.0, time_floor * 0.5))
                if gap_hours <= 24 * 3:
                    return penalty_score
                if gap_hours <= 24 * 14:
                    return min(penalty_score, 0.5)
                return min(penalty_score, 0.2)
            return 0.0

        if strong_edge:
            return max(min(penalty_score, 0.5), min(1.0, time_floor * 0.75))
        return min(penalty_score, 0.5)

    if left_role and right_role and left_role == right_role:
        if gap_hours <= 24:
            return min(1.0, base_score + 0.20)
        if gap_hours <= 24 * 7:
            return min(1.0, base_score + 0.10)
        return base_score

    if {left_role, right_role} == {"deposit", "withdrawal"}:
        deposit_time = float(left_time) if left_role == "deposit" else float(right_time)
        withdrawal_time = float(left_time) if left_role == "withdrawal" else float(right_time)
        if deposit_time <= withdrawal_time:
            if gap_hours <= 24 * 3:
                return min(1.0, base_score + 0.25)
            if gap_hours <= 24 * 14:
                return min(1.0, base_score + 0.15)
            return min(1.0, base_score + 0.05)
        return max(0.0, base_score * 0.5)

    return base_score


def _evaluate_relation_edge_gate(
    *,
    left_role: str,
    right_role: str,
    embed_similarity: float,
    structure_similarity: float,
    min_structure_similarity: float,
    deposit_deposit_min_structure_similarity: float,
    high_embed_low_structure_block: bool,
    high_embed_threshold: float,
    high_embed_low_structure_max: float,
) -> tuple[bool, str]:
    if float(min_structure_similarity) > 0.0 and float(structure_similarity) < float(min_structure_similarity):
        return False, "min_structure_similarity"
    if (
        left_role == "deposit"
        and right_role == "deposit"
        and float(deposit_deposit_min_structure_similarity) > 0.0
        and float(structure_similarity) < float(deposit_deposit_min_structure_similarity)
    ):
        return False, "deposit_deposit_min_structure_similarity"
    if (
        bool(high_embed_low_structure_block)
        and float(embed_similarity) >= float(high_embed_threshold)
        and float(structure_similarity) < float(high_embed_low_structure_max)
    ):
        return False, "high_embed_low_structure_block"
    return True, ""


def _compute_relation_benign_penalty(
    *,
    left_role: str,
    right_role: str,
    embed_similarity: float,
    structure_similarity: float,
    benign_penalty_mode: str,
    benign_penalty_value: float,
    deposit_deposit_min_structure_similarity: float,
    high_embed_threshold: float,
) -> float:
    resolved_mode = str(benign_penalty_mode or "off").strip().lower()
    penalty_value = max(0.0, float(benign_penalty_value))
    if resolved_mode == "off" or penalty_value <= 0.0:
        return 0.0
    if resolved_mode == "deposit_strict" and left_role == "deposit" and right_role == "deposit":
        soft_structure_limit = max(float(deposit_deposit_min_structure_similarity) + 0.05, 0.75)
        if float(structure_similarity) < soft_structure_limit:
            penalty = penalty_value
            if float(embed_similarity) >= float(high_embed_threshold):
                penalty += 0.5 * penalty_value
            return float(penalty)
    return 0.0


def _build_topk_neighbor_lists(cosine: np.ndarray, topk: int) -> tuple[list[np.ndarray], list[set[int]]]:
    size = int(cosine.shape[0])
    candidate_count = min(size, max(2, int(topk) + 1))
    neighbor_lists: list[np.ndarray] = []
    neighbor_sets: list[set[int]] = []
    for index in range(size):
        row = cosine[index]
        if candidate_count >= size:
            candidate_indices = np.arange(size, dtype=np.int32)
        else:
            candidate_indices = np.argpartition(-row, candidate_count - 1)[:candidate_count].astype(np.int32)
        ordered = candidate_indices[np.lexsort((candidate_indices, -row[candidate_indices]))]
        ordered = ordered[ordered != index][: max(1, int(topk))]
        neighbor_lists.append(np.asarray(ordered, dtype=np.int32))
        neighbor_sets.append(set(int(item) for item in ordered.tolist()))
    return neighbor_lists, neighbor_sets


def cluster_suspicious_pool_grouped_path(
    suspicious_df: pd.DataFrame,
    *,
    prediction_lookup,
    case_column: str = "case_name",
    sample_id_column: str = "sample_id",
    clustering_feature_mode: str = "embedding",
    clustering_structure_weight: float = 1.0,
    relation_neighbor_topk: int = 30,
    relation_score_threshold: float = 0.75,
    relation_embed_weight: float = 0.5,
    relation_structure_weight: float = 0.3,
    relation_time_weight: float = 0.2,
    relation_structure_mode: str = "grouped_path",
    relation_structure_exact_weight: float = 0.25,
    relation_structure_topology_weight: float = 0.40,
    relation_structure_service_weight: float = 0.35,
    relation_structure_path_weight: float = 0.35,
    relation_structure_rarity_weight: float = 0.20,
    relation_structure_actor_address_bonus: float = 0.10,
    relation_structure_role_aware: bool = False,
    relation_strong_edge_embed_threshold: float = 0.98,
    relation_strong_edge_structure_threshold: float = 0.70,
    relation_soft_time_floor: float = 0.30,
    relation_time_mode: str = "role_aware_constraint",
    relation_min_structure_similarity: float = 0.0,
    relation_deposit_deposit_min_structure_similarity: float = 0.0,
    relation_mutual_knn: bool = False,
    relation_high_embed_low_structure_block: bool = False,
    relation_high_embed_threshold: float = 0.98,
    relation_high_embed_low_structure_max: float = 0.60,
    relation_benign_penalty_mode: str = "off",
    relation_benign_penalty_value: float = 0.0,
    relation_bridge_threshold: float = 0.0,
    relation_bridge_min_structure_similarity: float = 0.70,
    relation_bridge_require_time: bool = True,
) -> dict:
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, homogeneity_score, normalized_mutual_info_score

    if scipy_sparse is None or scipy_connected_components is None:
        raise RuntimeError("scipy sparse graph utilities are required for grouped_path clustering")
    suspicious = suspicious_df.copy().reset_index(drop=True)
    if suspicious.empty:
        return {"metrics": {"sample_count": 0, "cluster_count": 0}, "assignments": pd.DataFrame(), "relation_edges": pd.DataFrame(), "relation_candidates": pd.DataFrame()}
    suspicious[case_column] = suspicious.get(case_column, pd.Series("", index=suspicious.index)).astype(str).replace({"": "other"})

    embeddings = _build_clustering_feature_matrix(
        suspicious,
        prediction_lookup=prediction_lookup,
        feature_mode=str(clustering_feature_mode),
        structure_weight=float(clustering_structure_weight),
    )
    normalized = embeddings / np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), a_min=1e-6, a_max=None)
    cosine = np.matmul(normalized, normalized.T)
    np.fill_diagonal(cosine, -np.inf)

    structure_columns = [column for column in CLUSTERING_STRUCTURE_FEATURE_COLUMNS if column in suspicious.columns]
    standardized_structure = _standardize_feature_matrix(
        suspicious.loc[:, structure_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    ) if structure_columns else np.zeros((len(suspicious), 0), dtype=np.float32)
    raw_structure = suspicious.loc[:, structure_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32) if structure_columns else np.zeros((len(suspicious), 0), dtype=np.float32)
    structure_context = build_structure_similarity_context(
        suspicious,
        raw_structure=raw_structure,
        standardized_structure=standardized_structure,
        structure_columns=structure_columns,
    )

    edge_rows = []
    candidate_rows = []
    seen_pairs = set()
    row_indices = []
    col_indices = []
    edge_weights = []
    neighbor_lists, neighbor_sets = _build_topk_neighbor_lists(cosine, max(1, int(relation_neighbor_topk)))
    score_threshold = float(relation_score_threshold)
    weight_total = float(relation_embed_weight + relation_structure_weight + relation_time_weight)
    if weight_total <= 0:
        raise ValueError("relation weights must sum to a positive value")

    for left_index in range(len(suspicious)):
        for right_index in neighbor_lists[left_index]:
            pair = (left_index, int(right_index)) if left_index < int(right_index) else (int(right_index), left_index)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            left_role = str(suspicious.iloc[left_index].get("role_type", "") or "").strip().lower()
            right_role = str(suspicious.iloc[int(right_index)].get("role_type", "") or "").strip().lower()
            embed_similarity = float((cosine[left_index, right_index] + 1.0) / 2.0)
            structure_bundle = compute_pairwise_structure_similarity_bundle(
                suspicious,
                left_index=left_index,
                right_index=int(right_index),
                context=structure_context,
                structure_mode=str(relation_structure_mode),
                exact_weight=float(relation_structure_exact_weight),
                topology_weight=float(relation_structure_topology_weight),
                service_weight=float(relation_structure_service_weight),
                path_weight=float(relation_structure_path_weight),
                rarity_weight=float(relation_structure_rarity_weight),
                actor_address_bonus=float(relation_structure_actor_address_bonus),
                role_aware=bool(relation_structure_role_aware),
            )
            structure_similarity = float(structure_bundle["final"])
            time_similarity = _compute_pairwise_time_similarity(
                suspicious,
                left_index=left_index,
                right_index=int(right_index),
                relation_time_mode=str(relation_time_mode),
                embed_similarity=embed_similarity,
                structure_similarity=structure_similarity,
                strong_edge_embed_threshold=float(relation_strong_edge_embed_threshold),
                strong_edge_structure_threshold=float(relation_strong_edge_structure_threshold),
                soft_time_floor=float(relation_soft_time_floor),
            )

            if bool(relation_mutual_knn) and left_index not in neighbor_sets[int(right_index)]:
                gate_pass = False
                gate_reason = "mutual_knn"
            else:
                gate_pass, gate_reason = _evaluate_relation_edge_gate(
                    left_role=left_role,
                    right_role=right_role,
                    embed_similarity=embed_similarity,
                    structure_similarity=structure_similarity,
                    min_structure_similarity=float(relation_min_structure_similarity),
                    deposit_deposit_min_structure_similarity=float(relation_deposit_deposit_min_structure_similarity),
                    high_embed_low_structure_block=bool(relation_high_embed_low_structure_block),
                    high_embed_threshold=float(relation_high_embed_threshold),
                    high_embed_low_structure_max=float(relation_high_embed_low_structure_max),
                )

            if str(relation_time_mode or "basic").strip().lower() in {"constraint", "role_aware_constraint"}:
                base_relation = float(
                    (
                        relation_embed_weight * embed_similarity
                        + relation_structure_weight * structure_similarity
                    ) / max(relation_embed_weight + relation_structure_weight, 1e-6)
                )
                relation_score = max(0.0, float(base_relation - relation_time_weight * (1.0 - time_similarity)))
            else:
                relation_score = float(
                    (
                        relation_embed_weight * embed_similarity
                        + relation_structure_weight * structure_similarity
                        + relation_time_weight * time_similarity
                    ) / weight_total
                )

            benign_penalty = _compute_relation_benign_penalty(
                left_role=left_role,
                right_role=right_role,
                embed_similarity=embed_similarity,
                structure_similarity=structure_similarity,
                benign_penalty_mode=str(relation_benign_penalty_mode),
                benign_penalty_value=float(relation_benign_penalty_value),
                deposit_deposit_min_structure_similarity=float(relation_deposit_deposit_min_structure_similarity),
                high_embed_threshold=float(relation_high_embed_threshold),
            )
            relation_score = max(0.0, float(relation_score - benign_penalty))
            kept_edge = bool(gate_pass and relation_score >= score_threshold)
            edge_type = "strong" if kept_edge else ""
            if (
                not kept_edge
                and gate_pass
                and float(relation_bridge_threshold) > 0.0
                and relation_score >= float(relation_bridge_threshold)
                and structure_similarity >= float(relation_bridge_min_structure_similarity)
                and (not bool(relation_bridge_require_time) or float(time_similarity) > 0.0)
            ):
                kept_edge = True
                edge_type = "bridge"

            candidate_rows.append(
                {
                    "left_sample_id": suspicious.iloc[left_index][sample_id_column],
                    "right_sample_id": suspicious.iloc[int(right_index)][sample_id_column],
                    "left_case_name": suspicious.iloc[left_index][case_column],
                    "right_case_name": suspicious.iloc[int(right_index)][case_column],
                    "left_role_type": left_role,
                    "right_role_type": right_role,
                    "left_seed_time": suspicious.iloc[left_index].get("seed_time"),
                    "right_seed_time": suspicious.iloc[int(right_index)].get("seed_time"),
                    "embed_similarity": embed_similarity,
                    "structure_exact_similarity": float(structure_bundle["exact"]),
                    "structure_topology_similarity": float(structure_bundle["topology"]),
                    "structure_service_similarity": float(structure_bundle["service"]),
                    "structure_path_similarity": float(structure_bundle["path"]),
                    "structure_rarity_similarity": float(structure_bundle["rarity"]),
                    "structure_similarity": structure_similarity,
                    "time_similarity": time_similarity,
                    "relation_score": relation_score,
                    "gate_pass": bool(gate_pass),
                    "gate_reason": gate_reason if gate_reason else ("below_threshold" if not kept_edge else ""),
                    "benign_penalty": float(benign_penalty),
                    "kept_edge": kept_edge,
                    "edge_type": edge_type,
                }
            )

            if kept_edge:
                row_indices.extend([left_index, int(right_index)])
                col_indices.extend([int(right_index), left_index])
                edge_weights.extend([relation_score, relation_score])
                edge_rows.append(
                    {
                        "left_sample_id": suspicious.iloc[left_index][sample_id_column],
                        "right_sample_id": suspicious.iloc[int(right_index)][sample_id_column],
                        "embed_similarity": embed_similarity,
                        "structure_exact_similarity": float(structure_bundle["exact"]),
                        "structure_topology_similarity": float(structure_bundle["topology"]),
                        "structure_service_similarity": float(structure_bundle["service"]),
                        "structure_path_similarity": float(structure_bundle["path"]),
                        "structure_rarity_similarity": float(structure_bundle["rarity"]),
                        "structure_similarity": structure_similarity,
                        "time_similarity": time_similarity,
                        "relation_score": relation_score,
                        "gate_reason": gate_reason,
                        "benign_penalty": benign_penalty,
                        "left_case_name": suspicious.iloc[left_index][case_column],
                        "right_case_name": suspicious.iloc[int(right_index)][case_column],
                        "left_role_type": left_role,
                        "right_role_type": right_role,
                        "edge_type": edge_type,
                    }
                )

    if row_indices:
        adjacency = scipy_sparse.csr_matrix(
            (np.asarray(edge_weights, dtype=np.float32), (np.asarray(row_indices, dtype=np.int32), np.asarray(col_indices, dtype=np.int32))),
            shape=(len(suspicious), len(suspicious)),
        )
    else:
        adjacency = scipy_sparse.csr_matrix((len(suspicious), len(suspicious)), dtype=np.float32)

    component_count, labels = scipy_connected_components(adjacency, directed=False, connection="weak", return_labels=True)
    result = _evaluate_cluster_assignments(
        suspicious,
        predicted_labels=np.asarray(labels, dtype=int),
        case_column=case_column,
        sample_id_column=sample_id_column,
    )
    result["metrics"]["component_count"] = int(component_count)
    result["edge_count"] = int(len(edge_rows))
    result["relation_edges"] = pd.DataFrame(edge_rows)
    result["relation_candidates"] = pd.DataFrame(candidate_rows)
    result["merge_actions"] = pd.DataFrame()
    return result
