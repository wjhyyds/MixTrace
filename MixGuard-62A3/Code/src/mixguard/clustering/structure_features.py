from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np
import pandas as pd


EXACT_MATCH_COLUMNS = ("chain", "role_type", "pool_label", "asset_symbol")

TOPOLOGY_COLUMNS = (
    "addr_counterparty_diversity",
    "addr_fan_in_addr_count",
    "addr_fan_out_addr_count",
    "addr_tx_hash_count",
    "addr_in_tx_hash_count",
    "addr_out_tx_hash_count",
    "flow_max_hop",
    "flow_fan_in_addr_count",
    "flow_fan_out_addr_count",
    "flow_max_local_fan_in_addr_count",
    "flow_max_local_fan_out_addr_count",
    "flow_tx_hash_count",
)

SERVICE_PATTERN_COLUMNS = (
    "addr_tornado_cash_fractional_share",
    "addr_railgun_fractional_share",
    "addr_bridge_fractional_share",
    "addr_swap_fractional_share",
    "addr_split_fractional_share",
    "addr_aggregate_fractional_share",
    "addr_direct_transfer_fractional_share",
    "flow_bridge_fractional_share",
    "flow_swap_fractional_share",
    "flow_split_fractional_share",
    "flow_aggregate_fractional_share",
    "flow_direct_transfer_fractional_share",
)

PATH_EVIDENCE_NUMERIC_COLUMNS = (
    "upstream_branch_count",
    "upstream_branch_usd_coverage_ratio",
    "upstream_branch_top1_value_share",
    "upstream_branch_top3_value_share",
    "upstream_branch_hhi",
    "upstream_branch_entropy",
    "core_branch_count_80",
    "tail_branch_value_share",
    "core_branch_count",
    "core_branch_value_share",
    "core_branch_mean_max_hop",
    "core_branch_mean_prep_days",
    "core_branch_any_swap_share",
    "core_branch_any_split_share",
    "core_branch_any_aggregate_share",
    "core_branch_any_bridge_share",
    "core_branch_any_direct_transfer_share",
    "near_swap_fractional_share",
    "near_split_fractional_share",
    "near_aggregate_fractional_share",
    "near_bridge_fractional_share",
    "near_direct_transfer_fractional_share",
    "far_swap_fractional_share",
    "far_split_fractional_share",
    "far_aggregate_fractional_share",
    "far_bridge_fractional_share",
    "far_direct_transfer_fractional_share",
    "prep_duration_days",
    "address_loop_flag",
    "token_loop_flag",
    "loop_flag",
    "first_hop_delay_hours",
    "cooldown_flag",
    "downstream_duration_days",
    "dispersion_entropy",
    "hop1_normalized_entropy",
    "reaggregation_tx_share",
    "reaggregation_value_share",
    "near_swap_tx_share",
    "near_split_tx_share",
    "near_aggregate_tx_share",
    "near_bridge_tx_share",
    "near_defi_protocol_tx_share",
    "all_swap_tx_share",
    "all_split_tx_share",
    "all_aggregate_tx_share",
    "all_bridge_tx_share",
    "all_defi_protocol_tx_share",
    "terminal_exchange_share",
    "terminal_bridge_share",
    "terminal_defi_protocol_share",
    "terminal_eoa_share",
)

PATH_EVIDENCE_CATEGORICAL_COLUMNS = (
    "terminal_category_top",
    "pool_denomination_parsed",
)

SERVICE_SIGNATURE_GROUPS: Dict[str, Sequence[str]] = {
    "tornado": ("addr_tornado_cash_fractional_share",),
    "railgun": ("addr_railgun_fractional_share",),
    "bridge": ("addr_bridge_fractional_share", "flow_bridge_fractional_share"),
    "swap": ("addr_swap_fractional_share", "flow_swap_fractional_share"),
    "split": ("addr_split_fractional_share", "flow_split_fractional_share"),
    "aggregate": ("addr_aggregate_fractional_share", "flow_aggregate_fractional_share"),
    "direct_transfer": ("addr_direct_transfer_fractional_share", "flow_direct_transfer_fractional_share"),
}


def _normalized_string(value: object) -> str:
    return str(value or "").strip().lower()


def _group_similarity(
    raw_structure: np.ndarray,
    standardized_structure: np.ndarray,
    left_index: int,
    right_index: int,
    column_indices: Sequence[int],
) -> float:
    if standardized_structure.size == 0 or not column_indices:
        return 0.0
    group = np.asarray(column_indices, dtype=np.int32)
    if raw_structure.size:
        valid_mask = np.isfinite(raw_structure[left_index, group]) & np.isfinite(raw_structure[right_index, group])
        if not np.any(valid_mask):
            return 0.0
        group = group[valid_mask]
    distance = float(np.mean(np.abs(standardized_structure[left_index, group] - standardized_structure[right_index, group])))
    return float(1.0 / (1.0 + distance))


def _role_aware_weights(role_left: str, role_right: str) -> Dict[str, float]:
    if role_left == "withdrawal" and role_right == "withdrawal":
        return {"exact": 0.10, "topology": 0.35, "service": 0.15, "path": 0.25, "rarity": 0.15}
    if role_left == "deposit" and role_right == "deposit":
        return {"exact": 0.15, "topology": 0.15, "service": 0.25, "path": 0.20, "rarity": 0.25}
    return {"exact": 0.15, "topology": 0.30, "service": 0.25, "path": 0.15, "rarity": 0.15}


def _dominant_service_signature(
    row: pd.Series,
    *,
    available_service_signature_columns: Mapping[str, Sequence[str]],
) -> str:
    best_label = ""
    best_score = float("-inf")
    for label, columns in available_service_signature_columns.items():
        values = [float(pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]) for column in columns if column in row.index]
        if not values:
            continue
        score = float(np.mean(values))
        if score > best_score:
            best_score = score
            best_label = label
    return best_label


def build_structure_similarity_context(
    suspicious_df: pd.DataFrame,
    *,
    raw_structure: np.ndarray,
    standardized_structure: np.ndarray,
    structure_columns: Sequence[str],
) -> Dict[str, object]:
    column_to_index = {str(column): idx for idx, column in enumerate(structure_columns)}
    topology_indices = [column_to_index[column] for column in TOPOLOGY_COLUMNS if column in column_to_index]
    service_indices = [column_to_index[column] for column in SERVICE_PATTERN_COLUMNS if column in column_to_index]
    path_indices = [column_to_index[column] for column in PATH_EVIDENCE_NUMERIC_COLUMNS if column in column_to_index]
    available_signature_columns = {
        label: tuple(column for column in columns if column in suspicious_df.columns)
        for label, columns in SERVICE_SIGNATURE_GROUPS.items()
    }
    service_signatures = [
        _dominant_service_signature(suspicious_df.iloc[index], available_service_signature_columns=available_signature_columns)
        for index in range(len(suspicious_df))
    ]
    tokens_per_row: List[set[str]] = []
    token_frequencies: Dict[str, int] = {}
    for index in range(len(suspicious_df)):
        row = suspicious_df.iloc[index]
        tokens = {
            f"pool::{_normalized_string(row.get('pool_label'))}",
            f"asset::{_normalized_string(row.get('asset_symbol'))}",
            f"role::{_normalized_string(row.get('role_type'))}",
            f"chain::{_normalized_string(row.get('chain'))}",
        }
        signature = service_signatures[index]
        if signature:
            tokens.add(f"service_sig::{signature}")
        tokens = {token for token in tokens if not token.endswith("::")}
        tokens_per_row.append(tokens)
        for token in tokens:
            token_frequencies[token] = token_frequencies.get(token, 0) + 1
    total_rows = max(len(suspicious_df), 1)
    rarity_lookup = {
        token: float(math.log((total_rows + 1.0) / (frequency + 1.0)) + 1.0)
        for token, frequency in token_frequencies.items()
    }
    max_rarity = max(rarity_lookup.values(), default=1.0)
    return {
        "raw_structure": raw_structure,
        "standardized_structure": standardized_structure,
        "topology_indices": topology_indices,
        "service_indices": service_indices,
        "path_indices": path_indices,
        "service_signatures": service_signatures,
        "tokens_per_row": tokens_per_row,
        "rarity_lookup": rarity_lookup,
        "max_rarity": float(max_rarity),
    }


def compute_pairwise_structure_similarity_bundle(
    suspicious_df: pd.DataFrame,
    *,
    left_index: int,
    right_index: int,
    context: Mapping[str, object],
    structure_mode: str,
    exact_weight: float,
    topology_weight: float,
    service_weight: float,
    path_weight: float,
    rarity_weight: float,
    actor_address_bonus: float,
    role_aware: bool,
) -> Dict[str, float]:
    row_left = suspicious_df.iloc[left_index]
    row_right = suspicious_df.iloc[right_index]
    resolved_mode = str(structure_mode or "legacy").strip().lower()
    raw_structure = np.asarray(context.get("raw_structure", np.zeros((len(suspicious_df), 0), dtype=np.float32)))
    standardized_structure = np.asarray(context.get("standardized_structure", np.zeros((len(suspicious_df), 0), dtype=np.float32)))

    exact_matches = []
    for column in EXACT_MATCH_COLUMNS:
        if column not in suspicious_df.columns:
            continue
        left_value = _normalized_string(row_left.get(column))
        right_value = _normalized_string(row_right.get(column))
        if not left_value or not right_value:
            continue
        exact_matches.append(1.0 if left_value == right_value else 0.0)
    exact_score = float(np.mean(exact_matches)) if exact_matches else 0.0

    actor_match = (
        "actor_address" in suspicious_df.columns
        and _normalized_string(row_left.get("actor_address"))
        and _normalized_string(row_left.get("actor_address")) == _normalized_string(row_right.get("actor_address"))
    )
    if actor_match:
        exact_score = min(1.0, exact_score + max(0.0, float(actor_address_bonus)))

    if resolved_mode == "legacy":
        numeric_indices = list(range(standardized_structure.shape[1]))
        numeric_score = _group_similarity(raw_structure, standardized_structure, left_index, right_index, numeric_indices)
        final_score = float(0.5 * exact_score + 0.5 * numeric_score)
        return {
            "exact": exact_score,
            "topology": numeric_score,
            "service": 0.0,
            "path": 0.0,
            "rarity": 0.0,
            "final": final_score,
        }

    topology_score = _group_similarity(
        raw_structure,
        standardized_structure,
        left_index,
        right_index,
        context.get("topology_indices", []),
    )
    service_score = _group_similarity(
        raw_structure,
        standardized_structure,
        left_index,
        right_index,
        context.get("service_indices", []),
    )
    path_score = _group_similarity(
        raw_structure,
        standardized_structure,
        left_index,
        right_index,
        context.get("path_indices", []),
    )
    for column in PATH_EVIDENCE_CATEGORICAL_COLUMNS:
        if column not in suspicious_df.columns:
            continue
        left_value = _normalized_string(row_left.get(column))
        right_value = _normalized_string(row_right.get(column))
        if left_value and right_value and left_value == right_value:
            path_score = min(1.0, path_score + 0.10)

    rarity_score = 0.0
    if resolved_mode in {"grouped_rarity", "grouped_path_rarity"}:
        left_tokens = set(context.get("tokens_per_row", [set()])[left_index])
        right_tokens = set(context.get("tokens_per_row", [set()])[right_index])
        shared_tokens = left_tokens & right_tokens
        if shared_tokens:
            rarity_lookup = context.get("rarity_lookup", {})
            max_rarity = max(float(context.get("max_rarity", 1.0)), 1e-6)
            rarity_score = float(
                np.mean(
                    [float(rarity_lookup.get(token, 0.0)) / max_rarity for token in sorted(shared_tokens)]
                )
            )

    if bool(role_aware):
        weights = _role_aware_weights(
            _normalized_string(row_left.get("role_type")),
            _normalized_string(row_right.get("role_type")),
        )
    else:
        weights = {
            "exact": max(0.0, float(exact_weight)),
            "topology": max(0.0, float(topology_weight)),
            "service": max(0.0, float(service_weight)),
            "path": max(0.0, float(path_weight)),
            "rarity": max(0.0, float(rarity_weight)),
        }

    if resolved_mode in {"grouped", "grouped_rarity"}:
        weights = {
            "exact": weights["exact"],
            "topology": weights["topology"],
            "service": weights["service"],
            "path": 0.0,
            "rarity": weights["rarity"] if resolved_mode == "grouped_rarity" else 0.0,
        }
    elif resolved_mode in {"grouped_path", "grouped_path_rarity"}:
        weights = {
            "exact": weights["exact"],
            "topology": weights["topology"],
            "service": weights["service"],
            "path": weights["path"],
            "rarity": weights["rarity"] if resolved_mode == "grouped_path_rarity" else 0.0,
        }
    else:
        weights = {
            "exact": weights["exact"],
            "topology": weights["topology"],
            "service": weights["service"],
            "path": 0.0,
            "rarity": 0.0,
        }

    weight_total = float(sum(weights.values()))
    if weight_total <= 0.0:
        final_score = 0.0
    else:
        final_score = float(
            (
                weights["exact"] * exact_score
                + weights["topology"] * topology_score
                + weights["service"] * service_score
                + weights["path"] * path_score
                + weights["rarity"] * rarity_score
            )
            / weight_total
        )
    return {
        "exact": float(exact_score),
        "topology": float(topology_score),
        "service": float(service_score),
        "path": float(path_score),
        "rarity": float(rarity_score),
        "final": float(final_score),
    }
