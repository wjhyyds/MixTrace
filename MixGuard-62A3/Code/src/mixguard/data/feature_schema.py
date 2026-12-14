from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import pandas as pd

from mixguard.data.feature_loaders import (
    ADDRESS_VIEW_FEATURE_COLUMNS,
    _ensure_columns,
    _feature_has_support_in_each_class,
    _normalize_lower,
    _normalize_portraits_df,
    _normalize_string,
)


UNIFIED_MODELING_METADATA_COLUMNS = [
    "label",
    "sample_type",
    "case_name",
    "role_type",
    "seed_hash",
    "actor_address",
    "seed_time",
    "seed_date",
    "asset_symbol",
    "seed_value",
    "chain",
    "pool_label",
    "actor_profile_missing",
    "eval_group",
]

UNIFIED_PORTRAIT_BASE_COLUMNS = [
    "role_withdrawal_flag",
    "actor_profile_missing",
]

EXCLUDED_DETECTION_FLOW_COLUMNS = {
    # High-risk protocol artifacts: both are derived from traced path depth
    # and can dominate detection in a way that is not robust for fair comparison.
    "flow_near_hop_boundary",
    "flow_max_hop",
}

SHARED_FLOW_MAPPINGS: List[Tuple[str, str, str]] = [
    ("upstream_tx_hash_count", "downstream_tx_hash_count", "flow_tx_hash_count"),
    ("upstream_path_duration_hours", "downstream_path_duration_hours", "flow_path_duration_hours"),
    ("upstream_avg_tx_per_hour", "downstream_avg_tx_per_hour", "flow_avg_tx_per_hour"),
    ("upstream_mean_inter_tx_gap_minutes", "downstream_mean_inter_tx_gap_minutes", "flow_mean_inter_tx_gap_minutes"),
    ("upstream_median_inter_tx_gap_minutes", "downstream_median_inter_tx_gap_minutes", "flow_median_inter_tx_gap_minutes"),
    ("upstream_p90_inter_tx_gap_minutes", "downstream_p90_inter_tx_gap_minutes", "flow_p90_inter_tx_gap_minutes"),
    ("upstream_fast_gap_share_10m", "downstream_fast_gap_share_10m", "flow_fast_gap_share_10m"),
    ("upstream_fast_gap_share_1h", "downstream_fast_gap_share_1h", "flow_fast_gap_share_1h"),
    ("upstream_max_hop", "downstream_max_hop", "flow_max_hop"),
    ("upstream_fan_in_addr_count", "downstream_fan_in_addr_count", "flow_fan_in_addr_count"),
    ("upstream_fan_in_tx_count", "downstream_fan_in_tx_count", "flow_fan_in_tx_count"),
    ("upstream_fan_out_addr_count", "downstream_fan_out_addr_count", "flow_fan_out_addr_count"),
    ("upstream_fan_out_tx_count", "downstream_fan_out_tx_count", "flow_fan_out_tx_count"),
    ("upstream_max_local_fan_in_addr_count", "downstream_max_local_fan_in_addr_count", "flow_max_local_fan_in_addr_count"),
    ("upstream_max_local_fan_in_tx_count", "downstream_max_local_fan_in_tx_count", "flow_max_local_fan_in_tx_count"),
    ("upstream_max_local_fan_out_addr_count", "downstream_max_local_fan_out_addr_count", "flow_max_local_fan_out_addr_count"),
    ("upstream_max_local_fan_out_tx_count", "downstream_max_local_fan_out_tx_count", "flow_max_local_fan_out_tx_count"),
    ("upstream_swap_fractional_share", "downstream_swap_fractional_share", "flow_swap_fractional_share"),
    ("upstream_split_fractional_share", "downstream_split_fractional_share", "flow_split_fractional_share"),
    ("upstream_aggregate_fractional_share", "downstream_aggregate_fractional_share", "flow_aggregate_fractional_share"),
    ("upstream_bridge_fractional_share", "downstream_bridge_fractional_share", "flow_bridge_fractional_share"),
    ("upstream_strict_loop_fractional_share", "downstream_strict_loop_fractional_share", "flow_strict_loop_fractional_share"),
    (
        "upstream_direct_transfer_fractional_share",
        "downstream_direct_transfer_fractional_share",
        "flow_direct_transfer_fractional_share",
    ),
    ("upstream_multi_label_tx_share", "downstream_multi_label_tx_share", "flow_multi_label_tx_share"),
    ("upstream_avg_label_count_per_tx", "downstream_avg_label_count_per_tx", "flow_avg_label_count_per_tx"),
    ("upstream_near_hop_boundary", "downstream_near_hop_boundary", "flow_near_hop_boundary"),
]

UNIFIED_PATH_EVIDENCE_COLUMNS: List[str] = [
    # Deposit / upstream path-shape evidence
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
    "pool_denomination_parsed",
    # Withdrawal / downstream path-shape evidence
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
    "terminal_category_top",
    "terminal_exchange_share",
    "terminal_bridge_share",
    "terminal_defi_protocol_share",
    "terminal_eoa_share",
]


def _normalize_seed_common(
    seed_df: pd.DataFrame,
    *,
    label: int,
    sample_type: str,
    role_type: str,
    hash_column: str,
    address_column: str,
    time_column: str,
    date_column: str,
    symbol_column: str,
    value_column: str,
) -> pd.DataFrame:
    out = seed_df.copy()
    required = [
        "case_name",
        "chain",
        "pool_label",
        hash_column,
        address_column,
        time_column,
        date_column,
        symbol_column,
        value_column,
    ]
    out = _ensure_columns(out, required)

    normalized = pd.DataFrame(
        {
            "label": int(label),
            "sample_type": str(sample_type),
            "case_name": out["case_name"].map(_normalize_string),
            "role_type": str(role_type),
            "seed_hash": out[hash_column].map(_normalize_lower),
            "actor_address": out[address_column].map(_normalize_lower),
            "seed_time": pd.to_numeric(out[time_column], errors="coerce"),
            "seed_date": out[date_column].map(_normalize_string),
            "asset_symbol": out[symbol_column].map(_normalize_string),
            "seed_value": pd.to_numeric(out[value_column], errors="coerce"),
            "chain": out["chain"].map(_normalize_lower),
            "pool_label": out["pool_label"].map(_normalize_string),
        }
    )
    normalized["eval_group"] = normalized.apply(
        lambda row: (
            f"case::{row['case_name']}"
            if int(label) == 1
            else f"address::{row['actor_address']}::{row['role_type']}"
        ),
        axis=1,
    )
    return normalized


def _normalize_deposit_seed_df(seed_df: pd.DataFrame, *, label: int, sample_type: str) -> pd.DataFrame:
    normalized = _normalize_seed_common(
        seed_df,
        label=label,
        sample_type=sample_type,
        role_type="deposit",
        hash_column="seed_deposit_hash",
        address_column="deposit_address",
        time_column="deposit_time",
        date_column="deposit_date",
        symbol_column="deposit_symbol",
        value_column="deposit_value",
    )
    for upstream_column, _, flow_column in SHARED_FLOW_MAPPINGS:
        normalized[flow_column] = pd.to_numeric(seed_df.get(upstream_column), errors="coerce")
    return normalized


def _normalize_withdrawal_seed_df(seed_df: pd.DataFrame, *, label: int, sample_type: str) -> pd.DataFrame:
    normalized = _normalize_seed_common(
        seed_df,
        label=label,
        sample_type=sample_type,
        role_type="withdrawal",
        hash_column="seed_withdrawal_hash",
        address_column="withdrawal_address",
        time_column="withdrawal_time",
        date_column="withdrawal_date",
        symbol_column="withdrawal_symbol",
        value_column="withdrawal_value",
    )
    for _, downstream_column, flow_column in SHARED_FLOW_MAPPINGS:
        normalized[flow_column] = pd.to_numeric(seed_df.get(downstream_column), errors="coerce")
    return normalized


def _build_portraits_table(
    *,
    laundering_portraits_df: pd.DataFrame,
    benign_portraits_df: pd.DataFrame,
) -> pd.DataFrame:
    portrait_columns = ["chain", "addr", *ADDRESS_VIEW_FEATURE_COLUMNS]
    portrait_frames = []
    for frame in (
        _normalize_portraits_df(laundering_portraits_df),
        _normalize_portraits_df(benign_portraits_df),
    ):
        compact = frame.dropna(axis=1, how="all")
        portrait_frames.append(compact)

    portraits = pd.concat(portrait_frames, ignore_index=True, sort=False).reindex(columns=portrait_columns)
    return portraits.drop_duplicates(subset=["chain", "addr"], keep="first").reset_index(drop=True)


def build_unified_seed_modeling_table(
    *,
    deposit_laundering_df: pd.DataFrame,
    deposit_benign_df: pd.DataFrame,
    withdrawal_laundering_df: pd.DataFrame,
    withdrawal_benign_df: pd.DataFrame,
    laundering_portraits_df: pd.DataFrame,
    benign_portraits_df: pd.DataFrame,
) -> pd.DataFrame:
    deposit_laundering = _normalize_deposit_seed_df(deposit_laundering_df, label=1, sample_type="laundering")
    deposit_benign = _normalize_deposit_seed_df(deposit_benign_df, label=0, sample_type="benign")
    withdrawal_laundering = _normalize_withdrawal_seed_df(withdrawal_laundering_df, label=1, sample_type="laundering")
    withdrawal_benign = _normalize_withdrawal_seed_df(withdrawal_benign_df, label=0, sample_type="benign")

    combined = pd.concat(
        [deposit_laundering, deposit_benign, withdrawal_laundering, withdrawal_benign],
        ignore_index=True,
        sort=False,
    )

    portraits = _build_portraits_table(
        laundering_portraits_df=laundering_portraits_df,
        benign_portraits_df=benign_portraits_df,
    )
    merged = combined.merge(
        portraits,
        how="left",
        left_on=["chain", "actor_address"],
        right_on=["chain", "addr"],
    )
    merged["actor_profile_missing"] = merged["addr"].isna().astype(int)
    merged["role_withdrawal_flag"] = merged["role_type"].eq("withdrawal").astype(int)
    merged = merged.drop(columns=["addr"], errors="ignore")

    ordered_columns: List[str] = []
    for column in UNIFIED_MODELING_METADATA_COLUMNS + UNIFIED_PORTRAIT_BASE_COLUMNS:
        if column in merged.columns and column not in ordered_columns:
            ordered_columns.append(column)
    for column in ADDRESS_VIEW_FEATURE_COLUMNS:
        if column in merged.columns and column not in ordered_columns:
            ordered_columns.append(column)
    for _, _, flow_column in SHARED_FLOW_MAPPINGS:
        if flow_column in merged.columns and flow_column not in ordered_columns:
            ordered_columns.append(flow_column)
    for column in UNIFIED_PATH_EVIDENCE_COLUMNS:
        if column in merged.columns and column not in ordered_columns:
            ordered_columns.append(column)

    merged = merged.reindex(columns=ordered_columns)
    return merged.sort_values(
        by=["label", "case_name", "role_type", "seed_hash"],
        ascending=[False, True, True, True],
        kind="stable",
    ).reset_index(drop=True)


def resolve_unified_view_columns(modeling_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    portrait_columns: List[str] = []
    for column in UNIFIED_PORTRAIT_BASE_COLUMNS:
        if column in modeling_df.columns and column not in portrait_columns:
            portrait_columns.append(column)

    for column in ADDRESS_VIEW_FEATURE_COLUMNS:
        if column not in modeling_df.columns:
            continue
        lower_column = column.lower()
        if "within_case" in lower_column:
            continue
        if not _feature_has_support_in_each_class(modeling_df, column):
            continue
        portrait_columns.append(column)

    shared_flow_columns: List[str] = []
    for _, _, flow_column in SHARED_FLOW_MAPPINGS:
        if flow_column not in modeling_df.columns:
            continue
        if flow_column in EXCLUDED_DETECTION_FLOW_COLUMNS:
            continue
        if not _feature_has_support_in_each_class(modeling_df, flow_column):
            continue
        shared_flow_columns.append(flow_column)

    return portrait_columns, shared_flow_columns


def unified_view_manifest(modeling_df: pd.DataFrame) -> Dict[str, List[str]]:
    portrait_columns, shared_flow_columns = resolve_unified_view_columns(modeling_df)
    return {
        "metadata": list(UNIFIED_MODELING_METADATA_COLUMNS),
        "portrait": portrait_columns,
        "shared_flow": shared_flow_columns,
    }
