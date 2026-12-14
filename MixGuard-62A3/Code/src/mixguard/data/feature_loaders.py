from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import pandas as pd


MODELING_METADATA_COLUMNS = [
    "label",
    "sample_type",
    "case_name",
    "seed_deposit_hash",
    "deposit_address",
    "deposit_time",
    "deposit_date",
    "deposit_symbol",
    "deposit_value",
    "chain",
    "pool_label",
    "actor_profile_missing",
    "eval_group",
]

ADDRESS_VIEW_FEATURE_COLUMNS = [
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
    "addr_deposit_share_within_case",
    "addr_withdrawal_share_within_case",
    "addr_tx_per_day",
    "addr_mean_inter_tx_gap_minutes",
    "addr_median_inter_tx_gap_minutes",
    "addr_p90_inter_tx_gap_minutes",
    "addr_mean_inter_deposit_gap_minutes",
    "addr_median_inter_deposit_gap_minutes",
    "addr_p90_inter_deposit_gap_minutes",
    "addr_mean_inter_withdrawal_gap_minutes",
    "addr_median_inter_withdrawal_gap_minutes",
    "addr_p90_inter_withdrawal_gap_minutes",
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
    "addr_multi_label_tx_share",
    "addr_avg_label_count_per_tx",
]

_LEAKAGE_COLUMNS = {
    "label",
    "sample_type",
    "case_name",
    "seed_deposit_hash",
    "deposit_address",
    "deposit_time",
    "deposit_date",
    "deposit_symbol",
    "chain",
    "pool_label",
    "eval_group",
    "origin_hacker_share",
    "hacker_to_deposit_days",
}

_CASE_CONTEXT_COLUMNS = {
    "case_deposit_burst_index",
    "same_addr_deposit_burst_index",
}


def _normalize_string(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null", "<na>"}:
        return ""
    return text


def _normalize_lower(value: object) -> str:
    return _normalize_string(value).lower()


def _read_csv(path: Path) -> pd.DataFrame:
    suffix = str(path.suffix).lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def _ensure_columns(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column not in out.columns:
            out[column] = pd.NA
    return out


def _normalize_seed_df(seed_df: pd.DataFrame, *, label: int, sample_type: str) -> pd.DataFrame:
    out = seed_df.copy()
    required = [
        "case_name",
        "chain",
        "seed_deposit_hash",
        "deposit_address",
        "deposit_time",
        "deposit_date",
        "deposit_symbol",
        "deposit_value",
        "pool_label",
    ]
    out = _ensure_columns(out, required)
    out["case_name"] = out["case_name"].map(_normalize_string)
    out["chain"] = out["chain"].map(_normalize_lower)
    out["seed_deposit_hash"] = out["seed_deposit_hash"].map(_normalize_lower)
    out["deposit_address"] = out["deposit_address"].map(_normalize_lower)
    out["deposit_date"] = out["deposit_date"].map(_normalize_string)
    out["deposit_symbol"] = out["deposit_symbol"].map(_normalize_string)
    out["pool_label"] = out["pool_label"].map(_normalize_string)
    out["deposit_time"] = pd.to_numeric(out["deposit_time"], errors="coerce")
    out["deposit_value"] = pd.to_numeric(out["deposit_value"], errors="coerce")
    out["label"] = int(label)
    out["sample_type"] = sample_type
    out["eval_group"] = out.apply(
        lambda row: (
            "case::" + row["case_name"]
            if int(label) == 1
            else "address::" + row["deposit_address"]
        ),
        axis=1,
    )
    return out


def _normalize_portraits_df(portraits_df: pd.DataFrame) -> pd.DataFrame:
    out = portraits_df.copy()
    out = _ensure_columns(out, ["chain", "addr", *ADDRESS_VIEW_FEATURE_COLUMNS])
    out["chain"] = out["chain"].map(_normalize_lower)
    out["addr"] = out["addr"].map(_normalize_lower)
    keep_columns = ["chain", "addr", *[c for c in ADDRESS_VIEW_FEATURE_COLUMNS if c in out.columns]]
    out = out[keep_columns].drop_duplicates(subset=["chain", "addr"], keep="first").reset_index(drop=True)
    return out


def _feature_has_support_in_each_class(modeling_df: pd.DataFrame, column: str) -> bool:
    if "label" not in modeling_df.columns:
        return False
    labels = pd.to_numeric(modeling_df["label"], errors="coerce").fillna(0).astype(int)
    unique_labels = sorted(set(labels.tolist()))
    if len(unique_labels) < 2:
        return False

    series = modeling_df[column]
    for label in unique_labels:
        class_mask = labels == int(label)
        if not bool(series.loc[class_mask].notna().any()):
            return False
    return True


def build_deposit_seed_modeling_table(
    *,
    laundering_seed_df: pd.DataFrame,
    benign_seed_df: pd.DataFrame,
    laundering_portraits_df: pd.DataFrame,
    benign_portraits_df: pd.DataFrame,
) -> pd.DataFrame:
    laundering = _normalize_seed_df(laundering_seed_df, label=1, sample_type="laundering")
    benign = _normalize_seed_df(benign_seed_df, label=0, sample_type="benign")
    combined = pd.concat([laundering, benign], ignore_index=True, sort=False)

    portraits = pd.concat(
        [
            _normalize_portraits_df(laundering_portraits_df),
            _normalize_portraits_df(benign_portraits_df),
        ],
        ignore_index=True,
        sort=False,
    )
    portraits = portraits.drop_duplicates(subset=["chain", "addr"], keep="first").reset_index(drop=True)

    merged = combined.merge(
        portraits,
        how="left",
        left_on=["chain", "deposit_address"],
        right_on=["chain", "addr"],
    )
    merged["actor_profile_missing"] = merged["addr"].isna().astype(int)
    merged = merged.drop(columns=["addr"], errors="ignore")

    ordered_columns: List[str] = []
    for column in MODELING_METADATA_COLUMNS:
        if column not in ordered_columns:
            ordered_columns.append(column)
    for column in ADDRESS_VIEW_FEATURE_COLUMNS:
        if column in merged.columns and column not in ordered_columns:
            ordered_columns.append(column)
    for column in merged.columns:
        if column not in ordered_columns:
            ordered_columns.append(column)

    merged = merged.reindex(columns=ordered_columns)
    return merged.sort_values(
        by=["label", "case_name", "seed_deposit_hash"],
        ascending=[False, True, True],
        kind="stable",
    ).reset_index(drop=True)


def resolve_deposit_seed_view_columns(modeling_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    address_columns = [
        column
        for column in ADDRESS_VIEW_FEATURE_COLUMNS
        if column in modeling_df.columns
        and column not in _CASE_CONTEXT_COLUMNS
        and "within_case" not in column.lower()
        and _feature_has_support_in_each_class(modeling_df, column)
    ]
    flow_columns: List[str] = []

    for column in modeling_df.columns:
        if column in _LEAKAGE_COLUMNS or column in MODELING_METADATA_COLUMNS or column in address_columns:
            continue
        if column in _CASE_CONTEXT_COLUMNS:
            continue
        lower_column = column.lower()
        if "hacker" in lower_column:
            continue
        if "usd" in lower_column or "pair" in lower_column:
            continue
        if "within_case" in lower_column:
            continue
        if not _feature_has_support_in_each_class(modeling_df, column):
            continue
        numeric = pd.to_numeric(modeling_df[column], errors="coerce")
        if numeric.notna().any():
            flow_columns.append(column)

    return address_columns, flow_columns


def load_laundering_upstream_seed_features(
    *,
    base_dir: Union[Path, str],
    cases: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    base_path = Path(base_dir)
    cases_dir = base_path / "cases"
    if not cases_dir.exists():
        raise FileNotFoundError(f"Missing cases directory under {base_path}")

    selected_cases = [c.strip() for c in (cases or []) if str(c).strip()]
    if not selected_cases:
        selected_cases = sorted(
            entry.name
            for entry in cases_dir.iterdir()
            if entry.is_dir() and entry.name != "_summary"
        )

    frames: List[pd.DataFrame] = []
    for case_name in selected_cases:
        seed_path = cases_dir / case_name / "data_new" / "workflow_upstream_seed_features.csv"
        if not seed_path.exists():
            continue
        frames.append(_read_csv(seed_path))

    if not frames:
        raise FileNotFoundError("No laundering workflow_upstream_seed_features.csv files were found")
    return pd.concat(frames, ignore_index=True, sort=False)


def load_seed_feature_csv(path: Union[Path, str]) -> pd.DataFrame:
    return _read_csv(Path(path))


def load_address_portraits_csv(path: Union[Path, str]) -> pd.DataFrame:
    return _read_csv(Path(path))
