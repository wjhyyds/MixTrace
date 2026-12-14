from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from mixguard.data.paths import default_downstream_summary_file, default_upstream_summary_file
from mixguard.data.feature_loaders import load_address_portraits_csv, load_seed_feature_csv
from mixguard.data.sample_id import attach_tri_task_sample_ids
from mixguard.data.case_split import build_tri_task_split_artifacts
from mixguard.data.feature_schema import build_unified_seed_modeling_table, resolve_unified_view_columns

from .path_bundle import PathBundleConfig, build_path_bundle_for_sample


ROOT = Path(__file__).resolve().parents[3]
PRIMARY_ROOT = ROOT.parent.parent if ROOT.parent.name == ".worktrees" else ROOT

DEFAULT_CASE_HOLDOUT_TRAIN_CASES = [
    "25aug",
    "arthur0x",
    "bzx_hack",
    "coinmetro",
    "derbit",
    "garden_finance",
    "harmony_bridge",
    "hector",
    "htx_heco",
    "jp_thor",
    "kucoin",
    "liquid_global",
    "maverick",
    "mgnr",
    "okx_dex",
    "poly_play",
    "ronin_bridge",
    "shibarium",
    "steadefi_coinshift",
    "zigcoin",
]
DEFAULT_CASE_HOLDOUT_VAL_CASES = [
    "alexlab",
    "bondly_finance",
    "valr_api",
    "wazirx",
]
DEFAULT_CASE_HOLDOUT_TEST_CASES = [
    "adjacent",
    "fantom_foundation",
    "hugh_karp",
]

SAFE_PORTRAIT_EXCLUDE_PATTERNS = (
    "within_case",
    "lifespan",
    "last_seen",
    "tx_hash_count",
    "mix_tx_share",
    "deposit_tx_share",
    "withdrawal_tx_share",
    "fast_tx_share",
)


def _resolve_default_path(*relative_parts: str) -> Path:
    worktree_candidate = ROOT.joinpath(*relative_parts)
    if worktree_candidate.exists():
        return worktree_candidate
    return PRIMARY_ROOT.joinpath(*relative_parts)


def default_detection_input_paths() -> dict[str, str]:
    return {
        "deposit_laundering_path": str(default_upstream_summary_file("laundering_seed_features_all.csv")),
        "deposit_benign_path": str(default_upstream_summary_file("benign_seed_features.csv")),
        "withdrawal_laundering_path": str(default_downstream_summary_file("laundering_seed_features_all.csv")),
        "withdrawal_benign_path": str(default_downstream_summary_file("benign_seed_features.csv")),
        "laundering_portraits_path": str(_resolve_default_path("cases", "_summary", "address_portrait_analysis", "address_portrait_features.csv")),
        "benign_portraits_path": str(_resolve_default_path("cases", "_summary", "benign_address_history", "benign_address_portrait_features.csv")),
    }


def build_detection_modeling_table(
    *,
    deposit_laundering_path: str,
    deposit_benign_path: str,
    withdrawal_laundering_path: str,
    withdrawal_benign_path: str,
    laundering_portraits_path: str,
    benign_portraits_path: str,
) -> pd.DataFrame:
    return build_unified_seed_modeling_table(
        deposit_laundering_df=load_seed_feature_csv(deposit_laundering_path),
        deposit_benign_df=load_seed_feature_csv(deposit_benign_path),
        withdrawal_laundering_df=load_seed_feature_csv(withdrawal_laundering_path),
        withdrawal_benign_df=load_seed_feature_csv(withdrawal_benign_path),
        laundering_portraits_df=load_address_portraits_csv(laundering_portraits_path),
        benign_portraits_df=load_address_portraits_csv(benign_portraits_path),
    )


def resolve_detection_feature_plan(modeling_df: pd.DataFrame) -> dict[str, list[str]]:
    portrait_columns, shared_flow_columns = resolve_unified_view_columns(modeling_df)
    safe_portrait_columns = []
    for column in portrait_columns:
        normalized = str(column).strip().lower()
        if any(pattern in normalized for pattern in SAFE_PORTRAIT_EXCLUDE_PATTERNS):
            continue
        safe_portrait_columns.append(str(column))
    return {
        "safe_portrait_columns": safe_portrait_columns,
        "shared_flow_columns": list(shared_flow_columns),
        "excluded_portrait_patterns": list(SAFE_PORTRAIT_EXCLUDE_PATTERNS),
    }


def build_protocol_split_artifacts(
    *,
    modeling_df: pd.DataFrame,
    random_state: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    case_holdout_train_cases: Sequence[str] | None = None,
    case_holdout_val_cases: Sequence[str] | None = None,
    case_holdout_test_cases: Sequence[str] | None = None,
) -> Mapping[str, object]:
    return build_tri_task_split_artifacts(
        modeling_df=modeling_df,
        case_holdout_train_cases=list(case_holdout_train_cases or DEFAULT_CASE_HOLDOUT_TRAIN_CASES),
        case_holdout_val_cases=list(case_holdout_val_cases or DEFAULT_CASE_HOLDOUT_VAL_CASES),
        case_holdout_test_cases=list(case_holdout_test_cases or DEFAULT_CASE_HOLDOUT_TEST_CASES),
        train_ratio=float(train_ratio),
        val_ratio=float(val_ratio),
        test_ratio=float(test_ratio),
        random_state=int(random_state),
    )


def _resolve_sample_id_column(frame: pd.DataFrame) -> str | None:
    for column in ("seed_hash", "seed_deposit_hash", "seed_withdrawal_hash"):
        if column in frame.columns:
            return column
    return None


def _normalize_string(value: object, *, fallback: str = "unknown") -> str:
    candidate = str(value or "").strip().lower()
    return candidate if candidate else fallback


def _role_type_id(value: object) -> int:
    normalized = _normalize_string(value)
    if normalized == "deposit":
        return 1
    if normalized == "withdrawal":
        return 2
    return 3


def _seed_numeric_features(row: Mapping[str, object]) -> np.ndarray:
    seed_value = pd.to_numeric(pd.Series([row.get("seed_value")]), errors="coerce").fillna(0.0).iloc[0]
    actor_missing = pd.to_numeric(pd.Series([row.get("actor_profile_missing")]), errors="coerce").fillna(0.0).iloc[0]
    return np.asarray(
        [
            float(np.log1p(max(float(seed_value), 0.0))),
            float(actor_missing),
        ],
        dtype=np.float32,
    )


def prepare_protocol_samples(
    split_df: pd.DataFrame,
    *,
    safe_portrait_columns: Sequence[str],
    shared_flow_columns: Sequence[str],
    path_bundle_config: PathBundleConfig,
) -> tuple[pd.DataFrame, Mapping[str, Mapping[str, object]]]:
    sample_id_column = _resolve_sample_id_column(split_df)
    prepared = attach_tri_task_sample_ids(split_df, sample_id_column=sample_id_column).reset_index(drop=True)
    numeric_columns = list(dict.fromkeys([*safe_portrait_columns, *shared_flow_columns]))
    numeric_frame = prepared.loc[:, numeric_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    case_cache: dict[str, dict[str, object]] = {}
    lookup: dict[str, Mapping[str, object]] = {}
    for index, row in prepared.iterrows():
        sample_id = str(row["sample_id"])
        portrait_features = numeric_frame.loc[index, list(safe_portrait_columns)].to_numpy(dtype=np.float32, copy=True)
        flow_features = numeric_frame.loc[index, list(shared_flow_columns)].to_numpy(dtype=np.float32, copy=True)
        bundle = build_path_bundle_for_sample(
            sample_row=row,
            flow_features=flow_features,
            config=path_bundle_config,
            case_cache=case_cache,
        )
        lookup[sample_id] = {
            "sample_id": sample_id,
            "label": int(pd.to_numeric(pd.Series([row.get("label")]), errors="coerce").fillna(0).iloc[0]),
            "split": str(row.get("split") or ""),
            "case_name": str(row.get("case_name") or ""),
            "role_type": _normalize_string(row.get("role_type")),
            "role_type_id": np.int64(_role_type_id(row.get("role_type"))),
            "chain": _normalize_string(row.get("chain")),
            "pool_label": _normalize_string(row.get("pool_label")),
            "asset_symbol": _normalize_string(row.get("asset_symbol")),
            "domain_group": "::".join(
                [
                    _normalize_string(row.get("role_type")),
                    _normalize_string(row.get("chain")),
                    _normalize_string(row.get("pool_label")),
                ]
            ),
            "seed_numeric_features": _seed_numeric_features(row),
            "portrait_features": portrait_features,
            "flow_features": flow_features,
            "path_tokens": bundle["path_tokens"],
            "path_token_mask": bundle["path_token_mask"],
            "path_mask": bundle["path_mask"],
        }
    return prepared, lookup
