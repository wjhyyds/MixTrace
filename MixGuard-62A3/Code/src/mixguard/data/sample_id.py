from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


TRI_TASK_TASK_MANIFEST_VERSION = "tri_task_task_manifest_v1"
DEFAULT_EXPANSION_PREFIX_RATIOS = (0.1, 0.2, 0.3)
DEFAULT_CSV_WRITE_CHUNK_SIZE = 250_000


def _normalize_prefix_ratios(prefix_ratios: Optional[Sequence[float]]) -> list[float]:
    normalized: list[float] = []
    for raw_value in list(prefix_ratios or DEFAULT_EXPANSION_PREFIX_RATIOS):
        value = float(raw_value)
        if not (0.0 < value < 1.0):
            raise ValueError("Each expansion prefix ratio must be strictly between 0 and 1.")
        rounded = round(value, 6)
        if rounded not in normalized:
            normalized.append(rounded)
    if not normalized:
        raise ValueError("At least one expansion prefix ratio is required.")
    return sorted(normalized)


def _normalize_support_counts(counts: Optional[Sequence[int]]) -> list[int]:
    normalized: list[int] = []
    for raw_value in list(counts or []):
        value = int(raw_value)
        if value <= 0:
            raise ValueError("Each support count must be a positive integer.")
        if value not in normalized:
            normalized.append(value)
    return sorted(normalized)


def _write_frame_csv_chunked(
    frame: pd.DataFrame,
    path: Path,
    *,
    chunk_size: int = DEFAULT_CSV_WRITE_CHUNK_SIZE,
) -> None:
    resolved_chunk_size = max(1, int(chunk_size))
    resolved_path = Path(path)
    if frame.empty:
        frame.to_csv(resolved_path, index=False, encoding="utf-8-sig")
        return

    for start in range(0, len(frame), resolved_chunk_size):
        chunk = frame.iloc[start : start + resolved_chunk_size]
        chunk.to_csv(
            resolved_path,
            mode="w" if start == 0 else "a",
            header=(start == 0),
            index=False,
            encoding="utf-8-sig" if start == 0 else "utf-8",
        )


def _resolve_sample_id_column(modeling_df: pd.DataFrame) -> str:
    for column in ("seed_hash", "seed_deposit_hash", "seed_withdrawal_hash"):
        if column in modeling_df.columns:
            return column
    raise ValueError("modeling_df must contain one of: seed_hash, seed_deposit_hash, seed_withdrawal_hash")


def attach_tri_task_sample_ids(
    frame: pd.DataFrame,
    *,
    sample_id_column: Optional[str] = None,
) -> pd.DataFrame:
    def _resolved_series(column_names: Sequence[str]) -> pd.Series:
        for column_name in column_names:
            if column_name in prepared.columns:
                return prepared[column_name]
        return pd.Series(index=prepared.index, dtype="object")

    def _string_component(*column_names: str) -> pd.Series:
        raw_values = _resolved_series(column_names)
        normalized = raw_values.where(~raw_values.isna(), "__none__")
        values = normalized.astype(str).str.strip().str.lower()
        return values.where(values.ne(""), "__none__")

    def _numeric_component(*column_names: str) -> pd.Series:
        numeric = pd.to_numeric(_resolved_series(column_names), errors="coerce")
        return numeric.map(lambda value: "__none__" if pd.isna(value) else format(float(value), ".18g"))

    resolved_column = str(sample_id_column or _resolve_sample_id_column(frame))
    prepared = frame.copy()
    if resolved_column not in prepared.columns:
        raise ValueError(f"sample id base column not found: {resolved_column}")

    base_sample_id = (
        _string_component("chain")
        + "::"
        + _string_component("sample_type")
        + "::"
        + _string_component("role_type")
        + "::"
        + _string_component("case_name")
        + "::"
        + _string_component(resolved_column)
        + "::"
        + _string_component("actor_address", "target_address", "deposit_address", "withdrawal_address", "address")
        + "::"
        + _string_component("from_addr", "deposit_from_addr", "source_from_addr")
        + "::"
        + _string_component("to_addr", "withdrawal_to_addr", "source_to_addr")
        + "::"
        + _string_component("asset_symbol", "token_symbol", "symbol", "deposit_symbol", "withdrawal_symbol")
        + "::"
        + _string_component("token_symbol", "symbol", "asset_symbol", "deposit_symbol", "withdrawal_symbol")
        + "::"
        + _string_component("token_address", "token_contract", "contract_address")
        + "::"
        + _string_component("pool_label")
        + "::"
        + _numeric_component("seed_value", "deposit_value", "withdrawal_value")
        + "::"
        + _numeric_component("value", "amount", "token_value", "tx_value")
        + "::"
        + _numeric_component("seed_time", "deposit_time", "withdrawal_time")
        + "::"
        + _numeric_component("tx_time", "event_time")
    )
    duplicate_index = base_sample_id.groupby(base_sample_id, sort=False).cumcount()
    prepared["sample_id"] = base_sample_id + "::row" + duplicate_index.astype(str)
    return prepared


def _prepare_task_frame(split_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    required_columns = {"label", "case_name", "split"}
    missing = sorted(required_columns - set(split_df.columns))
    if missing:
        raise ValueError(f"split_df is missing required columns: {missing}")

    sample_id_column = _resolve_sample_id_column(split_df)
    prepared = attach_tri_task_sample_ids(split_df, sample_id_column=sample_id_column).reset_index(drop=True)
    prepared["seed_time_sort"] = pd.to_numeric(prepared.get("seed_time"), errors="coerce")
    prepared["label"] = pd.to_numeric(prepared["label"], errors="coerce").fillna(0).astype(int)
    prepared["case_name"] = prepared["case_name"].astype(str).fillna("").str.strip()
    prepared["split"] = prepared["split"].astype(str).str.strip()
    prepared["role_type"] = prepared.get("role_type", pd.Series("", index=prepared.index, dtype="object")).astype(str)
    prepared["sample_type"] = prepared.get("sample_type", pd.Series("", index=prepared.index, dtype="object")).astype(str)
    if prepared["sample_id"].eq("").any():
        raise ValueError("All rows must resolve to a non-empty sample_id")
    if prepared["sample_id"].duplicated().any():
        duplicated = prepared.loc[prepared["sample_id"].duplicated(), "sample_id"].tolist()[:10]
        raise ValueError(f"sample_id must be unique within split_df; duplicated examples: {duplicated}")
    return prepared, sample_id_column


def _order_rows(rows: pd.DataFrame) -> pd.DataFrame:
    ordering_columns = ["seed_time_sort", "role_type", "sample_id"]
    existing = [column for column in ordering_columns if column in rows.columns]
    return rows.sort_values(by=existing, ascending=[True] * len(existing), na_position="last", kind="stable").reset_index(drop=True)


def build_expansion_episode_tables(
    *,
    split_df: pd.DataFrame,
    protocol_split_mode: str,
    prefix_ratios: Optional[Sequence[float]] = None,
    support_strategy: str = "prefix_ratio",
    support_deposit_counts: Optional[Sequence[int]] = None,
    support_withdrawal_counts: Optional[Sequence[int]] = None,
) -> Dict[str, pd.DataFrame]:
    prepared, _ = _prepare_task_frame(split_df)
    resolved_strategy = str(support_strategy or "prefix_ratio").strip().lower()
    if resolved_strategy not in {"prefix_ratio", "deposit_only", "deposit_withdrawal"}:
        raise ValueError("support_strategy must be one of: prefix_ratio, deposit_only, deposit_withdrawal")
    normalized_ratios = _normalize_prefix_ratios(prefix_ratios) if resolved_strategy == "prefix_ratio" else []
    normalized_deposit_counts = _normalize_support_counts(support_deposit_counts)
    normalized_withdrawal_counts = _normalize_support_counts(support_withdrawal_counts)
    if resolved_strategy == "deposit_only" and not normalized_deposit_counts:
        raise ValueError("deposit_only support strategy requires at least one support_deposit_count")
    if resolved_strategy == "deposit_withdrawal":
        if not normalized_deposit_counts or not normalized_withdrawal_counts:
            raise ValueError("deposit_withdrawal support strategy requires support_deposit_counts and support_withdrawal_counts")
        if len(normalized_deposit_counts) != len(normalized_withdrawal_counts):
            raise ValueError("support_deposit_counts and support_withdrawal_counts must have the same length")

    episode_rows: list[dict] = []
    support_rows: list[dict] = []
    candidate_rows: list[dict] = []

    for split_name in ("train", "val", "test"):
        split_pool = prepared.loc[prepared["split"] == split_name].copy()
        laundering_cases = sorted(
            set(split_pool.loc[(split_pool["label"] == 1) & split_pool["case_name"].ne(""), "case_name"].tolist())
        )
        for case_name in laundering_cases:
            case_rows = _order_rows(
                split_pool.loc[(split_pool["label"] == 1) & split_pool["case_name"].eq(case_name)].copy()
            )
            deposit_rows = _order_rows(case_rows.loc[case_rows["role_type"].astype(str) == "deposit"].copy())
            withdrawal_rows = _order_rows(case_rows.loc[case_rows["role_type"].astype(str) == "withdrawal"].copy())
            case_count = int(len(case_rows))
            if case_count <= 1:
                continue

            support_plans: list[dict] = []
            if resolved_strategy == "prefix_ratio":
                for prefix_ratio in normalized_ratios:
                    support_size = min(case_count - 1, max(1, int(math.ceil(case_count * float(prefix_ratio)))))
                    support = case_rows.iloc[:support_size].copy()
                    support_plans.append(
                        {
                            "episode_suffix": f"p{prefix_ratio:.3f}",
                            "support": support,
                            "prefix_ratio": float(prefix_ratio),
                            "support_strategy": "prefix_ratio",
                            "support_deposit_count": None,
                            "support_withdrawal_count": None,
                        }
                    )
            elif resolved_strategy == "deposit_only":
                for deposit_count in normalized_deposit_counts:
                    support = deposit_rows.head(int(deposit_count)).copy()
                    support = _order_rows(support)
                    support_plans.append(
                        {
                            "episode_suffix": f"dep{int(deposit_count)}",
                            "support": support,
                            "prefix_ratio": None,
                            "support_strategy": "deposit_only",
                            "support_deposit_count": int(deposit_count),
                            "support_withdrawal_count": 0,
                        }
                    )
            else:
                for deposit_count, withdrawal_count in zip(normalized_deposit_counts, normalized_withdrawal_counts):
                    support = pd.concat(
                        [
                            deposit_rows.head(int(deposit_count)).copy(),
                            withdrawal_rows.head(int(withdrawal_count)).copy(),
                        ],
                        ignore_index=False,
                    )
                    support = _order_rows(support.drop_duplicates(subset=["sample_id"], keep="first"))
                    support_plans.append(
                        {
                            "episode_suffix": f"dep{int(deposit_count)}_wd{int(withdrawal_count)}",
                            "support": support,
                            "prefix_ratio": None,
                            "support_strategy": "deposit_withdrawal",
                            "support_deposit_count": int(deposit_count),
                            "support_withdrawal_count": int(withdrawal_count),
                        }
                    )

            for support_plan in support_plans:
                support = support_plan["support"].copy()
                support = _order_rows(support)
                support_size = int(len(support))
                if support_size <= 0 or support_size >= case_count:
                    continue
                positives = case_rows.loc[~case_rows["sample_id"].isin(support["sample_id"])].copy()
                if positives.empty:
                    continue

                support_ids = set(support["sample_id"].tolist())
                candidate_pool = split_pool.loc[~split_pool["sample_id"].isin(support_ids)].copy()
                candidate_pool["candidate_label"] = (
                    (candidate_pool["label"] == 1) & candidate_pool["case_name"].eq(case_name)
                ).astype(int)
                candidate_pool["candidate_source"] = "other_laundering_case"
                candidate_pool.loc[candidate_pool["candidate_label"] == 1, "candidate_source"] = "same_case_future"
                candidate_pool.loc[candidate_pool["label"] == 0, "candidate_source"] = "benign"
                candidate_pool = _order_rows(candidate_pool)

                episode_id = f"{protocol_split_mode}::{split_name}::{case_name}::{support_plan['episode_suffix']}"
                positive_count = int(candidate_pool["candidate_label"].sum())
                negative_count = int(len(candidate_pool) - positive_count)
                episode_rows.append(
                    {
                        "protocol_split_mode": str(protocol_split_mode),
                        "split": split_name,
                        "episode_id": episode_id,
                        "case_name": case_name,
                        "prefix_ratio": support_plan["prefix_ratio"],
                        "support_strategy": support_plan["support_strategy"],
                        "support_deposit_count": support_plan["support_deposit_count"],
                        "support_withdrawal_count": support_plan["support_withdrawal_count"],
                        "case_sample_count": case_count,
                        "support_size": support_size,
                        "positive_count": positive_count,
                        "negative_count": negative_count,
                        "candidate_count": int(len(candidate_pool)),
                    }
                )

                for support_index, (_, row) in enumerate(support.iterrows()):
                    support_rows.append(
                        {
                            "protocol_split_mode": str(protocol_split_mode),
                            "split": split_name,
                            "episode_id": episode_id,
                            "case_name": case_name,
                            "prefix_ratio": support_plan["prefix_ratio"],
                            "support_strategy": support_plan["support_strategy"],
                            "support_deposit_count": support_plan["support_deposit_count"],
                            "support_withdrawal_count": support_plan["support_withdrawal_count"],
                            "support_index": int(support_index),
                            "sample_id": row["sample_id"],
                            "role_type": row.get("role_type", ""),
                            "seed_time": row.get("seed_time"),
                            "sample_label": int(row["label"]),
                        }
                    )

                for candidate_index, (_, row) in enumerate(candidate_pool.iterrows()):
                    candidate_rows.append(
                        {
                            "protocol_split_mode": str(protocol_split_mode),
                            "split": split_name,
                            "episode_id": episode_id,
                            "case_name": case_name,
                            "prefix_ratio": support_plan["prefix_ratio"],
                            "support_strategy": support_plan["support_strategy"],
                            "support_deposit_count": support_plan["support_deposit_count"],
                            "support_withdrawal_count": support_plan["support_withdrawal_count"],
                            "candidate_index": int(candidate_index),
                            "sample_id": row["sample_id"],
                            "candidate_case_name": row.get("case_name", ""),
                            "candidate_label": int(row["candidate_label"]),
                            "candidate_source": row["candidate_source"],
                            "role_type": row.get("role_type", ""),
                            "seed_time": row.get("seed_time"),
                            "sample_type": row.get("sample_type", ""),
                            "sample_label": int(row["label"]),
                        }
                    )

    return {
        "expansion_episodes": pd.DataFrame(episode_rows),
        "expansion_support_members": pd.DataFrame(support_rows),
        "expansion_candidate_members": pd.DataFrame(candidate_rows),
    }


def build_association_candidate_tables(
    *,
    split_df: pd.DataFrame,
    protocol_split_mode: str,
    max_negative_pairs_per_anchor: Optional[int] = None,
    stream_association_pairs: bool = False,
) -> Dict[str, pd.DataFrame]:
    prepared, _ = _prepare_task_frame(split_df)
    laundering_pool = _order_rows(
        prepared.loc[(prepared["label"] == 1) & prepared["case_name"].ne("")].copy()
    )
    candidate_frames: list[pd.DataFrame] = []

    negative_limit = None if max_negative_pairs_per_anchor is None else int(max_negative_pairs_per_anchor)
    if negative_limit is not None and negative_limit < 0:
        raise ValueError("max_negative_pairs_per_anchor must be non-negative when provided")

    association_summary: Dict[str, object] = {
        "candidate_pool_count": 0,
        "pair_count": 0,
        "positive_pair_count": 0,
        "splits": {},
    }

    for split_name in ("train", "val", "test"):
        split_rows = _order_rows(laundering_pool.loc[laundering_pool["split"] == split_name].copy())
        split_rows = split_rows.reset_index(drop=True)
        candidate_frame = split_rows.loc[:, ["sample_id", "case_name", "role_type", "seed_time", "sample_type"]].copy()
        candidate_frame.insert(0, "candidate_index", np.arange(len(candidate_frame), dtype=np.int64))
        candidate_frame.insert(0, "split", split_name)
        candidate_frame.insert(0, "protocol_split_mode", str(protocol_split_mode))
        candidate_frames.append(candidate_frame)
        association_summary["candidate_pool_count"] = int(association_summary["candidate_pool_count"]) + int(len(candidate_frame))

        if split_rows.empty:
            association_summary["splits"][split_name] = {"pair_count": 0, "positive_pair_count": 0}
            continue

        sample_ids = split_rows["sample_id"].to_numpy(dtype=object)
        case_names = split_rows["case_name"].to_numpy(dtype=object)
        role_types = split_rows["role_type"].to_numpy(dtype=object)
        seed_times = split_rows["seed_time"].to_numpy()
        row_count = len(split_rows)

        case_sizes = split_rows.groupby("case_name", sort=False).size()
        positive_pair_count = int(sum(int(size) * (int(size) - 1) // 2 for size in case_sizes.tolist()))

        remaining_by_case = case_sizes.to_dict()
        negative_pair_count = 0
        for left_index in range(row_count):
            case_name = case_names[left_index]
            remaining_by_case[case_name] = int(remaining_by_case[case_name]) - 1
            future_total = row_count - left_index - 1
            future_same_case = int(remaining_by_case[case_name])
            available_negatives = max(0, future_total - future_same_case)
            if negative_limit is None:
                negative_pair_count += available_negatives
            else:
                negative_pair_count += min(int(negative_limit), available_negatives)

        split_pair_count = positive_pair_count + negative_pair_count
        association_summary["pair_count"] = int(association_summary["pair_count"]) + int(split_pair_count)
        association_summary["positive_pair_count"] = int(association_summary["positive_pair_count"]) + int(positive_pair_count)
        association_summary["splits"][split_name] = {
            "pair_count": int(split_pair_count),
            "positive_pair_count": int(positive_pair_count),
        }

    candidate_pool_df = pd.concat(candidate_frames, ignore_index=True) if candidate_frames else pd.DataFrame(
        columns=["protocol_split_mode", "split", "candidate_index", "sample_id", "case_name", "role_type", "seed_time", "sample_type"]
    )
    if stream_association_pairs:
        association_pairs_df = pd.DataFrame(
            columns=[
                "protocol_split_mode",
                "split",
                "left_sample_id",
                "right_sample_id",
                "left_case_name",
                "right_case_name",
                "left_role_type",
                "right_role_type",
                "left_seed_time",
                "right_seed_time",
                "association_label",
                "pair_type",
            ]
        )
    else:
        pair_frames = list(
            _iter_association_pair_frames(
                split_df=split_df,
                protocol_split_mode=str(protocol_split_mode),
                max_negative_pairs_per_anchor=negative_limit,
            )
        )
        association_pairs_df = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame(
            columns=[
                "protocol_split_mode",
                "split",
                "left_sample_id",
                "right_sample_id",
                "left_case_name",
                "right_case_name",
                "left_role_type",
                "right_role_type",
                "left_seed_time",
                "right_seed_time",
                "association_label",
                "pair_type",
            ]
        )

    result = {
        "association_candidate_pool": candidate_pool_df,
        "association_pairs": association_pairs_df,
        "__association_summary": association_summary,
    }
    if stream_association_pairs:
        result["__association_pair_stream_spec"] = {
            "split_df": split_df.copy(),
            "protocol_split_mode": str(protocol_split_mode),
            "max_negative_pairs_per_anchor": negative_limit,
        }
    return result


def _iter_association_pair_frames(
    *,
    split_df: pd.DataFrame,
    protocol_split_mode: str,
    max_negative_pairs_per_anchor: Optional[int],
    anchor_chunk_size: int = 1024,
) -> Iterable[pd.DataFrame]:
    prepared, _ = _prepare_task_frame(split_df)
    laundering_pool = _order_rows(prepared.loc[(prepared["label"] == 1) & prepared["case_name"].ne("")].copy())
    negative_limit = None if max_negative_pairs_per_anchor is None else int(max_negative_pairs_per_anchor)

    for split_name in ("train", "val", "test"):
        split_rows = _order_rows(laundering_pool.loc[laundering_pool["split"] == split_name].copy()).reset_index(drop=True)
        if split_rows.empty:
            continue

        sample_ids = split_rows["sample_id"].to_numpy(dtype=object)
        case_names = split_rows["case_name"].to_numpy(dtype=object)
        role_types = split_rows["role_type"].to_numpy(dtype=object)
        seed_times = split_rows["seed_time"].to_numpy()

        for _, case_block in split_rows.groupby("case_name", sort=False):
            case_indices = case_block.index.to_numpy(dtype=np.int64)
            if len(case_indices) <= 1:
                continue
            positive_left_parts: list[np.ndarray] = []
            positive_right_parts: list[np.ndarray] = []
            for local_left in range(len(case_indices) - 1):
                right_indices = case_indices[local_left + 1 :]
                if right_indices.size == 0:
                    continue
                positive_left_parts.append(np.full(right_indices.shape, case_indices[local_left], dtype=np.int64))
                positive_right_parts.append(right_indices)
            if positive_left_parts:
                left_indices = np.concatenate(positive_left_parts)
                right_indices = np.concatenate(positive_right_parts)
                yield pd.DataFrame(
                    {
                        "protocol_split_mode": str(protocol_split_mode),
                        "split": split_name,
                        "left_sample_id": sample_ids[left_indices],
                        "right_sample_id": sample_ids[right_indices],
                        "left_case_name": case_names[left_indices],
                        "right_case_name": case_names[right_indices],
                        "left_role_type": role_types[left_indices],
                        "right_role_type": role_types[right_indices],
                        "left_seed_time": seed_times[left_indices],
                        "right_seed_time": seed_times[right_indices],
                        "association_label": 1,
                        "pair_type": "same_case",
                    }
                )

        row_count = len(split_rows)
        negative_left_parts: list[np.ndarray] = []
        negative_right_parts: list[np.ndarray] = []
        anchors_in_chunk = 0
        for left_index in range(row_count):
            right_window = np.arange(left_index + 1, row_count, dtype=np.int64)
            if right_window.size == 0:
                continue
            different_case_indices = right_window[case_names[right_window] != case_names[left_index]]
            if negative_limit is not None:
                different_case_indices = different_case_indices[:negative_limit]
            if different_case_indices.size > 0:
                negative_left_parts.append(np.full(different_case_indices.shape, left_index, dtype=np.int64))
                negative_right_parts.append(different_case_indices)
            anchors_in_chunk += 1
            if anchors_in_chunk >= int(anchor_chunk_size) and negative_left_parts:
                left_indices = np.concatenate(negative_left_parts)
                right_indices = np.concatenate(negative_right_parts)
                yield pd.DataFrame(
                    {
                        "protocol_split_mode": str(protocol_split_mode),
                        "split": split_name,
                        "left_sample_id": sample_ids[left_indices],
                        "right_sample_id": sample_ids[right_indices],
                        "left_case_name": case_names[left_indices],
                        "right_case_name": case_names[right_indices],
                        "left_role_type": role_types[left_indices],
                        "right_role_type": role_types[right_indices],
                        "left_seed_time": seed_times[left_indices],
                        "right_seed_time": seed_times[right_indices],
                        "association_label": 0,
                        "pair_type": "different_case",
                    }
                )
                negative_left_parts = []
                negative_right_parts = []
                anchors_in_chunk = 0
        if negative_left_parts:
            left_indices = np.concatenate(negative_left_parts)
            right_indices = np.concatenate(negative_right_parts)
            yield pd.DataFrame(
                {
                    "protocol_split_mode": str(protocol_split_mode),
                    "split": split_name,
                    "left_sample_id": sample_ids[left_indices],
                    "right_sample_id": sample_ids[right_indices],
                    "left_case_name": case_names[left_indices],
                    "right_case_name": case_names[right_indices],
                    "left_role_type": role_types[left_indices],
                    "right_role_type": role_types[right_indices],
                    "left_seed_time": seed_times[left_indices],
                    "right_seed_time": seed_times[right_indices],
                    "association_label": 0,
                    "pair_type": "different_case",
                }
            )


def _summarize_task_tables(
    *,
    protocol_split_mode: str,
    expansion_tables: Mapping[str, pd.DataFrame],
    association_tables: Mapping[str, pd.DataFrame],
) -> Dict[str, object]:
    expansion_episodes = expansion_tables["expansion_episodes"]
    association_pairs = association_tables["association_pairs"]
    association_summary_override = association_tables.get("__association_summary")
    summary: Dict[str, object] = {
        "protocol_split_mode": str(protocol_split_mode),
        "expansion": {
            "episode_count": int(len(expansion_episodes)),
            "support_member_count": int(len(expansion_tables["expansion_support_members"])),
            "candidate_member_count": int(len(expansion_tables["expansion_candidate_members"])),
            "splits": {},
        },
        "association": {
            "candidate_pool_count": int(len(association_tables["association_candidate_pool"])),
            "pair_count": int(association_summary_override["pair_count"]) if association_summary_override else int(len(association_pairs)),
            "positive_pair_count": int(association_summary_override["positive_pair_count"]) if association_summary_override else int(
                pd.to_numeric(association_pairs.get("association_label"), errors="coerce").fillna(0).astype(int).sum()
            ) if not association_pairs.empty else 0,
            "splits": {},
        },
    }
    for split_name in ("train", "val", "test"):
        episode_block = expansion_episodes.loc[expansion_episodes.get("split", pd.Series(dtype=str)).astype(str) == split_name]
        summary["expansion"]["splits"][split_name] = {
            "episode_count": int(len(episode_block)),
            "case_count": int(episode_block.get("case_name", pd.Series(dtype=str)).astype(str).nunique()),
        }
        if association_summary_override:
            summary["association"]["splits"][split_name] = dict(
                association_summary_override.get("splits", {}).get(split_name, {"pair_count": 0, "positive_pair_count": 0})
            )
        else:
            pair_block = association_pairs.loc[association_pairs.get("split", pd.Series(dtype=str)).astype(str) == split_name]
            summary["association"]["splits"][split_name] = {
                "pair_count": int(len(pair_block)),
                "positive_pair_count": int(
                    pd.to_numeric(pair_block.get("association_label"), errors="coerce").fillna(0).astype(int).sum()
                ) if not pair_block.empty else 0,
            }
    return summary


def build_tri_task_task_artifacts(
    *,
    case_holdout_split_df: pd.DataFrame,
    per_case_ratio_split_df: pd.DataFrame,
    prefix_ratios: Optional[Sequence[float]] = None,
    expansion_support_strategy: str = "prefix_ratio",
    expansion_support_deposit_counts: Optional[Sequence[int]] = None,
    expansion_support_withdrawal_counts: Optional[Sequence[int]] = None,
    max_negative_pairs_per_anchor: Optional[int] = None,
    stream_association_pairs: bool = False,
) -> Dict[str, object]:
    normalized_ratios = _normalize_prefix_ratios(prefix_ratios)
    case_holdout_expansion = build_expansion_episode_tables(
        split_df=case_holdout_split_df,
        protocol_split_mode="case_holdout",
        prefix_ratios=normalized_ratios,
        support_strategy=expansion_support_strategy,
        support_deposit_counts=expansion_support_deposit_counts,
        support_withdrawal_counts=expansion_support_withdrawal_counts,
    )
    case_holdout_association = build_association_candidate_tables(
        split_df=case_holdout_split_df,
        protocol_split_mode="case_holdout",
        max_negative_pairs_per_anchor=max_negative_pairs_per_anchor,
        stream_association_pairs=stream_association_pairs,
    )
    per_case_ratio_expansion = build_expansion_episode_tables(
        split_df=per_case_ratio_split_df,
        protocol_split_mode="per_case_ratio",
        prefix_ratios=normalized_ratios,
        support_strategy=expansion_support_strategy,
        support_deposit_counts=expansion_support_deposit_counts,
        support_withdrawal_counts=expansion_support_withdrawal_counts,
    )
    per_case_ratio_association = build_association_candidate_tables(
        split_df=per_case_ratio_split_df,
        protocol_split_mode="per_case_ratio",
        max_negative_pairs_per_anchor=max_negative_pairs_per_anchor,
        stream_association_pairs=stream_association_pairs,
    )
    manifest = {
        "manifest_version": TRI_TASK_TASK_MANIFEST_VERSION,
        "expansion_prefix_ratios": [float(value) for value in normalized_ratios],
        "expansion_support_strategy": str(expansion_support_strategy),
        "expansion_support_deposit_counts": [] if expansion_support_deposit_counts is None else [int(v) for v in expansion_support_deposit_counts],
        "expansion_support_withdrawal_counts": [] if expansion_support_withdrawal_counts is None else [int(v) for v in expansion_support_withdrawal_counts],
        "max_negative_pairs_per_anchor": None if max_negative_pairs_per_anchor is None else int(max_negative_pairs_per_anchor),
        "case_holdout": _summarize_task_tables(
            protocol_split_mode="case_holdout",
            expansion_tables=case_holdout_expansion,
            association_tables=case_holdout_association,
        ),
        "per_case_ratio": _summarize_task_tables(
            protocol_split_mode="per_case_ratio",
            expansion_tables=per_case_ratio_expansion,
            association_tables=per_case_ratio_association,
        ),
    }
    return {
        "manifest": manifest,
        "case_holdout": {
            **case_holdout_expansion,
            **case_holdout_association,
        },
        "per_case_ratio": {
            **per_case_ratio_expansion,
            **per_case_ratio_association,
        },
    }


def write_tri_task_task_artifacts(
    *,
    output_dir: Path,
    manifest: Mapping[str, object],
    case_holdout_tables: Mapping[str, pd.DataFrame],
    per_case_ratio_tables: Mapping[str, pd.DataFrame],
) -> Dict[str, str]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    files_to_write = {
        "task_manifest": output_path / "tri_task_task_manifest.json",
        "case_holdout_expansion_episodes": output_path / "case_holdout_expansion_episodes.csv",
        "case_holdout_expansion_support_members": output_path / "case_holdout_expansion_support_members.csv",
        "case_holdout_expansion_candidate_members": output_path / "case_holdout_expansion_candidate_members.csv",
        "case_holdout_association_candidate_pool": output_path / "case_holdout_association_candidate_pool.csv",
        "case_holdout_association_pairs": output_path / "case_holdout_association_pairs.csv",
        "per_case_ratio_expansion_episodes": output_path / "per_case_ratio_expansion_episodes.csv",
        "per_case_ratio_expansion_support_members": output_path / "per_case_ratio_expansion_support_members.csv",
        "per_case_ratio_expansion_candidate_members": output_path / "per_case_ratio_expansion_candidate_members.csv",
        "per_case_ratio_association_candidate_pool": output_path / "per_case_ratio_association_candidate_pool.csv",
        "per_case_ratio_association_pairs": output_path / "per_case_ratio_association_pairs.csv",
    }

    files_to_write["task_manifest"].write_text(
        json.dumps(dict(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    write_plan = {
        "case_holdout_expansion_episodes": case_holdout_tables["expansion_episodes"],
        "case_holdout_expansion_support_members": case_holdout_tables["expansion_support_members"],
        "case_holdout_expansion_candidate_members": case_holdout_tables["expansion_candidate_members"],
        "case_holdout_association_candidate_pool": case_holdout_tables["association_candidate_pool"],
        "per_case_ratio_expansion_episodes": per_case_ratio_tables["expansion_episodes"],
        "per_case_ratio_expansion_support_members": per_case_ratio_tables["expansion_support_members"],
        "per_case_ratio_expansion_candidate_members": per_case_ratio_tables["expansion_candidate_members"],
        "per_case_ratio_association_candidate_pool": per_case_ratio_tables["association_candidate_pool"],
    }
    for key, frame in write_plan.items():
        _write_frame_csv_chunked(frame, files_to_write[key])

    for key, tables in (
        ("case_holdout_association_pairs", case_holdout_tables),
        ("per_case_ratio_association_pairs", per_case_ratio_tables),
    ):
        stream_spec = tables.get("__association_pair_stream_spec")
        if stream_spec:
            target_path = files_to_write[key]
            wrote_any = False
            for chunk in _iter_association_pair_frames(
                split_df=stream_spec["split_df"],
                protocol_split_mode=stream_spec["protocol_split_mode"],
                max_negative_pairs_per_anchor=stream_spec["max_negative_pairs_per_anchor"],
            ):
                chunk.to_csv(
                    target_path,
                    mode="w" if not wrote_any else "a",
                    header=not wrote_any,
                    index=False,
                    encoding="utf-8-sig" if not wrote_any else "utf-8",
                )
                wrote_any = True
            if not wrote_any:
                pd.DataFrame(
                    columns=[
                        "protocol_split_mode",
                        "split",
                        "left_sample_id",
                        "right_sample_id",
                        "left_case_name",
                        "right_case_name",
                        "left_role_type",
                        "right_role_type",
                        "left_seed_time",
                        "right_seed_time",
                        "association_label",
                        "pair_type",
                    ]
                ).to_csv(target_path, index=False, encoding="utf-8-sig")
        else:
            _write_frame_csv_chunked(tables["association_pairs"], files_to_write[key])

    return {key: str(path) for key, path in files_to_write.items()}
