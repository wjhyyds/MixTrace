from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import pandas as pd

from mixguard.data.split_helpers import assign_protocol_splits


TRI_TASK_SPLIT_MANIFEST_VERSION = "tri_task_split_manifest_v1"


def _extract_laundering_case_lists(split_df: pd.DataFrame) -> Dict[str, List[str]]:
    laundering_mask = pd.to_numeric(split_df["label"], errors="coerce").fillna(0).astype(int) == 1
    laundering_df = split_df.loc[laundering_mask].copy()
    case_lists: Dict[str, List[str]] = {}
    for split_name in ("train", "val", "test"):
        case_lists[split_name] = sorted(
            set(laundering_df.loc[laundering_df["split"] == split_name, "case_name"].astype(str).tolist())
        )
    return case_lists


def summarize_protocol_split(
    split_df: pd.DataFrame,
    *,
    split_mode: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Dict[str, object]:
    labels = pd.to_numeric(split_df["label"], errors="coerce").fillna(0).astype(int)
    summary: Dict[str, object] = {
        "split_mode": str(split_mode),
        "ratios": {
            "train": float(train_ratio),
            "val": float(val_ratio),
            "test": float(test_ratio),
        },
        "sample_counts": {},
        "positive_counts": {},
        "negative_counts": {},
        "laundering_case_counts": {},
        "laundering_cases": _extract_laundering_case_lists(split_df),
    }
    for split_name in ("train", "val", "test"):
        split_mask = split_df["split"].astype(str) == split_name
        summary["sample_counts"][split_name] = int(split_mask.sum())
        summary["positive_counts"][split_name] = int((split_mask & (labels == 1)).sum())
        summary["negative_counts"][split_name] = int((split_mask & (labels == 0)).sum())
        summary["laundering_case_counts"][split_name] = int(
            split_df.loc[split_mask & (labels == 1), "case_name"].astype(str).nunique()
        )
    return summary


def resolve_case_holdout_case_lists(
    *,
    modeling_df: pd.DataFrame,
    train_cases: Optional[Sequence[str]] = None,
    val_cases: Optional[Sequence[str]] = None,
    test_cases: Optional[Sequence[str]] = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> Dict[str, List[str]]:
    split_df = assign_protocol_splits(
        modeling_df=modeling_df,
        split_mode="case_holdout",
        train_cases=train_cases,
        val_cases=val_cases,
        test_cases=test_cases,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
    )
    return _extract_laundering_case_lists(split_df)


def build_tri_task_split_artifacts(
    *,
    modeling_df: pd.DataFrame,
    random_state: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    case_holdout_train_cases: Optional[Sequence[str]] = None,
    case_holdout_val_cases: Optional[Sequence[str]] = None,
    case_holdout_test_cases: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    case_holdout_split_df = assign_protocol_splits(
        modeling_df=modeling_df,
        split_mode="case_holdout",
        train_cases=case_holdout_train_cases,
        val_cases=case_holdout_val_cases,
        test_cases=case_holdout_test_cases,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
    )
    per_case_ratio_split_df = assign_protocol_splits(
        modeling_df=modeling_df,
        split_mode="per_case_ratio",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
    )

    manifest = {
        "manifest_version": TRI_TASK_SPLIT_MANIFEST_VERSION,
        "random_state": int(random_state),
        "ratios": {
            "train": float(train_ratio),
            "val": float(val_ratio),
            "test": float(test_ratio),
        },
        "case_holdout": summarize_protocol_split(
            case_holdout_split_df,
            split_mode="case_holdout",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        ),
        "per_case_ratio": summarize_protocol_split(
            per_case_ratio_split_df,
            split_mode="per_case_ratio",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        ),
    }
    return {
        "manifest": manifest,
        "case_holdout_split_df": case_holdout_split_df,
        "per_case_ratio_split_df": per_case_ratio_split_df,
    }


def write_tri_task_split_artifacts(
    *,
    output_dir: Path,
    manifest: Mapping[str, object],
    case_holdout_split_df: pd.DataFrame,
    per_case_ratio_split_df: pd.DataFrame,
) -> Dict[str, str]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    split_manifest_path = output_path / "split_manifest.json"
    case_holdout_assignments_path = output_path / "case_holdout_split_assignments.csv"
    per_case_ratio_assignments_path = output_path / "per_case_ratio_split_assignments.csv"

    split_manifest_path.write_text(
        json.dumps(dict(manifest), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    case_holdout_split_df.to_csv(case_holdout_assignments_path, index=False, encoding="utf-8-sig")
    per_case_ratio_split_df.to_csv(per_case_ratio_assignments_path, index=False, encoding="utf-8-sig")

    return {
        "split_manifest": str(split_manifest_path),
        "case_holdout_assignments": str(case_holdout_assignments_path),
        "per_case_ratio_assignments": str(per_case_ratio_assignments_path),
    }
