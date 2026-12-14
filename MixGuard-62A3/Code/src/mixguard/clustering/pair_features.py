from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover - optional dependency
    LGBMClassifier = None

from mixguard.eval.cluster_metrics import (
    build_case_fragmentation_summary,
    build_case_discovery_multi_cluster_summary,
    build_cluster_case_composition,
    build_cluster_summary,
)


ARTIFACT_STEMS = (
    "suspicious_pool_clusters",
    "suspicious_pool_relation_candidates",
    "suspicious_pool_relation_edges",
    "suspicious_pool_predictions",
)

PAIR_EDGE_METRIC_COLUMNS = (
    "relation_score",
    "embed_similarity",
    "structure_similarity",
    "time_similarity",
    "structure_exact_similarity",
    "structure_topology_similarity",
    "structure_service_similarity",
    "structure_path_similarity",
    "structure_rarity_similarity",
)

CLUSTER_SIGNATURE_COLUMNS = (
    "addr_mix_tx_share",
    "addr_bridge_fractional_share",
    "addr_swap_fractional_share",
    "addr_split_fractional_share",
    "addr_aggregate_fractional_share",
    "flow_bridge_fractional_share",
    "flow_swap_fractional_share",
    "flow_split_fractional_share",
    "flow_aggregate_fractional_share",
    "flow_max_hop",
    "flow_tx_hash_count",
    "flow_path_duration_hours",
    "flow_avg_tx_per_hour",
)

LABEL_DERIVED_MERGE_FEATURE_COLUMNS = frozenset(
    {
        "dominant_case_share_min",
        "dominant_case_share_gap",
        "benign_share_max",
        "benign_share_sum",
    }
)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-array))


def _safe_numeric(series: pd.Series, *, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default).astype(float)


def _resolve_artifact_path(run_dir: Path, stem: str, *, split_name: Optional[str] = None) -> Path:
    candidates: List[Path] = []
    if split_name:
        candidates.append(run_dir / f"{stem}_{split_name}.csv")
    candidates.append(run_dir / f"{stem}.csv")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Unable to locate artifact {stem} in {run_dir}")


@dataclass
class ClusterSplitArtifacts:
    run_dir: Path
    split_name: str
    clusters_df: pd.DataFrame
    relation_candidates_df: pd.DataFrame
    relation_edges_df: pd.DataFrame
    predictions_df: pd.DataFrame


@dataclass
class MergeTrainingResult:
    model: object
    scaler: Optional[StandardScaler]
    feature_columns: List[str]
    backend: str
    validation_metrics: Dict[str, Optional[float]]
    threshold: float


def load_cluster_split_artifacts(
    run_dir: Path | str,
    *,
    split_name: Optional[str] = None,
) -> ClusterSplitArtifacts:
    resolved_run_dir = Path(run_dir)
    clusters_df = pd.read_csv(_resolve_artifact_path(resolved_run_dir, "suspicious_pool_clusters", split_name=split_name))
    relation_candidates_df = pd.read_csv(
        _resolve_artifact_path(resolved_run_dir, "suspicious_pool_relation_candidates", split_name=split_name)
    )
    relation_edges_df = pd.read_csv(
        _resolve_artifact_path(resolved_run_dir, "suspicious_pool_relation_edges", split_name=split_name)
    )
    predictions_df = pd.read_csv(_resolve_artifact_path(resolved_run_dir, "suspicious_pool_predictions", split_name=split_name))

    inferred_split = str(split_name or "")
    if not inferred_split:
        split_values = sorted(set(predictions_df.get("split", pd.Series("", index=predictions_df.index)).astype(str).tolist()))
        inferred_split = split_values[0] if len(split_values) == 1 else "unknown"

    return ClusterSplitArtifacts(
        run_dir=resolved_run_dir,
        split_name=inferred_split,
        clusters_df=clusters_df,
        relation_candidates_df=relation_candidates_df,
        relation_edges_df=relation_edges_df,
        predictions_df=predictions_df,
    )


def _dominant_label_and_share(values: pd.Series) -> Tuple[str, float]:
    if values.empty:
        return "", 0.0
    normalized = values.astype(str).fillna("").str.strip()
    counts = normalized.value_counts(dropna=False)
    if counts.empty:
        return "", 0.0
    label = str(counts.index[0])
    share = float(counts.iloc[0] / max(len(normalized), 1))
    return label, share


def build_cluster_member_frame(
    clusters_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
) -> pd.DataFrame:
    cluster_frame = clusters_df.copy()
    cluster_frame["sample_id"] = cluster_frame["sample_id"].astype(str)
    prediction_frame = predictions_df.copy()
    prediction_frame["sample_id"] = prediction_frame["sample_id"].astype(str)
    merged = cluster_frame.merge(
        prediction_frame,
        on="sample_id",
        how="left",
        suffixes=("_cluster", ""),
    )
    if "case_name_cluster" in merged.columns and "case_name" not in merged.columns:
        merged["case_name"] = merged["case_name_cluster"]
    if "cluster_id" in merged.columns:
        merged["cluster_id"] = pd.to_numeric(merged["cluster_id"], errors="coerce").fillna(-1).astype(int)
    merged["is_noise"] = merged.get("is_noise", pd.Series(False, index=merged.index)).astype(bool)
    merged["role_type"] = merged.get("role_type", pd.Series("", index=merged.index)).astype(str).str.lower()
    merged["case_name"] = merged.get("case_name", pd.Series("", index=merged.index)).astype(str)
    merged["detection_score"] = _safe_numeric(merged.get("detection_score", pd.Series(0.0, index=merged.index)))
    merged["seed_time"] = _safe_numeric(merged.get("seed_time", pd.Series(np.nan, index=merged.index)), default=np.nan)
    merged["seed_value"] = _safe_numeric(merged.get("seed_value", pd.Series(np.nan, index=merged.index)), default=np.nan)
    return merged


def build_cluster_stats(member_df: pd.DataFrame) -> pd.DataFrame:
    if member_df.empty:
        return pd.DataFrame()

    numeric_signature_columns = [column for column in CLUSTER_SIGNATURE_COLUMNS if column in member_df.columns]
    for column in numeric_signature_columns:
        member_df[column] = _safe_numeric(member_df[column], default=0.0)

    rows: List[dict] = []
    for cluster_id, group in member_df.groupby("cluster_id", sort=True):
        cluster_size = int(len(group))
        role_values = group["role_type"].astype(str).str.lower()
        deposit_share = float((role_values == "deposit").mean()) if cluster_size else 0.0
        withdrawal_share = float((role_values == "withdrawal").mean()) if cluster_size else 0.0
        dominant_chain, dominant_chain_share = _dominant_label_and_share(group.get("chain", pd.Series("", index=group.index)))
        dominant_asset, dominant_asset_share = _dominant_label_and_share(group.get("asset_symbol", pd.Series("", index=group.index)))
        dominant_pool, dominant_pool_share = _dominant_label_and_share(group.get("pool_label", pd.Series("", index=group.index)))
        dominant_role, dominant_role_share = _dominant_label_and_share(role_values)
        dominant_case, dominant_case_share = _dominant_label_and_share(group["case_name"])
        benign_mask = group["case_name"].astype(str).str.contains("benign", case=False, na=False)
        benign_share = float(benign_mask.mean()) if cluster_size else 0.0
        seed_time_min = float(np.nanmin(group["seed_time"].to_numpy(dtype=float))) if group["seed_time"].notna().any() else np.nan
        seed_time_max = float(np.nanmax(group["seed_time"].to_numpy(dtype=float))) if group["seed_time"].notna().any() else np.nan
        time_span_hours = (
            float(max(seed_time_max - seed_time_min, 0.0) / 3600.0)
            if np.isfinite(seed_time_min) and np.isfinite(seed_time_max)
            else np.nan
        )
        row = {
            "cluster_id": int(cluster_id),
            "cluster_size": cluster_size,
            "log_cluster_size": float(np.log1p(cluster_size)),
            "detection_mean": float(group["detection_score"].mean()),
            "detection_max": float(group["detection_score"].max()),
            "detection_min": float(group["detection_score"].min()),
            "detection_std": float(group["detection_score"].std(ddof=0) if cluster_size > 1 else 0.0),
            "seed_value_mean": float(group["seed_value"].mean()) if group["seed_value"].notna().any() else np.nan,
            "seed_value_std": float(group["seed_value"].std(ddof=0) if cluster_size > 1 else 0.0),
            "seed_time_min": seed_time_min,
            "seed_time_max": seed_time_max,
            "time_span_hours": time_span_hours,
            "deposit_share": deposit_share,
            "withdrawal_share": withdrawal_share,
            "dominant_chain": dominant_chain,
            "dominant_chain_share": dominant_chain_share,
            "dominant_asset": dominant_asset,
            "dominant_asset_share": dominant_asset_share,
            "dominant_pool": dominant_pool,
            "dominant_pool_share": dominant_pool_share,
            "dominant_role": dominant_role,
            "dominant_role_share": dominant_role_share,
            "dominant_case_name": dominant_case,
            "dominant_case_share": dominant_case_share,
            "benign_share": benign_share,
            "is_noise": bool(group["is_noise"].any()),
        }
        for column in numeric_signature_columns:
            row[f"{column}_mean"] = float(group[column].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(by=["cluster_size", "cluster_id"], ascending=[False, True], kind="stable").reset_index(drop=True)


def build_candidate_cluster_pairs(
    clusters_df: pd.DataFrame,
    relation_candidates_df: pd.DataFrame,
    *,
    exclude_noise: bool = True,
) -> pd.DataFrame:
    if clusters_df.empty or relation_candidates_df.empty:
        return pd.DataFrame()

    cluster_lookup = clusters_df.loc[:, ["sample_id", "cluster_id", "is_noise"]].copy()
    cluster_lookup["sample_id"] = cluster_lookup["sample_id"].astype(str)
    cluster_lookup["cluster_id"] = pd.to_numeric(cluster_lookup["cluster_id"], errors="coerce").fillna(-1).astype(int)
    cluster_lookup["is_noise"] = cluster_lookup.get("is_noise", pd.Series(False, index=cluster_lookup.index)).astype(bool)
    sample_to_cluster = cluster_lookup.set_index("sample_id")["cluster_id"].to_dict()
    noise_lookup = cluster_lookup.set_index("sample_id")["is_noise"].to_dict()

    rows: List[dict] = []
    for row in relation_candidates_df.itertuples(index=False):
        left_sample_id = str(row.left_sample_id)
        right_sample_id = str(row.right_sample_id)
        left_cluster_id = sample_to_cluster.get(left_sample_id)
        right_cluster_id = sample_to_cluster.get(right_sample_id)
        if left_cluster_id is None or right_cluster_id is None:
            continue
        if left_cluster_id == right_cluster_id:
            continue
        if exclude_noise and (bool(noise_lookup.get(left_sample_id, False)) or bool(noise_lookup.get(right_sample_id, False))):
            continue
        ordered_left = int(min(left_cluster_id, right_cluster_id))
        ordered_right = int(max(left_cluster_id, right_cluster_id))
        rows.append(
            {
                "left_cluster_id": ordered_left,
                "right_cluster_id": ordered_right,
                "left_sample_id": left_sample_id,
                "right_sample_id": right_sample_id,
                "relation_score": float(getattr(row, "relation_score", 0.0) or 0.0),
                "embed_similarity": float(getattr(row, "embed_similarity", 0.0) or 0.0),
                "structure_similarity": float(getattr(row, "structure_similarity", 0.0) or 0.0),
                "time_similarity": float(getattr(row, "time_similarity", 0.0) or 0.0),
                "structure_exact_similarity": float(getattr(row, "structure_exact_similarity", 0.0) or 0.0),
                "structure_topology_similarity": float(getattr(row, "structure_topology_similarity", 0.0) or 0.0),
                "structure_service_similarity": float(getattr(row, "structure_service_similarity", 0.0) or 0.0),
                "structure_path_similarity": float(getattr(row, "structure_path_similarity", 0.0) or 0.0),
                "structure_rarity_similarity": float(getattr(row, "structure_rarity_similarity", 0.0) or 0.0),
                "gate_pass": bool(getattr(row, "gate_pass", True)),
                "kept_edge": bool(getattr(row, "kept_edge", True)),
                "edge_type": str(getattr(row, "edge_type", "") or ""),
            }
        )
    return pd.DataFrame(rows)


def _topk_mean(values: np.ndarray, k: int = 3) -> float:
    if values.size == 0:
        return 0.0
    ordered = np.sort(values)[::-1]
    return float(np.mean(ordered[: min(len(ordered), int(k))]))


def build_cluster_pair_dataset(
    *,
    artifacts: ClusterSplitArtifacts,
    purity_threshold: float = 0.80,
    exclude_noise: bool = True,
) -> pd.DataFrame:
    member_df = build_cluster_member_frame(artifacts.clusters_df, artifacts.predictions_df)
    cluster_stats_df = build_cluster_stats(member_df)
    if cluster_stats_df.empty:
        return pd.DataFrame()
    cluster_stats_lookup = cluster_stats_df.set_index("cluster_id").to_dict(orient="index")
    relation_cluster_pairs_df = build_candidate_cluster_pairs(
        artifacts.clusters_df,
        artifacts.relation_candidates_df if not artifacts.relation_candidates_df.empty else artifacts.relation_edges_df,
        exclude_noise=exclude_noise,
    )
    if relation_cluster_pairs_df.empty:
        return pd.DataFrame()

    rows: List[dict] = []
    member_case_counts = (
        member_df.groupby(["cluster_id", "case_name"]).size().rename("case_count").reset_index()
        if not member_df.empty
        else pd.DataFrame(columns=["cluster_id", "case_name", "case_count"])
    )
    case_count_lookup: Dict[int, Dict[str, int]] = {}
    for cluster_id, group in member_case_counts.groupby("cluster_id", sort=True):
        case_count_lookup[int(cluster_id)] = {
            str(row.case_name): int(row.case_count)
            for row in group.itertuples(index=False)
        }

    grouped = relation_cluster_pairs_df.groupby(["left_cluster_id", "right_cluster_id"], sort=True)
    for (left_cluster_id, right_cluster_id), group in grouped:
        left_stats = cluster_stats_lookup.get(int(left_cluster_id))
        right_stats = cluster_stats_lookup.get(int(right_cluster_id))
        if left_stats is None or right_stats is None:
            continue

        relation_scores = _safe_numeric(group["relation_score"]).to_numpy(dtype=float)
        sorted_group = group.assign(_relation_sort=_safe_numeric(group["relation_score"])).sort_values(
            by="_relation_sort",
            ascending=False,
            kind="stable",
        )
        cross_edge_count = int(len(group))
        kept_edge_count = int(group["kept_edge"].astype(bool).sum()) if "kept_edge" in group.columns else cross_edge_count
        strong_edge_count = int((group.get("edge_type", pd.Series("", index=group.index)).astype(str) == "strong").sum())
        bridge_edge_count = int((group.get("edge_type", pd.Series("", index=group.index)).astype(str) == "bridge").sum())

        feature_row: Dict[str, object] = {
            "split": artifacts.split_name,
            "left_cluster_id": int(left_cluster_id),
            "right_cluster_id": int(right_cluster_id),
            "cross_edge_count": cross_edge_count,
            "kept_edge_count": kept_edge_count,
            "strong_edge_count": strong_edge_count,
            "bridge_edge_count": bridge_edge_count,
            "kept_edge_rate": float(kept_edge_count / max(cross_edge_count, 1)),
            "gate_pass_rate": float(group.get("gate_pass", pd.Series(True, index=group.index)).astype(bool).mean()),
        }

        for metric_name in PAIR_EDGE_METRIC_COLUMNS:
            values = _safe_numeric(group.get(metric_name, pd.Series(0.0, index=group.index))).to_numpy(dtype=float)
            feature_row[f"{metric_name}_mean"] = float(values.mean()) if values.size else 0.0
            feature_row[f"{metric_name}_max"] = float(values.max()) if values.size else 0.0
            feature_row[f"{metric_name}_median"] = float(np.median(values)) if values.size else 0.0
            feature_row[f"{metric_name}_std"] = float(values.std(ddof=0)) if values.size > 1 else 0.0
            top_sorted_values = _safe_numeric(sorted_group.get(metric_name, pd.Series(0.0, index=sorted_group.index))).to_numpy(dtype=float)
            feature_row[f"{metric_name}_top3_mean"] = _topk_mean(top_sorted_values, k=3)

        feature_row["cluster_size_min"] = float(min(left_stats["cluster_size"], right_stats["cluster_size"]))
        feature_row["cluster_size_max"] = float(max(left_stats["cluster_size"], right_stats["cluster_size"]))
        feature_row["cluster_size_ratio"] = float(
            feature_row["cluster_size_min"] / max(feature_row["cluster_size_max"], 1.0)
        )
        feature_row["cluster_size_abs_diff"] = float(abs(left_stats["cluster_size"] - right_stats["cluster_size"]))
        feature_row["detection_mean_abs_diff"] = float(abs(left_stats["detection_mean"] - right_stats["detection_mean"]))
        feature_row["detection_max_abs_diff"] = float(abs(left_stats["detection_max"] - right_stats["detection_max"]))
        feature_row["dominant_case_share_min"] = float(min(left_stats["dominant_case_share"], right_stats["dominant_case_share"]))
        feature_row["dominant_case_share_gap"] = float(abs(left_stats["dominant_case_share"] - right_stats["dominant_case_share"]))
        feature_row["benign_share_max"] = float(max(left_stats["benign_share"], right_stats["benign_share"]))
        feature_row["benign_share_sum"] = float(left_stats["benign_share"] + right_stats["benign_share"])
        feature_row["same_dominant_chain"] = float(left_stats["dominant_chain"] == right_stats["dominant_chain"] and left_stats["dominant_chain"] != "")
        feature_row["same_dominant_asset"] = float(left_stats["dominant_asset"] == right_stats["dominant_asset"] and left_stats["dominant_asset"] != "")
        feature_row["same_dominant_pool"] = float(left_stats["dominant_pool"] == right_stats["dominant_pool"] and left_stats["dominant_pool"] != "")
        feature_row["same_dominant_role"] = float(left_stats["dominant_role"] == right_stats["dominant_role"] and left_stats["dominant_role"] != "")

        left_start = float(left_stats["seed_time_min"]) if np.isfinite(left_stats["seed_time_min"]) else np.nan
        left_end = float(left_stats["seed_time_max"]) if np.isfinite(left_stats["seed_time_max"]) else np.nan
        right_start = float(right_stats["seed_time_min"]) if np.isfinite(right_stats["seed_time_min"]) else np.nan
        right_end = float(right_stats["seed_time_max"]) if np.isfinite(right_stats["seed_time_max"]) else np.nan
        if np.isfinite(left_start) and np.isfinite(left_end) and np.isfinite(right_start) and np.isfinite(right_end):
            overlap_seconds = min(left_end, right_end) - max(left_start, right_start)
            feature_row["time_window_overlap_hours"] = float(max(overlap_seconds, 0.0) / 3600.0)
            if overlap_seconds >= 0.0:
                time_gap_hours = 0.0
            else:
                time_gap_hours = float(max(right_start - left_end, left_start - right_end, 0.0) / 3600.0)
            feature_row["time_window_gap_hours"] = time_gap_hours
            feature_row["time_window_overlap_flag"] = float(overlap_seconds >= 0.0)
        else:
            feature_row["time_window_overlap_hours"] = 0.0
            feature_row["time_window_gap_hours"] = 0.0
            feature_row["time_window_overlap_flag"] = 0.0

        for column in CLUSTER_SIGNATURE_COLUMNS:
            left_key = f"{column}_mean"
            right_key = f"{column}_mean"
            if left_key in left_stats and right_key in right_stats:
                feature_row[f"{column}_mean_abs_diff"] = float(abs(left_stats[left_key] - right_stats[right_key]))

        left_case_counts = case_count_lookup.get(int(left_cluster_id), {})
        right_case_counts = case_count_lookup.get(int(right_cluster_id), {})
        merged_case_counts: Dict[str, int] = {}
        for case_name, case_count in left_case_counts.items():
            merged_case_counts[str(case_name)] = merged_case_counts.get(str(case_name), 0) + int(case_count)
        for case_name, case_count in right_case_counts.items():
            merged_case_counts[str(case_name)] = merged_case_counts.get(str(case_name), 0) + int(case_count)
        merged_total = int(sum(merged_case_counts.values()))
        if merged_case_counts:
            merged_major_case_name = max(merged_case_counts.items(), key=lambda item: (item[1], item[0]))[0]
            merged_major_case_count = int(merged_case_counts[merged_major_case_name])
            merged_major_case_share = float(merged_major_case_count / max(merged_total, 1))
        else:
            merged_major_case_name = ""
            merged_major_case_count = 0
            merged_major_case_share = 0.0
        feature_row["left_dominant_case_name"] = str(left_stats["dominant_case_name"])
        feature_row["right_dominant_case_name"] = str(right_stats["dominant_case_name"])
        feature_row["merged_major_case_name"] = str(merged_major_case_name)
        feature_row["merged_major_case_count"] = merged_major_case_count
        feature_row["merged_major_case_share"] = merged_major_case_share
        feature_row["merge_label"] = int(
            (
                left_stats["dominant_case_name"] == right_stats["dominant_case_name"]
                and left_stats["dominant_case_name"] != ""
                and "benign" not in str(left_stats["dominant_case_name"]).lower()
                and merged_major_case_share >= float(purity_threshold)
            )
        )
        rows.append(feature_row)

    return pd.DataFrame(rows).sort_values(
        by=["cross_edge_count", "relation_score_top3_mean", "left_cluster_id", "right_cluster_id"],
        ascending=[False, False, True, True],
        kind="stable",
    ).reset_index(drop=True)


def default_merge_feature_columns(cluster_pair_df: pd.DataFrame) -> List[str]:
    excluded = {
        "split",
        "left_cluster_id",
        "right_cluster_id",
        "left_dominant_case_name",
        "right_dominant_case_name",
        "merged_major_case_name",
        "merged_major_case_count",
        "merged_major_case_share",
        "merge_label",
    } | LABEL_DERIVED_MERGE_FEATURE_COLUMNS
    feature_columns = []
    for column in cluster_pair_df.columns:
        if column in excluded:
            continue
        numeric = pd.to_numeric(cluster_pair_df[column], errors="coerce")
        if numeric.notna().any():
            feature_columns.append(column)
    return feature_columns


def _make_backend(name: str, *, random_state: int) -> Tuple[str, object]:
    resolved = str(name or "lightgbm").strip().lower()
    if resolved == "lightgbm" and LGBMClassifier is not None:
        return resolved, LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=int(random_state),
            n_jobs=1,
            verbosity=-1,
        )
    if resolved in {"lightgbm", "hgb", "hist_gradient_boosting"}:
        return "hist_gradient_boosting", HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=6,
            max_iter=300,
            min_samples_leaf=10,
            random_state=int(random_state),
        )
    return "logistic_regression", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=int(random_state),
    )


def train_merge_scorer(
    *,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: Sequence[str],
    backend: str = "lightgbm",
    random_state: int = 42,
) -> MergeTrainingResult:
    resolved_columns = [
        str(column)
        for column in feature_columns
        if str(column) not in LABEL_DERIVED_MERGE_FEATURE_COLUMNS
    ]
    if not resolved_columns:
        raise ValueError("feature_columns must not be empty")

    x_train = train_df.loc[:, resolved_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y_train = pd.to_numeric(train_df["merge_label"], errors="coerce").fillna(0).astype(int).to_numpy(dtype=int)
    x_val = val_df.loc[:, resolved_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y_val = pd.to_numeric(val_df["merge_label"], errors="coerce").fillna(0).astype(int).to_numpy(dtype=int)

    backend_name, estimator = _make_backend(backend, random_state=int(random_state))
    scaler: Optional[StandardScaler] = None
    if backend_name == "logistic_regression":
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_val = scaler.transform(x_val)

    estimator.fit(x_train, y_train)
    if hasattr(estimator, "predict_proba"):
        val_scores = estimator.predict_proba(x_val)[:, 1]
    else:  # pragma: no cover - compatibility fallback
        val_scores = _sigmoid(np.asarray(estimator.decision_function(x_val), dtype=float))

    validation_metrics = {
        "average_precision": None,
        "roc_auc": None,
    }
    if len(np.unique(y_val)) >= 2:
        validation_metrics["average_precision"] = float(average_precision_score(y_val, val_scores))
        validation_metrics["roc_auc"] = float(roc_auc_score(y_val, val_scores))

    thresholds = np.linspace(0.30, 0.90, 61)
    best_threshold = 0.75
    best_f1 = -1.0
    for threshold in thresholds.tolist():
        predictions = (val_scores >= float(threshold)).astype(int)
        tp = int(((predictions == 1) & (y_val == 1)).sum())
        fp = int(((predictions == 1) & (y_val == 0)).sum())
        fn = int(((predictions == 0) & (y_val == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        if precision + recall == 0.0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    validation_metrics["best_f1_threshold"] = best_threshold
    validation_metrics["best_f1"] = best_f1

    return MergeTrainingResult(
        model=estimator,
        scaler=scaler,
        feature_columns=resolved_columns,
        backend=backend_name,
        validation_metrics=validation_metrics,
        threshold=float(best_threshold),
    )


def predict_merge_scores(
    model_result: MergeTrainingResult,
    cluster_pair_df: pd.DataFrame,
) -> np.ndarray:
    x = cluster_pair_df.loc[:, model_result.feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if model_result.scaler is not None:
        x = model_result.scaler.transform(x)
    if hasattr(model_result.model, "predict_proba"):
        scores = model_result.model.predict_proba(x)[:, 1]
    else:  # pragma: no cover - compatibility fallback
        scores = _sigmoid(np.asarray(model_result.model.decision_function(x), dtype=float))
    return np.asarray(scores, dtype=np.float32)


class _UnionFind:
    def __init__(self, items: Iterable[int]) -> None:
        self.parent = {int(item): int(item) for item in items}
        self.rank = {int(item): 0 for item in items}

    def find(self, item: int) -> int:
        item = int(item)
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: int, right: int) -> bool:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return False
        left_rank = self.rank[left_root]
        right_rank = self.rank[right_root]
        if left_rank < right_rank:
            self.parent[left_root] = right_root
        elif left_rank > right_rank:
            self.parent[right_root] = left_root
        else:
            self.parent[right_root] = left_root
            self.rank[left_root] += 1
        return True


def greedy_merge_clusters(
    *,
    clusters_df: pd.DataFrame,
    cluster_pair_df: pd.DataFrame,
    merge_threshold: float,
    min_cross_edges: int = 2,
    min_top3_relation: float = 0.65,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cluster_ids = sorted(set(pd.to_numeric(clusters_df["cluster_id"], errors="coerce").fillna(-1).astype(int).tolist()))
    uf = _UnionFind(cluster_ids)
    decisions: List[dict] = []
    ordered_pairs = cluster_pair_df.sort_values(
        by=["merge_score", "cross_edge_count", "relation_score_top3_mean"],
        ascending=[False, False, False],
        kind="stable",
    ).reset_index(drop=True)
    for row in ordered_pairs.itertuples(index=False):
        left_cluster_id = int(row.left_cluster_id)
        right_cluster_id = int(row.right_cluster_id)
        current_left = uf.find(left_cluster_id)
        current_right = uf.find(right_cluster_id)
        accepted = False
        reason = ""
        if current_left == current_right:
            reason = "already_merged"
        elif float(row.merge_score) < float(merge_threshold):
            reason = "below_merge_threshold"
        elif int(row.cross_edge_count) < int(min_cross_edges):
            reason = "insufficient_cross_edges"
        elif float(row.relation_score_top3_mean) < float(min_top3_relation):
            reason = "weak_top3_relation"
        else:
            accepted = uf.union(current_left, current_right)
            reason = "accepted" if accepted else "already_merged"
        decisions.append(
            {
                "left_cluster_id": left_cluster_id,
                "right_cluster_id": right_cluster_id,
                "merge_score": float(row.merge_score),
                "cross_edge_count": int(row.cross_edge_count),
                "relation_score_top3_mean": float(row.relation_score_top3_mean),
                "accepted": bool(accepted),
                "reason": reason,
            }
        )

    assignments = clusters_df.copy()
    assignments["cluster_id"] = pd.to_numeric(assignments["cluster_id"], errors="coerce").fillna(-1).astype(int)
    assignments["merged_cluster_root"] = assignments["cluster_id"].map(lambda value: uf.find(int(value)))
    compact_lookup = {
        root: new_index
        for new_index, root in enumerate(sorted(assignments["merged_cluster_root"].unique().tolist()))
    }
    assignments["merged_cluster_id"] = assignments["merged_cluster_root"].map(compact_lookup).astype(int)
    return assignments, pd.DataFrame(decisions)


def evaluate_cluster_assignments(
    assignments_df: pd.DataFrame,
    *,
    predictions_df: pd.DataFrame,
    cluster_column: str,
) -> Dict[str, object]:
    merged = assignments_df.loc[:, ["sample_id", cluster_column]].merge(
        predictions_df.loc[:, ["sample_id", "case_name"]],
        on="sample_id",
        how="left",
    )
    merged["case_name"] = merged["case_name"].astype(str)
    merged["is_noise"] = False
    composition_df = build_cluster_case_composition(
        merged.rename(columns={cluster_column: "cluster_id"}),
        case_column="case_name",
        cluster_column="cluster_id",
        noise_column="is_noise",
    )
    cluster_summary_df = build_cluster_summary(
        composition_df,
        case_column="case_name",
        cluster_column="cluster_id",
        noise_column="is_noise",
    )
    fragmentation_df = build_case_fragmentation_summary(
        merged.rename(columns={cluster_column: "cluster_id"}),
        case_column="case_name",
        cluster_column="cluster_id",
        noise_column="is_noise",
    )
    discovery_df = build_case_discovery_multi_cluster_summary(
        reference_df=predictions_df,
        composition_df=composition_df,
        cluster_summary_df=cluster_summary_df,
        case_column="case_name",
        cluster_column="cluster_id",
        noise_column="is_noise",
    )
    true_labels = merged["case_name"].astype(str).to_numpy()
    predicted_labels = pd.to_numeric(merged[cluster_column], errors="coerce").fillna(-1).astype(int).to_numpy()
    valid_mask = ~pd.Series(true_labels).str.contains("benign", case=False, na=False).to_numpy()
    valid_true = true_labels[valid_mask]
    valid_pred = predicted_labels[valid_mask]
    case_label_count = int(pd.Series(valid_true).nunique()) if len(valid_true) > 0 else 0
    valid_cluster_count = int(pd.Series(valid_pred).nunique()) if len(valid_pred) > 0 else 0
    metrics = {
        "cluster_count": valid_cluster_count,
        "avg_cluster_size": float(pd.Series(predicted_labels[valid_mask]).value_counts().mean()) if np.any(valid_mask) else 0.0,
        "median_cluster_size": float(pd.Series(predicted_labels[valid_mask]).value_counts().median()) if np.any(valid_mask) else 0.0,
        "max_cluster_size": float(pd.Series(predicted_labels[valid_mask]).value_counts().max()) if np.any(valid_mask) else 0.0,
        "mean_major_case_share": float(cluster_summary_df["major_case_share"].mean()) if not cluster_summary_df.empty else 0.0,
        "mean_second_case_share": float(cluster_summary_df["second_case_share"].mean()) if not cluster_summary_df.empty else 0.0,
        "mean_benign_share": float(cluster_summary_df["benign_share"].mean()) if not cluster_summary_df.empty else 0.0,
        "mixed_cluster_ratio": float(cluster_summary_df["is_mixed_cluster"].astype(float).mean()) if not cluster_summary_df.empty else 0.0,
        "purity": None,
        "homogeneity": None,
        "ari": None,
        "nmi": None,
        "ami": None,
        "best_cluster_coverage": float(fragmentation_df["best_cluster_coverage"].mean()) if not fragmentation_df.empty else 0.0,
        "mean_top3_cluster_coverage": float(fragmentation_df["top3_cluster_coverage"].mean()) if not fragmentation_df.empty else 0.0,
        "mean_top5_cluster_coverage": float(fragmentation_df["top5_cluster_coverage"].mean()) if not fragmentation_df.empty else 0.0,
        "mean_top10_cluster_coverage": float(fragmentation_df["top10_cluster_coverage"].mean()) if not fragmentation_df.empty else 0.0,
        "mean_fragmentation_index": float(fragmentation_df["fragmentation_index"].mean()) if not fragmentation_df.empty else 0.0,
        "near_full_recovery_rate_at_95_3": float(fragmentation_df["near_full_recovery_at_3_95"].mean()) if not fragmentation_df.empty else 0.0,
        "near_full_recovery_rate_at_95_5": float(fragmentation_df["near_full_recovery_at_5_95"].mean()) if not fragmentation_df.empty else 0.0,
        "near_full_recovery_rate_at_95_10": float(fragmentation_df["near_full_recovery_at_10_95"].mean()) if not fragmentation_df.empty else 0.0,
        "cluster_precision_at_1": float(discovery_df["cluster_precision_at_1"].mean()) if not discovery_df.empty else 0.0,
        "cluster_precision_at_3": float(discovery_df["cluster_precision_at_3"].mean()) if not discovery_df.empty else 0.0,
        "cluster_precision_at_5": float(discovery_df["cluster_precision_at_5"].mean()) if not discovery_df.empty else 0.0,
        "cluster_precision_at_10": float(discovery_df["cluster_precision_at_10"].mean()) if not discovery_df.empty else 0.0,
    }
    if len(valid_true) > 0:
        from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, homogeneity_score, normalized_mutual_info_score

        from mixguard.eval.purity_utils import _cluster_purity_score

        metrics["purity"] = float(_cluster_purity_score(valid_true, valid_pred))
        metrics["homogeneity"] = float(homogeneity_score(valid_true, valid_pred))
        if case_label_count >= 2 and valid_cluster_count >= 2:
            metrics["ari"] = float(adjusted_rand_score(valid_true, valid_pred))
            metrics["nmi"] = float(normalized_mutual_info_score(valid_true, valid_pred))
            metrics["ami"] = float(adjusted_mutual_info_score(valid_true, valid_pred))
    return {
        "metrics": metrics,
        "composition_df": composition_df,
        "cluster_summary_df": cluster_summary_df,
        "fragmentation_df": fragmentation_df,
        "discovery_df": discovery_df,
    }
