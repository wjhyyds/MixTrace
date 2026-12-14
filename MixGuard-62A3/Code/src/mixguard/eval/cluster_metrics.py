from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd


def build_cluster_case_composition(
    clusters_df: pd.DataFrame,
    *,
    case_column: str = "case_name",
    cluster_column: str = "cluster_id",
    noise_column: str = "is_noise",
) -> pd.DataFrame:
    if clusters_df.empty:
        return pd.DataFrame(
            columns=[
                cluster_column,
                "cluster_size",
                case_column,
                "case_count",
                "case_share",
                "is_major_case",
                noise_column,
            ]
        )

    indexed = clusters_df.copy()
    indexed[case_column] = indexed.get(case_column, pd.Series("", index=indexed.index)).astype(str)
    indexed[cluster_column] = pd.to_numeric(indexed[cluster_column], errors="coerce").fillna(-1).astype(int)
    indexed[noise_column] = indexed.get(noise_column, pd.Series(False, index=indexed.index)).astype(bool)

    cluster_sizes = indexed.groupby(cluster_column).size().rename("cluster_size")
    composition = (
        indexed.groupby([cluster_column, case_column], dropna=False)
        .size()
        .rename("case_count")
        .reset_index()
        .merge(cluster_sizes.reset_index(), on=cluster_column, how="left")
    )
    composition["case_share"] = composition["case_count"] / composition["cluster_size"].clip(lower=1)
    composition["rank_within_cluster"] = composition.groupby(cluster_column)["case_count"].rank(method="first", ascending=False)
    composition["is_major_case"] = composition["rank_within_cluster"] == 1
    cluster_noise = indexed.groupby(cluster_column)[noise_column].max().rename(noise_column).reset_index()
    composition = composition.merge(cluster_noise, on=cluster_column, how="left")
    return composition.sort_values(
        by=[cluster_column, "case_count", case_column],
        ascending=[True, False, True],
        kind="stable",
    ).reset_index(drop=True)


def build_cluster_summary(
    composition_df: pd.DataFrame,
    *,
    case_column: str = "case_name",
    cluster_column: str = "cluster_id",
    noise_column: str = "is_noise",
) -> pd.DataFrame:
    if composition_df.empty:
        return pd.DataFrame(
            columns=[
                cluster_column,
                "cluster_size",
                "major_case_name",
                "major_case_count",
                "major_case_share",
                "second_case_name",
                "second_case_count",
                "second_case_share",
                "benign_count",
                "benign_share",
                noise_column,
                "is_mixed_cluster",
                "mix_entropy",
                "dominance_gap",
            ]
        )

    rows = []
    for cluster_id, group in composition_df.groupby(cluster_column, sort=True):
        ordered = group.sort_values(by=["case_count", case_column], ascending=[False, True], kind="stable").reset_index(drop=True)
        cluster_size = int(ordered["cluster_size"].iloc[0])
        major = ordered.iloc[0]
        second = ordered.iloc[1] if len(ordered) > 1 else None
        probabilities = np.asarray(ordered["case_share"].to_numpy(dtype=float), dtype=float)
        valid = probabilities[probabilities > 0]
        entropy = float(-np.sum(valid * np.log2(valid))) if valid.size else 0.0
        benign_mask = ordered[case_column].astype(str).str.contains("benign", case=False, na=False)
        benign_count = int(ordered.loc[benign_mask, "case_count"].sum()) if benign_mask.any() else 0
        rows.append(
            {
                cluster_column: int(cluster_id),
                "cluster_size": cluster_size,
                "major_case_name": str(major[case_column]),
                "major_case_count": int(major["case_count"]),
                "major_case_share": float(major["case_share"]),
                "second_case_name": "" if second is None else str(second[case_column]),
                "second_case_count": 0 if second is None else int(second["case_count"]),
                "second_case_share": 0.0 if second is None else float(second["case_share"]),
                "benign_count": benign_count,
                "benign_share": float(benign_count / max(cluster_size, 1)),
                noise_column: bool(ordered[noise_column].iloc[0]),
                "is_mixed_cluster": bool(len(ordered) > 1),
                "mix_entropy": entropy,
                "dominance_gap": float(major["case_share"] - (0.0 if second is None else float(second["case_share"]))),
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["cluster_size", "major_case_share", cluster_column],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def build_case_fragmentation_summary(
    clusters_df: pd.DataFrame,
    *,
    case_column: str = "case_name",
    cluster_column: str = "cluster_id",
    noise_column: str = "is_noise",
) -> pd.DataFrame:
    if clusters_df.empty:
        return pd.DataFrame(
            columns=[
                case_column,
                "sample_count",
                "cluster_count",
                "largest_cluster_size",
                "largest_cluster_share",
                "best_cluster_coverage",
                "cluster_recall_at_1",
                "cluster_recall_at_3",
                "cluster_recall_at_5",
                "cluster_recall_at_10",
                "cluster_hit_at_1",
                "cluster_hit_at_3",
                "cluster_hit_at_5",
                "cluster_hit_at_10",
                "top3_cluster_coverage",
                "top5_cluster_coverage",
                "top10_cluster_coverage",
                "near_full_recovery_at_3_95",
                "near_full_recovery_at_5_95",
                "near_full_recovery_at_10_95",
                "noise_count",
                "noise_share",
                "avg_cluster_size",
                "median_cluster_size",
                "max_cluster_size",
                "fragmentation_index",
            ]
        )

    indexed = clusters_df.copy()
    indexed[case_column] = indexed.get(case_column, pd.Series("", index=indexed.index)).astype(str)
    indexed = indexed.loc[~indexed[case_column].str.contains("benign", case=False, na=False)].copy()
    indexed[cluster_column] = pd.to_numeric(indexed[cluster_column], errors="coerce").fillna(-1).astype(int)
    indexed[noise_column] = indexed.get(noise_column, pd.Series(False, index=indexed.index)).astype(bool)
    rows = []
    for case_name, group in indexed.groupby(case_column, sort=True):
        cluster_sizes = group.groupby(cluster_column).size().sort_values(ascending=False)
        non_noise_sizes = cluster_sizes.loc[cluster_sizes.index >= 0]
        sample_count = int(len(group))
        largest_cluster_size = int(non_noise_sizes.iloc[0]) if not non_noise_sizes.empty else 0
        top3_coverage = int(non_noise_sizes.head(3).sum()) if not non_noise_sizes.empty else 0
        top5_coverage = int(non_noise_sizes.head(5).sum()) if not non_noise_sizes.empty else 0
        top10_coverage = int(non_noise_sizes.head(10).sum()) if not non_noise_sizes.empty else 0
        noise_count = int(group[noise_column].sum())
        rows.append(
            {
                case_column: str(case_name),
                "sample_count": sample_count,
                "cluster_count": int(non_noise_sizes.shape[0]),
                "largest_cluster_size": largest_cluster_size,
                "largest_cluster_share": float(largest_cluster_size / max(sample_count, 1)),
                "best_cluster_coverage": float(largest_cluster_size / max(sample_count, 1)),
                "cluster_recall_at_1": float(largest_cluster_size / max(sample_count, 1)),
                "cluster_recall_at_3": float(top3_coverage / max(sample_count, 1)),
                "cluster_recall_at_5": float(top5_coverage / max(sample_count, 1)),
                "cluster_recall_at_10": float(top10_coverage / max(sample_count, 1)),
                "cluster_hit_at_1": float(largest_cluster_size > 0),
                "cluster_hit_at_3": float(top3_coverage > 0),
                "cluster_hit_at_5": float(top5_coverage > 0),
                "cluster_hit_at_10": float(top10_coverage > 0),
                "top3_cluster_coverage": float(top3_coverage / max(sample_count, 1)),
                "top5_cluster_coverage": float(top5_coverage / max(sample_count, 1)),
                "top10_cluster_coverage": float(top10_coverage / max(sample_count, 1)),
                "near_full_recovery_at_3_95": float((top3_coverage / max(sample_count, 1)) >= 0.95),
                "near_full_recovery_at_5_95": float((top5_coverage / max(sample_count, 1)) >= 0.95),
                "near_full_recovery_at_10_95": float((top10_coverage / max(sample_count, 1)) >= 0.95),
                "noise_count": noise_count,
                "noise_share": float(noise_count / max(sample_count, 1)),
                "avg_cluster_size": float(non_noise_sizes.mean()) if not non_noise_sizes.empty else 0.0,
                "median_cluster_size": float(non_noise_sizes.median()) if not non_noise_sizes.empty else 0.0,
                "max_cluster_size": float(non_noise_sizes.max()) if not non_noise_sizes.empty else 0.0,
                "fragmentation_index": float(1.0 - (largest_cluster_size / max(sample_count, 1))),
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=["fragmentation_index", "sample_count", case_column],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def build_suspicious_pool_coverage(
    predictions_df: pd.DataFrame,
    *,
    case_column: str = "case_name",
    label_column: str = "label",
    suspicious_column: str = "predicted_suspicious",
    score_column: str = "detection_score",
) -> pd.DataFrame:
    if predictions_df.empty:
        return pd.DataFrame(
            columns=[
                case_column,
                "total_test_samples",
                "total_positive_samples",
                "suspicious_pool_samples",
                "suspicious_positive_samples",
                "pool_recall",
                "pool_precision",
                "mean_detection_score",
                "p50_detection_score",
                "p90_detection_score",
            ]
        )

    indexed = predictions_df.copy()
    indexed[case_column] = indexed.get(case_column, pd.Series("", index=indexed.index)).astype(str)
    indexed[label_column] = pd.to_numeric(indexed.get(label_column), errors="coerce").fillna(0).astype(int)
    indexed[suspicious_column] = indexed.get(suspicious_column, pd.Series(False, index=indexed.index)).astype(bool)
    indexed[score_column] = pd.to_numeric(indexed.get(score_column), errors="coerce").fillna(0.0).astype(float)

    rows = []
    for case_name, group in indexed.groupby(case_column, sort=True):
        total_count = int(len(group))
        suspicious_count = int(group[suspicious_column].sum())
        positive_count = int(group[label_column].sum())
        suspicious_positive_count = int(group.loc[group[suspicious_column], label_column].sum())
        rows.append(
            {
                case_column: str(case_name),
                "total_test_samples": total_count,
                "total_positive_samples": positive_count,
                "suspicious_pool_samples": suspicious_count,
                "suspicious_positive_samples": suspicious_positive_count,
                "pool_recall": float(suspicious_positive_count / max(positive_count, 1)),
                "pool_precision": float(suspicious_positive_count / max(suspicious_count, 1)),
                "mean_detection_score": float(group[score_column].mean()),
                "p50_detection_score": float(group[score_column].median()),
                "p90_detection_score": float(group[score_column].quantile(0.9)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=["pool_recall", "suspicious_pool_samples", case_column],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def build_case_discovery_multi_cluster_summary(
    *,
    reference_df: pd.DataFrame,
    composition_df: pd.DataFrame,
    cluster_summary_df: pd.DataFrame,
    case_column: str = "case_name",
    cluster_column: str = "cluster_id",
    noise_column: str = "is_noise",
) -> pd.DataFrame:
    if reference_df.empty:
        return pd.DataFrame(
            columns=[
                case_column,
                "total_case_samples",
                "discovered_case_samples",
                "discovered_cluster_count",
                "best_cluster_id",
                "best_cluster_size",
                "best_cluster_precision",
                "best_cluster_coverage",
                "best_cluster_benign_share",
                "top1_cluster_coverage",
                "top3_cluster_coverage",
                "top5_cluster_coverage",
                "top10_cluster_coverage",
                "cumulative_case_coverage",
                "cluster_hit_at_1",
                "cluster_hit_at_3",
                "cluster_hit_at_5",
                "cluster_hit_at_10",
                "cluster_recall_at_1",
                "cluster_recall_at_3",
                "cluster_recall_at_5",
                "cluster_recall_at_10",
                "cluster_precision_at_1",
                "cluster_precision_at_3",
                "cluster_precision_at_5",
                "cluster_precision_at_10",
                "near_full_recovery_at_95_3",
                "near_full_recovery_at_95_5",
                "near_full_recovery_at_95_10",
                "weighted_cluster_precision",
                "aggregate_precision",
                "benign_contamination_rate",
            ]
        )

    reference = reference_df.copy()
    reference[case_column] = reference.get(case_column, pd.Series("", index=reference.index)).astype(str)
    reference = reference.loc[~reference[case_column].str.contains("benign", case=False, na=False)].copy()
    if reference.empty:
        return pd.DataFrame()

    if composition_df.empty:
        total_sizes = reference.groupby(case_column).size()
        rows = []
        for case_name, total_case_samples in total_sizes.items():
            rows.append(
                {
                    case_column: str(case_name),
                    "total_case_samples": int(total_case_samples),
                    "discovered_case_samples": 0,
                    "discovered_cluster_count": 0,
                    "best_cluster_id": -1,
                    "best_cluster_size": 0,
                    "best_cluster_precision": 0.0,
                    "best_cluster_coverage": 0.0,
                    "best_cluster_benign_share": 0.0,
                    "top1_cluster_coverage": 0.0,
                    "top3_cluster_coverage": 0.0,
                    "top5_cluster_coverage": 0.0,
                    "top10_cluster_coverage": 0.0,
                    "cumulative_case_coverage": 0.0,
                    "cluster_hit_at_1": 0.0,
                    "cluster_hit_at_3": 0.0,
                    "cluster_hit_at_5": 0.0,
                    "cluster_hit_at_10": 0.0,
                    "cluster_recall_at_1": 0.0,
                    "cluster_recall_at_3": 0.0,
                    "cluster_recall_at_5": 0.0,
                    "cluster_recall_at_10": 0.0,
                    "cluster_precision_at_1": 0.0,
                    "cluster_precision_at_3": 0.0,
                    "cluster_precision_at_5": 0.0,
                    "cluster_precision_at_10": 0.0,
                    "near_full_recovery_at_95_3": 0.0,
                    "near_full_recovery_at_95_5": 0.0,
                    "near_full_recovery_at_95_10": 0.0,
                    "weighted_cluster_precision": 0.0,
                    "aggregate_precision": 0.0,
                    "benign_contamination_rate": 0.0,
                }
            )
        return pd.DataFrame(rows)

    composition = composition_df.copy()
    composition = composition.loc[~composition[case_column].astype(str).str.contains("benign", case=False, na=False)].copy()
    composition = composition.loc[~composition[noise_column].astype(bool)].copy()

    cluster_summary = cluster_summary_df.copy() if not cluster_summary_df.empty else pd.DataFrame(
        columns=[cluster_column, "cluster_size", "benign_count", "benign_share"]
    )
    cluster_summary[cluster_column] = pd.to_numeric(cluster_summary.get(cluster_column), errors="coerce").fillna(-1).astype(int)

    rows = []
    total_sizes = reference.groupby(case_column).size()
    for case_name, total_case_samples in total_sizes.items():
        related = composition.loc[composition[case_column].astype(str) == str(case_name)].copy()
        related = related.sort_values(
            by=["case_count", "case_share", "cluster_size", cluster_column],
            ascending=[False, False, False, True],
            kind="stable",
        ).reset_index(drop=True)

        discovered_case_samples = int(related["case_count"].sum()) if not related.empty else 0
        discovered_cluster_count = int(len(related))
        if related.empty:
            rows.append(
                {
                    case_column: str(case_name),
                    "total_case_samples": int(total_case_samples),
                    "discovered_case_samples": 0,
                    "discovered_cluster_count": 0,
                    "best_cluster_id": -1,
                    "best_cluster_size": 0,
                    "best_cluster_precision": 0.0,
                    "best_cluster_coverage": 0.0,
                    "best_cluster_benign_share": 0.0,
                    "top1_cluster_coverage": 0.0,
                    "top3_cluster_coverage": 0.0,
                    "top5_cluster_coverage": 0.0,
                    "top10_cluster_coverage": 0.0,
                    "cumulative_case_coverage": 0.0,
                    "cluster_hit_at_1": 0.0,
                    "cluster_hit_at_3": 0.0,
                    "cluster_hit_at_5": 0.0,
                    "cluster_hit_at_10": 0.0,
                    "cluster_recall_at_1": 0.0,
                    "cluster_recall_at_3": 0.0,
                    "cluster_recall_at_5": 0.0,
                    "cluster_recall_at_10": 0.0,
                    "cluster_precision_at_1": 0.0,
                    "cluster_precision_at_3": 0.0,
                    "cluster_precision_at_5": 0.0,
                    "cluster_precision_at_10": 0.0,
                    "near_full_recovery_at_95_3": 0.0,
                    "near_full_recovery_at_95_5": 0.0,
                    "near_full_recovery_at_95_10": 0.0,
                    "weighted_cluster_precision": 0.0,
                    "aggregate_precision": 0.0,
                    "benign_contamination_rate": 0.0,
                }
            )
            continue

        cluster_sizes = related["cluster_size"].to_numpy(dtype=float)
        case_counts = related["case_count"].to_numpy(dtype=float)
        case_precisions = related["case_share"].to_numpy(dtype=float)
        top1_coverage = float(case_counts[:1].sum() / max(total_case_samples, 1))
        top3_coverage = float(case_counts[:3].sum() / max(total_case_samples, 1))
        top5_coverage = float(case_counts[:5].sum() / max(total_case_samples, 1))
        top10_coverage = float(case_counts[:10].sum() / max(total_case_samples, 1))
        top1_precision = float(case_precisions[:1].mean()) if len(case_precisions) >= 1 else 0.0
        top3_precision = float(case_precisions[: min(len(case_precisions), 3)].mean()) if len(case_precisions) >= 1 else 0.0
        top5_precision = float(case_precisions[: min(len(case_precisions), 5)].mean()) if len(case_precisions) >= 1 else 0.0
        top10_precision = float(case_precisions[: min(len(case_precisions), 10)].mean()) if len(case_precisions) >= 1 else 0.0

        best = related.iloc[0]
        best_cluster_id = int(best[cluster_column])
        best_benign_share = 0.0
        matched_cluster = cluster_summary.loc[cluster_summary[cluster_column] == best_cluster_id]
        if not matched_cluster.empty and "benign_share" in matched_cluster.columns:
            best_benign_share = float(matched_cluster["benign_share"].iloc[0])

        aggregate_cluster_size = float(cluster_sizes.sum())
        aggregate_precision = float(case_counts.sum() / max(aggregate_cluster_size, 1.0))
        weighted_precision = float(np.sum(case_counts * case_precisions) / max(case_counts.sum(), 1.0))
        benign_contamination_rate = 0.0
        if not matched_cluster.empty and "benign_count" in cluster_summary.columns:
            benign_total = float(
                cluster_summary.loc[
                    cluster_summary[cluster_column].isin(related[cluster_column].tolist()),
                    "benign_count",
                ].sum()
            )
            benign_contamination_rate = float(benign_total / max(aggregate_cluster_size, 1.0))

        rows.append(
            {
                case_column: str(case_name),
                "total_case_samples": int(total_case_samples),
                "discovered_case_samples": discovered_case_samples,
                "discovered_cluster_count": discovered_cluster_count,
                "best_cluster_id": best_cluster_id,
                "best_cluster_size": int(best["cluster_size"]),
                "best_cluster_precision": float(best["case_share"]),
                "best_cluster_coverage": float(best["case_count"] / max(total_case_samples, 1)),
                "best_cluster_benign_share": best_benign_share,
                "top1_cluster_coverage": top1_coverage,
                "top3_cluster_coverage": top3_coverage,
                "top5_cluster_coverage": top5_coverage,
                "top10_cluster_coverage": top10_coverage,
                "cumulative_case_coverage": float(case_counts.sum() / max(total_case_samples, 1)),
                "cluster_hit_at_1": float(top1_coverage > 0.0),
                "cluster_hit_at_3": float(top3_coverage > 0.0),
                "cluster_hit_at_5": float(top5_coverage > 0.0),
                "cluster_hit_at_10": float(top10_coverage > 0.0),
                "cluster_recall_at_1": top1_coverage,
                "cluster_recall_at_3": top3_coverage,
                "cluster_recall_at_5": top5_coverage,
                "cluster_recall_at_10": top10_coverage,
                "cluster_precision_at_1": top1_precision,
                "cluster_precision_at_3": top3_precision,
                "cluster_precision_at_5": top5_precision,
                "cluster_precision_at_10": top10_precision,
                "near_full_recovery_at_95_3": float(top3_coverage >= 0.95),
                "near_full_recovery_at_95_5": float(top5_coverage >= 0.95),
                "near_full_recovery_at_95_10": float(top10_coverage >= 0.95),
                "weighted_cluster_precision": weighted_precision,
                "aggregate_precision": aggregate_precision,
                "benign_contamination_rate": benign_contamination_rate,
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["cumulative_case_coverage", "aggregate_precision", case_column],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def build_case_discovery_threshold_summary(
    discovery_df: pd.DataFrame,
    *,
    coverage_column: str = "cumulative_case_coverage",
    precision_column: str = "aggregate_precision",
    thresholds: Sequence[tuple[float, float]] = (
        (0.30, 0.70),
        (0.50, 0.70),
        (0.50, 0.80),
        (0.70, 0.70),
        (0.70, 0.80),
        (0.70, 0.90),
    ),
) -> pd.DataFrame:
    if discovery_df.empty:
        return pd.DataFrame(
            columns=[
                "threshold_name",
                "coverage_threshold",
                "precision_threshold",
                "discovered_case_count",
                "total_case_count",
                "case_discovery_rate",
            ]
        )

    rows = []
    total_case_count = int(len(discovery_df))
    for coverage_threshold, precision_threshold in thresholds:
        coverage_threshold = float(coverage_threshold)
        precision_threshold = float(precision_threshold)
        discovered = discovery_df.loc[
            (pd.to_numeric(discovery_df.get(coverage_column), errors="coerce").fillna(0.0) >= coverage_threshold)
            & (pd.to_numeric(discovery_df.get(precision_column), errors="coerce").fillna(0.0) >= precision_threshold)
        ]
        rows.append(
            {
                "threshold_name": f"discovery_rate@{int(round(coverage_threshold * 100)):02d}/{int(round(precision_threshold * 100)):02d}",
                "coverage_threshold": coverage_threshold,
                "precision_threshold": precision_threshold,
                "discovered_case_count": int(len(discovered)),
                "total_case_count": total_case_count,
                "case_discovery_rate": float(len(discovered) / max(total_case_count, 1)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=["coverage_threshold", "precision_threshold"],
        ascending=[True, True],
        kind="stable",
    ).reset_index(drop=True)


def build_relation_edge_error_samples(
    candidate_pairs_df: pd.DataFrame,
    *,
    kept_edge_column: str = "kept_edge",
    left_case_column: str = "left_case_name",
    right_case_column: str = "right_case_name",
    top_n: int = 200,
) -> Dict[str, pd.DataFrame]:
    if candidate_pairs_df.empty:
        empty = pd.DataFrame()
        return {
            "false_positive": empty,
            "false_negative": empty,
        }

    indexed = candidate_pairs_df.copy()
    indexed[kept_edge_column] = indexed.get(kept_edge_column, pd.Series(False, index=indexed.index)).astype(bool)
    same_case = indexed[left_case_column].astype(str) == indexed[right_case_column].astype(str)
    false_positive = indexed.loc[indexed[kept_edge_column] & ~same_case].copy()
    false_negative = indexed.loc[~indexed[kept_edge_column] & same_case].copy()

    if "relation_score" in false_positive.columns:
        false_positive = false_positive.sort_values(by="relation_score", ascending=False, kind="stable")
    if "relation_score" in false_negative.columns:
        false_negative = false_negative.sort_values(by="relation_score", ascending=False, kind="stable")

    false_positive = false_positive.head(max(1, int(top_n))).reset_index(drop=True)
    false_negative = false_negative.head(max(1, int(top_n))).reset_index(drop=True)
    false_positive["error_type"] = "false_positive"
    false_negative["error_type"] = "false_negative"

    return {
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def build_benign_edge_error_summary(
    false_positive_df: pd.DataFrame,
    *,
    left_case_column: str = "left_case_name",
    right_case_column: str = "right_case_name",
    left_role_column: str = "left_role_type",
    right_role_column: str = "right_role_type",
) -> pd.DataFrame:
    if false_positive_df.empty:
        return pd.DataFrame(
            columns=[
                "benign_side",
                "other_case_name",
                left_role_column,
                right_role_column,
                "fp_count",
                "mean_embed_similarity",
                "mean_structure_similarity",
                "mean_time_similarity",
                "mean_relation_score",
            ]
        )

    indexed = false_positive_df.copy()
    left_benign = indexed[left_case_column].astype(str).str.contains("benign", case=False, na=False)
    right_benign = indexed[right_case_column].astype(str).str.contains("benign", case=False, na=False)
    indexed = indexed.loc[left_benign | right_benign].copy()
    if indexed.empty:
        return pd.DataFrame(
            columns=[
                "benign_side",
                "other_case_name",
                left_role_column,
                right_role_column,
                "fp_count",
                "mean_embed_similarity",
                "mean_structure_similarity",
                "mean_time_similarity",
                "mean_relation_score",
            ]
        )
    indexed["benign_side"] = np.where(left_benign.loc[indexed.index], "left", "right")
    indexed["other_case_name"] = np.where(
        indexed["benign_side"] == "left",
        indexed[right_case_column].astype(str),
        indexed[left_case_column].astype(str),
    )
    summary = (
        indexed.groupby(["benign_side", "other_case_name", left_role_column, right_role_column], dropna=False)
        .agg(
            fp_count=("relation_score", "size"),
            mean_embed_similarity=("embed_similarity", "mean"),
            mean_structure_similarity=("structure_similarity", "mean"),
            mean_time_similarity=("time_similarity", "mean"),
            mean_relation_score=("relation_score", "mean"),
        )
        .reset_index()
    )
    return summary.sort_values(
        by=["fp_count", "mean_relation_score", "other_case_name"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def build_clustering_metric_summary(
    *,
    pool_coverage_df: pd.DataFrame,
    cluster_summary_df: pd.DataFrame,
    fragmentation_df: pd.DataFrame,
    discovery_df: pd.DataFrame,
) -> pd.DataFrame:
    row = {
        "pool_recall_mean": float(pool_coverage_df["pool_recall"].mean()) if not pool_coverage_df.empty else 0.0,
        "pool_precision_mean": float(pool_coverage_df["pool_precision"].mean()) if not pool_coverage_df.empty else 0.0,
        "pool_case_count": int(len(pool_coverage_df)),
        "cluster_count": int(len(cluster_summary_df)),
        "avg_cluster_size": float(cluster_summary_df["cluster_size"].mean()) if not cluster_summary_df.empty else 0.0,
        "median_cluster_size": float(cluster_summary_df["cluster_size"].median()) if not cluster_summary_df.empty else 0.0,
        "max_cluster_size": float(cluster_summary_df["cluster_size"].max()) if not cluster_summary_df.empty else 0.0,
        "mean_major_case_share": float(cluster_summary_df["major_case_share"].mean()) if not cluster_summary_df.empty else 0.0,
        "mean_second_case_share": float(cluster_summary_df["second_case_share"].mean()) if not cluster_summary_df.empty else 0.0,
        "mean_benign_share": float(cluster_summary_df["benign_share"].mean()) if not cluster_summary_df.empty else 0.0,
        "mixed_cluster_ratio": float(cluster_summary_df["is_mixed_cluster"].astype(float).mean()) if not cluster_summary_df.empty else 0.0,
        "mean_fragmentation_index": float(fragmentation_df["fragmentation_index"].mean()) if not fragmentation_df.empty else 0.0,
        "mean_best_cluster_coverage": float(fragmentation_df["best_cluster_coverage"].mean()) if not fragmentation_df.empty else 0.0,
        "mean_top3_cluster_coverage": float(fragmentation_df["top3_cluster_coverage"].mean()) if not fragmentation_df.empty else 0.0,
        "mean_top5_cluster_coverage": float(fragmentation_df["top5_cluster_coverage"].mean()) if not fragmentation_df.empty else 0.0,
        "mean_top10_cluster_coverage": float(fragmentation_df["top10_cluster_coverage"].mean()) if not fragmentation_df.empty else 0.0,
        "near_full_recovery_rate_at_95_3": float(fragmentation_df["near_full_recovery_at_3_95"].mean()) if not fragmentation_df.empty else 0.0,
        "near_full_recovery_rate_at_95_5": float(fragmentation_df["near_full_recovery_at_5_95"].mean()) if not fragmentation_df.empty else 0.0,
        "near_full_recovery_rate_at_95_10": float(fragmentation_df["near_full_recovery_at_10_95"].mean()) if not fragmentation_df.empty else 0.0,
        "mean_cluster_precision_at_1": float(discovery_df["cluster_precision_at_1"].mean()) if not discovery_df.empty else 0.0,
        "mean_cluster_precision_at_3": float(discovery_df["cluster_precision_at_3"].mean()) if not discovery_df.empty else 0.0,
        "mean_cluster_precision_at_5": float(discovery_df["cluster_precision_at_5"].mean()) if not discovery_df.empty else 0.0,
        "mean_cluster_precision_at_10": float(discovery_df["cluster_precision_at_10"].mean()) if not discovery_df.empty else 0.0,
    }
    return pd.DataFrame([row])


def build_clustering_error_analysis_outputs(
    *,
    predictions_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
    relation_candidate_pairs_df: pd.DataFrame,
    case_column: str = "case_name",
    cluster_column: str = "cluster_id",
    noise_column: str = "is_noise",
) -> Dict[str, pd.DataFrame]:
    composition = build_cluster_case_composition(
        clusters_df,
        case_column=case_column,
        cluster_column=cluster_column,
        noise_column=noise_column,
    )
    summary = build_cluster_summary(
        composition,
        case_column=case_column,
        cluster_column=cluster_column,
        noise_column=noise_column,
    )
    fragmentation = build_case_fragmentation_summary(
        clusters_df,
        case_column=case_column,
        cluster_column=cluster_column,
        noise_column=noise_column,
    )
    coverage = build_suspicious_pool_coverage(
        reference_df,
        case_column=case_column,
    )
    edge_errors = build_relation_edge_error_samples(relation_candidate_pairs_df)
    benign_edge_summary = build_benign_edge_error_summary(edge_errors["false_positive"])
    discovery_summary = build_case_discovery_multi_cluster_summary(
        reference_df=reference_df,
        composition_df=composition,
        cluster_summary_df=summary,
        case_column=case_column,
        cluster_column=cluster_column,
        noise_column=noise_column,
    )
    discovery_threshold_summary = build_case_discovery_threshold_summary(discovery_summary)
    metric_summary = build_clustering_metric_summary(
        pool_coverage_df=coverage,
        cluster_summary_df=summary,
        fragmentation_df=fragmentation,
        discovery_df=discovery_summary,
    )
    return {
        "cluster_case_composition": composition,
        "cluster_summary": summary,
        "case_fragmentation_summary": fragmentation,
        "suspicious_pool_coverage": coverage,
        "case_discovery_multi_cluster_summary": discovery_summary,
        "case_discovery_threshold_summary": discovery_threshold_summary,
        "clustering_metric_summary": metric_summary,
        "relation_edge_false_positive_samples": edge_errors["false_positive"],
        "relation_edge_false_negative_samples": edge_errors["false_negative"],
        "benign_edge_error_summary": benign_edge_summary,
    }
