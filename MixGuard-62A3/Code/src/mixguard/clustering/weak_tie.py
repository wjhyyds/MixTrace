from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from mixguard.clustering.pair_features import (
    default_merge_feature_columns,
    evaluate_cluster_assignments,
    greedy_merge_clusters,
    load_cluster_split_artifacts,
    predict_merge_scores,
    train_merge_scorer,
)


def run_cluster_merge(
    *,
    dataset_dir: Path | str,
    test_run_dir: Path | str,
    output_dir: Path | str,
    test_split_name: str = "test",
    backend: str = "lightgbm",
    random_state: int = 42,
    merge_threshold: float = 0.75,
    min_cross_edges: int = 2,
    min_top3_relation: float = 0.65,
    feature_columns: Sequence[str] | None = None,
) -> Mapping[str, object]:
    resolved_dataset_dir = Path(dataset_dir)
    resolved_output_dir = Path(output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(resolved_dataset_dir / "cluster_merge_train_pairs.csv", encoding="utf-8-sig")
    val_df = pd.read_csv(resolved_dataset_dir / "cluster_merge_val_pairs.csv", encoding="utf-8-sig")
    test_df = pd.read_csv(resolved_dataset_dir / "cluster_merge_test_pairs.csv", encoding="utf-8-sig")

    if feature_columns is None:
        feature_columns = default_merge_feature_columns(train_df)
    else:
        feature_columns = [str(c) for c in feature_columns]
    model_result = train_merge_scorer(
        train_df=train_df,
        val_df=val_df,
        feature_columns=feature_columns,
        backend=str(backend),
        random_state=int(random_state),
    )

    test_scored_df = test_df.copy()
    test_scored_df["merge_score"] = predict_merge_scores(model_result, test_scored_df)
    test_scored_path = resolved_output_dir / "cluster_merge_test_scored.csv"
    test_scored_df.to_csv(test_scored_path, index=False, encoding="utf-8-sig")

    test_artifacts = load_cluster_split_artifacts(test_run_dir, split_name=(test_split_name or None))
    merged_assignments_df, decisions_df = greedy_merge_clusters(
        clusters_df=test_artifacts.clusters_df,
        cluster_pair_df=test_scored_df,
        merge_threshold=float(merge_threshold),
        min_cross_edges=int(min_cross_edges),
        min_top3_relation=float(min_top3_relation),
    )
    merged_assignments_path = resolved_output_dir / "merged_clusters.csv"
    merge_decisions_path = resolved_output_dir / "merge_decisions.csv"
    merged_assignments_df.to_csv(merged_assignments_path, index=False, encoding="utf-8-sig")
    decisions_df.to_csv(merge_decisions_path, index=False, encoding="utf-8-sig")

    base_eval = evaluate_cluster_assignments(
        test_artifacts.clusters_df.rename(columns={"cluster_id": "base_cluster_id"}),
        predictions_df=test_artifacts.predictions_df,
        cluster_column="base_cluster_id",
    )
    merged_eval = evaluate_cluster_assignments(
        merged_assignments_df,
        predictions_df=test_artifacts.predictions_df,
        cluster_column="merged_cluster_id",
    )

    base_cluster_summary_path = resolved_output_dir / "base_cluster_summary.csv"
    base_fragmentation_path = resolved_output_dir / "base_case_fragmentation_summary.csv"
    base_discovery_path = resolved_output_dir / "base_case_discovery_summary.csv"
    merged_cluster_summary_path = resolved_output_dir / "merged_cluster_summary.csv"
    merged_fragmentation_path = resolved_output_dir / "merged_case_fragmentation_summary.csv"
    merged_discovery_path = resolved_output_dir / "merged_case_discovery_summary.csv"
    base_eval["cluster_summary_df"].to_csv(base_cluster_summary_path, index=False, encoding="utf-8-sig")
    base_eval["fragmentation_df"].to_csv(base_fragmentation_path, index=False, encoding="utf-8-sig")
    base_eval["discovery_df"].to_csv(base_discovery_path, index=False, encoding="utf-8-sig")
    merged_eval["cluster_summary_df"].to_csv(merged_cluster_summary_path, index=False, encoding="utf-8-sig")
    merged_eval["fragmentation_df"].to_csv(merged_fragmentation_path, index=False, encoding="utf-8-sig")
    merged_eval["discovery_df"].to_csv(merged_discovery_path, index=False, encoding="utf-8-sig")

    test_labels = pd.to_numeric(test_scored_df.get("merge_label"), errors="coerce").fillna(0).astype(int).to_numpy(dtype=int)
    test_scores = pd.to_numeric(test_scored_df.get("merge_score"), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    gated_predictions = np.zeros(len(test_scored_df), dtype=int)
    eligible_mask = (
        (pd.to_numeric(test_scored_df.get("cross_edge_count"), errors="coerce").fillna(0).astype(int).to_numpy() >= int(min_cross_edges))
        & (pd.to_numeric(test_scored_df.get("relation_score_top3_mean"), errors="coerce").fillna(0.0).astype(float).to_numpy() >= float(min_top3_relation))
    )
    gated_predictions[eligible_mask & (test_scores >= float(merge_threshold))] = 1
    merge_test_metrics = {
        "merge_roc_auc": float(roc_auc_score(test_labels, test_scores)) if len(np.unique(test_labels)) >= 2 else None,
        "merge_ap": float(average_precision_score(test_labels, test_scores)) if len(np.unique(test_labels)) >= 2 else None,
        "merge_f1": float(f1_score(test_labels, gated_predictions, zero_division=0)),
        "merge_precision": float(precision_score(test_labels, gated_predictions, zero_division=0)),
        "merge_recall": float(recall_score(test_labels, gated_predictions, zero_division=0)),
        "accepted_merge_count": int(decisions_df["accepted"].astype(bool).sum()) if not decisions_df.empty else 0,
    }

    model_path = resolved_output_dir / "cluster_merge_model.pkl"
    with open(model_path, "wb") as handle:
        pickle.dump(model_result, handle)

    summary = {
        "runner": "mixerguard.merge_model",
        "backend": model_result.backend,
        "feature_columns": model_result.feature_columns,
        "validation_metrics": model_result.validation_metrics,
        "selected_threshold": float(model_result.threshold),
        "merge_config": {
            "merge_threshold": float(merge_threshold),
            "min_cross_edges": int(min_cross_edges),
            "min_top3_relation": float(min_top3_relation),
        },
        "merge_test_metrics": merge_test_metrics,
        "base_metrics": base_eval["metrics"],
        "merged_metrics": merged_eval["metrics"],
        "delta_metrics": {
            "delta_cluster_count": float(merged_eval["metrics"]["cluster_count"] - base_eval["metrics"]["cluster_count"]),
            "delta_avg_cluster_size": float(merged_eval["metrics"]["avg_cluster_size"] - base_eval["metrics"]["avg_cluster_size"]),
            "delta_mean_major_case_share": float(merged_eval["metrics"]["mean_major_case_share"] - base_eval["metrics"]["mean_major_case_share"]),
            "delta_mean_top3_cluster_coverage": float(merged_eval["metrics"]["mean_top3_cluster_coverage"] - base_eval["metrics"]["mean_top3_cluster_coverage"]),
            "delta_mean_fragmentation_index": float(merged_eval["metrics"]["mean_fragmentation_index"] - base_eval["metrics"]["mean_fragmentation_index"]),
        },
        "paths": {
            "cluster_merge_model": str(model_path),
            "cluster_merge_test_scored": str(test_scored_path),
            "merged_clusters": str(merged_assignments_path),
            "merge_decisions": str(merge_decisions_path),
            "base_cluster_summary": str(base_cluster_summary_path),
            "base_case_fragmentation_summary": str(base_fragmentation_path),
            "base_case_discovery_summary": str(base_discovery_path),
            "merged_cluster_summary": str(merged_cluster_summary_path),
            "merged_case_fragmentation_summary": str(merged_fragmentation_path),
            "merged_case_discovery_summary": str(merged_discovery_path),
        },
    }
    summary_path = resolved_output_dir / "merge_eval_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
