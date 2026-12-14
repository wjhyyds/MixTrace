from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional

import pandas as pd

from mixguard.clustering.pair_features import (
    build_cluster_pair_dataset,
    load_cluster_split_artifacts,
)


def build_and_write_cluster_pair_dataset(
    *,
    run_dir: Path | str,
    split_name: str,
    output_path: Path | str,
    purity_threshold: float = 0.80,
    exclude_noise: bool = True,
) -> dict:
    artifacts = load_cluster_split_artifacts(run_dir, split_name=(split_name or None))
    pair_df = build_cluster_pair_dataset(
        artifacts=artifacts,
        purity_threshold=float(purity_threshold),
        exclude_noise=bool(exclude_noise),
    )
    resolved_output_path = Path(output_path)
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    pair_df.to_csv(resolved_output_path, index=False, encoding="utf-8-sig")
    return {
        "run_dir": str(run_dir),
        "split_name": str(artifacts.split_name),
        "row_count": int(len(pair_df)),
        "positive_count": int(pd.to_numeric(pair_df.get("merge_label"), errors="coerce").fillna(0).astype(int).sum()) if not pair_df.empty else 0,
        "output_path": str(resolved_output_path),
    }


def build_cluster_pair_dataset_bundle(
    *,
    train_run_dir: Path | str,
    val_run_dir: Path | str,
    test_run_dir: Path | str,
    output_dir: Path | str,
    train_split_name: str = "train",
    val_split_name: str = "val",
    test_split_name: str = "test",
    purity_threshold: float = 0.80,
    exclude_noise: bool = True,
) -> Mapping[str, object]:
    resolved_output_dir = Path(output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "builder": "mixerguard.merge_dataset",
        "purity_threshold": float(purity_threshold),
        "exclude_noise": bool(exclude_noise),
        "splits": {},
    }
    manifest["splits"]["train"] = build_and_write_cluster_pair_dataset(
        run_dir=train_run_dir,
        split_name=train_split_name,
        output_path=resolved_output_dir / "cluster_merge_train_pairs.csv",
        purity_threshold=float(purity_threshold),
        exclude_noise=bool(exclude_noise),
    )
    manifest["splits"]["val"] = build_and_write_cluster_pair_dataset(
        run_dir=val_run_dir,
        split_name=val_split_name,
        output_path=resolved_output_dir / "cluster_merge_val_pairs.csv",
        purity_threshold=float(purity_threshold),
        exclude_noise=bool(exclude_noise),
    )
    manifest["splits"]["test"] = build_and_write_cluster_pair_dataset(
        run_dir=test_run_dir,
        split_name=test_split_name,
        output_path=resolved_output_dir / "cluster_merge_test_pairs.csv",
        purity_threshold=float(purity_threshold),
        exclude_noise=bool(exclude_noise),
    )
    return manifest
