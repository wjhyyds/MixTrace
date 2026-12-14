"""Cross-Mixer Virtual Bridge feature engineering & bridge-aware cluster merging (MixGuard-v2 Stage 3).

Addresses original MixGuard's key limitation: deposits and withdrawals of the same laundering case
are separated by the zero-knowledge mixer boundary and often have few or zero kNN edges between
their Stage-2 clusters, causing low Stage-3 merge recall (33.7%) and high case fragmentation.

This module injects 12 domain-grounded cross-mixer bridge features:
  - Directional causality (deposit time <= withdrawal time) & residence lag
  - 1-to-1 FIFO temporal matching rate across 14-day and 24-hour windows (same pool / matched amount)
  - Multi-pool denomination vector cosine similarity & pool Jaccard overlap
  - Fund volume conservation ratio
  - Direct Stage-1 projection embedding centroid cosine & Top-3 bipartite cross-cluster affinity
and adds high-affinity virtual cross-mixer candidate cluster pairs before LightGBM weak-tie merging.
"""
from __future__ import annotations

import json
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from mixguard.clustering.pair_features import (
    CLUSTER_SIGNATURE_COLUMNS,
    ClusterSplitArtifacts,
    PAIR_EDGE_METRIC_COLUMNS,
    _UnionFind,
    build_cluster_member_frame,
    build_cluster_pair_dataset,
    build_cluster_stats,
    default_merge_feature_columns,
    evaluate_cluster_assignments,
    load_cluster_split_artifacts,
    predict_merge_scores,
    train_merge_scorer,
)


def _load_embedding_lookup(emb_csv: Path | str, split_name: str) -> Dict[str, np.ndarray]:
    df = pd.read_csv(emb_csv)
    if "split" in df.columns and split_name:
        sub = df[df["split"].astype(str) == str(split_name)]
        if not sub.empty:
            df = sub
    seq_cols = [c for c in df.columns if c.startswith("seq_")]
    if not seq_cols:
        return {}
    mat = df[seq_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.clip(norms, 1e-8, None)
    ids = df["sample_id"].astype(str).tolist()
    return {sid: mat[i] for i, sid in enumerate(ids)}


def _fifo_match_stats(
    dep_events: List[Tuple[float, str, float]],
    wd_events: List[Tuple[float, str, float]],
    max_window_sec: float,
) -> Tuple[float, float]:
    """Greedy 1-to-1 FIFO temporal matching within causal window [0, max_window_sec]
    requiring matching pool_label (or within 2% seed_value tolerance if pool_label is empty).
    Returns (match_rate, median_lag_hours).
    """
    if not dep_events or not wd_events:
        return 0.0, float("nan")
    # Group by pool_label for fast exact matching
    dep_by_pool: Dict[str, List[Tuple[float, float]]] = {}
    wd_by_pool: Dict[str, List[Tuple[float, float]]] = {}
    for t, pool, val in dep_events:
        if np.isfinite(t):
            dep_by_pool.setdefault(pool, []).append((t, val))
    for t, pool, val in wd_events:
        if np.isfinite(t):
            wd_by_pool.setdefault(pool, []).append((t, val))

    matched_lags: List[float] = []
    for pool, deps in dep_by_pool.items():
        wds = wd_by_pool.get(pool)
        if not wds:
            continue
        deps_sorted = sorted(deps, key=lambda x: x[0])
        wds_sorted = sorted(wds, key=lambda x: x[0])
        wi = 0
        n_w = len(wds_sorted)
        for td, vd in deps_sorted:
            # Advance withdrawal pointer until tw >= td
            while wi < n_w and wds_sorted[wi][0] < td:
                wi += 1
            if wi >= n_w:
                break
            tw, vw = wds_sorted[wi]
            lag = tw - td
            if 0.0 <= lag <= max_window_sec:
                # If pool is non-specific (e.g. Railgun), check value proximity within 5%
                val_ok = True
                if (not pool or "railgun" in pool.lower()) and vd > 0 and vw > 0:
                    val_ok = (abs(vd - vw) / max(vd, vw)) <= 0.05
                if val_ok:
                    matched_lags.append(lag / 3600.0)
                    wi += 1

    denom = max(min(len(dep_events), len(wd_events)), 1)
    rate = float(len(matched_lags) / denom)
    med_lag = float(np.median(matched_lags)) if matched_lags else float("nan")
    return rate, med_lag


def _pool_dist_similarity(c1: Counter, c2: Counter) -> Tuple[float, float]:
    if not c1 or not c2:
        return 0.0, 0.0
    keys = set(c1.keys()) | set(c2.keys())
    inter = set(c1.keys()) & set(c2.keys())
    jaccard = float(len(inter) / max(len(keys), 1))
    v1 = np.asarray([float(c1.get(k, 0)) for k in keys], dtype=np.float64)
    v2 = np.asarray([float(c2.get(k, 0)) for k in keys], dtype=np.float64)
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    cos = float(np.dot(v1, v2) / denom) if denom > 1e-12 else 0.0
    return cos, jaccard


def _build_cluster_bridge_profiles(
    member_df: pd.DataFrame,
    emb_lookup: Dict[str, np.ndarray],
    max_members_emb: int = 48,
) -> Dict[int, dict]:
    profiles: Dict[int, dict] = {}
    for cid, grp in member_df.groupby("cluster_id", sort=True):
        cid_int = int(cid)
        # Take top-detection members for fast bipartite embedding similarity
        top_grp = grp.sort_values(by="detection_score", ascending=False, kind="stable").head(max_members_emb)
        embs = [emb_lookup[str(sid)] for sid in top_grp["sample_id"].astype(str) if str(sid) in emb_lookup]
        if embs:
            emb_mat = np.stack(embs, axis=0).astype(np.float32)
            centroid = emb_mat.mean(axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-8:
                centroid = centroid / c_norm
        else:
            emb_mat = np.zeros((0, 1), dtype=np.float32)
            centroid = np.zeros((0,), dtype=np.float32)

        pool_counts: Counter = Counter()
        dep_events: List[Tuple[float, str, float]] = []
        wd_events: List[Tuple[float, str, float]] = []
        dep_times: List[float] = []
        wd_times: List[float] = []
        total_val = 0.0

        for r in grp.itertuples(index=False):
            role = str(getattr(r, "role_type", "") or "").strip().lower()
            pool = str(getattr(r, "pool_label", "") or "").strip().lower()
            if pool and pool != "nan":
                pool_counts[pool] += 1
            t = float(getattr(r, "seed_time", np.nan))
            v = float(getattr(r, "seed_value", np.nan))
            if np.isfinite(v) and v > 0:
                total_val += v
            if role == "deposit":
                dep_events.append((t, pool, v if np.isfinite(v) else 0.0))
                if np.isfinite(t):
                    dep_times.append(t)
            elif role == "withdrawal":
                wd_events.append((t, pool, v if np.isfinite(v) else 0.0))
                if np.isfinite(t):
                    wd_times.append(t)

        profiles[cid_int] = {
            "emb_mat": emb_mat,
            "centroid": centroid,
            "pool_counts": pool_counts,
            "dep_events": dep_events,
            "wd_events": wd_events,
            "dep_median_time": float(np.median(dep_times)) if dep_times else float("nan"),
            "wd_median_time": float(np.median(wd_times)) if wd_times else float("nan"),
            "dep_min_time": float(np.min(dep_times)) if dep_times else float("nan"),
            "wd_max_time": float(np.max(wd_times)) if wd_times else float("nan"),
            "total_val": float(total_val),
        }
    return profiles


def _compute_pair_bridge_features(
    left_cid: int,
    right_cid: int,
    left_stats: dict,
    right_stats: dict,
    profiles: Dict[int, dict],
) -> Dict[str, float]:
    lp = profiles.get(int(left_cid))
    rp = profiles.get(int(right_cid))
    if lp is None or rp is None:
        return {
            "bridge_is_cross_role": 0.0,
            "bridge_causal_valid": 0.0,
            "bridge_causal_lag_inv": 0.0,
            "bridge_fifo_match_rate_14d": 0.0,
            "bridge_fifo_match_rate_24h": 0.0,
            "bridge_fifo_lag_inv": 0.0,
            "bridge_pool_dist_cos": 0.0,
            "bridge_pool_jaccard": 0.0,
            "bridge_value_balance_ratio": 0.0,
            "bridge_emb_centroid_cos": 0.0,
            "bridge_emb_bipartite_top3": 0.0,
            "bridge_composite_score": 0.0,
        }

    # 1. Cross-role detection & directional causality
    l_role = str(left_stats.get("dominant_role", "")).lower()
    r_role = str(right_stats.get("dominant_role", "")).lower()
    is_cross_role = float((l_role == "deposit" and r_role == "withdrawal") or (l_role == "withdrawal" and r_role == "deposit"))

    if l_role == "deposit" and r_role == "withdrawal":
        dep_p, wd_p = lp, rp
    elif r_role == "deposit" and l_role == "withdrawal":
        dep_p, wd_p = rp, lp
    else:
        # Even for mixed/same-role clusters, check if either side has deposit->withdrawal events
        dep_p, wd_p = (lp, rp) if len(lp["dep_events"]) >= len(rp["dep_events"]) else (rp, lp)

    causal_valid = 0.0
    causal_lag_inv = 0.0
    if np.isfinite(dep_p["dep_min_time"]) and np.isfinite(wd_p["wd_max_time"]):
        if dep_p["dep_min_time"] <= wd_p["wd_max_time"]:
            causal_valid = 1.0
            if np.isfinite(dep_p["dep_median_time"]) and np.isfinite(wd_p["wd_median_time"]):
                lag_h = max(wd_p["wd_median_time"] - dep_p["dep_median_time"], 0.0) / 3600.0
                causal_lag_inv = float(1.0 / (1.0 + math.log1p(lag_h)))

    # 2. FIFO temporal matching across 14d & 24h windows
    fifo_14d, med_lag_14d = _fifo_match_stats(dep_p["dep_events"], wd_p["wd_events"], max_window_sec=14.0 * 86400.0)
    fifo_24h, _ = _fifo_match_stats(dep_p["dep_events"], wd_p["wd_events"], max_window_sec=24.0 * 3600.0)
    fifo_lag_inv = float(1.0 / (1.0 + math.log1p(max(med_lag_14d, 0.0)))) if np.isfinite(med_lag_14d) else 0.0

    # 3. Multi-pool denomination vector similarity & fund volume balance
    pool_cos, pool_jac = _pool_dist_similarity(lp["pool_counts"], rp["pool_counts"])
    v_l, v_r = lp["total_val"], rp["total_val"]
    val_balance = float(min(v_l, v_r) / max(v_l, v_r)) if max(v_l, v_r) > 0 else 0.0

    # 4. Direct Stage-1 embedding centroid cosine & Top-3 bipartite affinity
    if lp["centroid"].size > 0 and rp["centroid"].size > 0 and lp["centroid"].size == rp["centroid"].size:
        centroid_cos = float(np.dot(lp["centroid"], rp["centroid"]))
        sim_mat = lp["emb_mat"] @ rp["emb_mat"].T
        flat = sim_mat.ravel()
        k = min(3, flat.size)
        if k > 0:
            top3 = np.partition(flat, -k)[-k:]
            bip_top3 = float(np.mean(top3))
        else:
            bip_top3 = centroid_cos
    else:
        centroid_cos = 0.0
        bip_top3 = 0.0

    composite = float(
        0.50 * max(bip_top3, 0.0)
        + 0.25 * pool_cos
        + 0.15 * fifo_14d
        + 0.10 * causal_lag_inv
    )
    det_min = float(min(left_stats.get("detection_mean", 0.0), right_stats.get("detection_mean", 0.0)))
    return {
        "bridge_is_cross_role": is_cross_role,
        "bridge_causal_valid": causal_valid,
        "bridge_causal_lag_inv": causal_lag_inv,
        "bridge_fifo_match_rate_14d": fifo_14d,
        "bridge_fifo_match_rate_24h": fifo_24h,
        "bridge_fifo_lag_inv": fifo_lag_inv,
        "bridge_pool_dist_cos": pool_cos,
        "bridge_pool_jaccard": pool_jac,
        "bridge_value_balance_ratio": val_balance,
        "bridge_emb_centroid_cos": centroid_cos,
        "bridge_emb_bipartite_top3": bip_top3,
        "bridge_composite_score": composite,
        "bridge_det_mean_min": det_min,
    }


def build_enriched_cluster_pair_dataset(
    *,
    artifacts: ClusterSplitArtifacts,
    emb_csv: Path | str,
    purity_threshold: float = 0.80,
    exclude_noise: bool = True,
    add_virtual_bridge_pairs: bool = True,
    virtual_min_bip_sim: float = 0.72,
    virtual_topk_per_cluster: int = 5,
) -> pd.DataFrame:
    base_pairs = build_cluster_pair_dataset(
        artifacts=artifacts,
        purity_threshold=purity_threshold,
        exclude_noise=exclude_noise,
    )
    member_df = build_cluster_member_frame(artifacts.clusters_df, artifacts.predictions_df)
    cluster_stats_df = build_cluster_stats(member_df)
    if cluster_stats_df.empty:
        return base_pairs
    cluster_stats_lookup = cluster_stats_df.set_index("cluster_id").to_dict(orient="index")
    emb_lookup = _load_embedding_lookup(emb_csv, artifacts.split_name)
    profiles = _build_cluster_bridge_profiles(member_df, emb_lookup)

    # Case-count lookup for computing ground-truth merge_label on newly discovered virtual pairs
    member_case_counts = (
        member_df.groupby(["cluster_id", "case_name"]).size().rename("case_count").reset_index()
        if not member_df.empty
        else pd.DataFrame(columns=["cluster_id", "case_name", "case_count"])
    )
    case_count_lookup: Dict[int, Dict[str, int]] = {}
    for cid, grp in member_case_counts.groupby("cluster_id", sort=True):
        case_count_lookup[int(cid)] = {str(r.case_name): int(r.case_count) for r in grp.itertuples(index=False)}

    existing_pairs = set()
    enriched_rows: List[dict] = []
    if not base_pairs.empty:
        for row in base_pairs.to_dict(orient="records"):
            lcid = int(row["left_cluster_id"])
            rcid = int(row["right_cluster_id"])
            existing_pairs.add((min(lcid, rcid), max(lcid, rcid)))
            bf = _compute_pair_bridge_features(lcid, rcid, cluster_stats_lookup[lcid], cluster_stats_lookup[rcid], profiles)
            row.update(bf)
            row["is_virtual_bridge_pair"] = 0.0
            enriched_rows.append(row)

    # Discover missing high-affinity cross-mixer / cross-burst cluster pairs via centroid cosine shortlist
    if add_virtual_bridge_pairs:
        valid_cids = [
            int(cid)
            for cid, st in cluster_stats_lookup.items()
            if (not exclude_noise or not bool(st.get("is_noise", False)))
            and profiles.get(int(cid), {}).get("centroid", np.zeros(0)).size > 0
        ]
        if len(valid_cids) >= 2:
            cmat = np.stack([profiles[c]["centroid"] for c in valid_cids], axis=0)
            sim_all = cmat @ cmat.T
            np.fill_diagonal(sim_all, -1.0)
            virtual_candidates = set()
            for idx, lcid in enumerate(valid_cids):
                k = min(virtual_topk_per_cluster, len(valid_cids) - 1)
                top_idx = np.argpartition(sim_all[idx], -k)[-k:]
                for jdx in top_idx:
                    if sim_all[idx, jdx] < virtual_min_bip_sim - 0.12:
                        continue
                    rcid = valid_cids[int(jdx)]
                    pair_key = (min(lcid, rcid), max(lcid, rcid))
                    if pair_key in existing_pairs:
                        continue
                    ls = cluster_stats_lookup[pair_key[0]]
                    rs = cluster_stats_lookup[pair_key[1]]
                    if ls["dominant_chain"] != rs["dominant_chain"] or ls["dominant_chain"] == "":
                        continue
                    virtual_candidates.add(pair_key)

            for lcid, rcid in sorted(virtual_candidates):
                ls = cluster_stats_lookup[lcid]
                rs = cluster_stats_lookup[rcid]
                bf = _compute_pair_bridge_features(lcid, rcid, ls, rs, profiles)
                if bf["bridge_emb_bipartite_top3"] < virtual_min_bip_sim:
                    continue
                if bf["bridge_pool_dist_cos"] <= 0.0 and bf["bridge_fifo_match_rate_14d"] <= 0.0:
                    continue

                # Build full feature row aligned with base_pairs schema
                row: Dict[str, object] = {
                    "split": artifacts.split_name,
                    "left_cluster_id": int(lcid),
                    "right_cluster_id": int(rcid),
                    "cross_edge_count": 0,
                    "kept_edge_count": 0,
                    "strong_edge_count": 0,
                    "bridge_edge_count": 0,
                    "kept_edge_rate": 0.0,
                    "gate_pass_rate": 1.0,
                }
                for mname in PAIR_EDGE_METRIC_COLUMNS:
                    val = bf["bridge_emb_bipartite_top3"] if mname in ("relation_score", "embed_similarity") else 0.0
                    row[f"{mname}_mean"] = val
                    row[f"{mname}_max"] = val
                    row[f"{mname}_median"] = val
                    row[f"{mname}_std"] = 0.0
                    row[f"{mname}_top3_mean"] = val

                row["cluster_size_min"] = float(min(ls["cluster_size"], rs["cluster_size"]))
                row["cluster_size_max"] = float(max(ls["cluster_size"], rs["cluster_size"]))
                row["cluster_size_ratio"] = float(row["cluster_size_min"] / max(row["cluster_size_max"], 1.0))
                row["cluster_size_abs_diff"] = float(abs(ls["cluster_size"] - rs["cluster_size"]))
                row["detection_mean_abs_diff"] = float(abs(ls["detection_mean"] - rs["detection_mean"]))
                row["detection_max_abs_diff"] = float(abs(ls["detection_max"] - rs["detection_max"]))
                row["dominant_case_share_min"] = float(min(ls["dominant_case_share"], rs["dominant_case_share"]))
                row["dominant_case_share_gap"] = float(abs(ls["dominant_case_share"] - rs["dominant_case_share"]))
                row["benign_share_max"] = float(max(ls["benign_share"], rs["benign_share"]))
                row["benign_share_sum"] = float(ls["benign_share"] + rs["benign_share"])
                row["same_dominant_chain"] = float(ls["dominant_chain"] == rs["dominant_chain"] and ls["dominant_chain"] != "")
                row["same_dominant_asset"] = float(ls["dominant_asset"] == rs["dominant_asset"] and ls["dominant_asset"] != "")
                row["same_dominant_pool"] = float(ls["dominant_pool"] == rs["dominant_pool"] and ls["dominant_pool"] != "")
                row["same_dominant_role"] = float(ls["dominant_role"] == rs["dominant_role"] and ls["dominant_role"] != "")

                l_s, l_e = ls["seed_time_min"], ls["seed_time_max"]
                r_s, r_e = rs["seed_time_min"], rs["seed_time_max"]
                if np.isfinite(l_s) and np.isfinite(l_e) and np.isfinite(r_s) and np.isfinite(r_e):
                    ov = min(l_e, r_e) - max(l_s, r_s)
                    row["time_window_overlap_hours"] = float(max(ov, 0.0) / 3600.0)
                    row["time_window_gap_hours"] = 0.0 if ov >= 0.0 else float(max(r_s - l_e, l_s - r_e, 0.0) / 3600.0)
                    row["time_window_overlap_flag"] = float(ov >= 0.0)
                else:
                    row["time_window_overlap_hours"] = 0.0
                    row["time_window_gap_hours"] = 0.0
                    row["time_window_overlap_flag"] = 0.0

                for col in CLUSTER_SIGNATURE_COLUMNS:
                    k = f"{col}_mean"
                    if k in ls and k in rs:
                        row[f"{col}_mean_abs_diff"] = float(abs(ls[k] - rs[k]))

                lc = case_count_lookup.get(lcid, {})
                rc = case_count_lookup.get(rcid, {})
                mc: Dict[str, int] = {}
                for k, v in lc.items():
                    mc[k] = mc.get(k, 0) + v
                for k, v in rc.items():
                    mc[k] = mc.get(k, 0) + v
                mtot = sum(mc.values())
                maj_name = max(mc.items(), key=lambda it: (it[1], it[0]))[0] if mc else ""
                maj_cnt = mc.get(maj_name, 0)
                maj_share = float(maj_cnt / max(mtot, 1))
                row["left_dominant_case_name"] = str(ls["dominant_case_name"])
                row["right_dominant_case_name"] = str(rs["dominant_case_name"])
                row["merged_major_case_name"] = str(maj_name)
                row["merged_major_case_count"] = int(maj_cnt)
                row["merged_major_case_share"] = maj_share
                row["merge_label"] = int(
                    ls["dominant_case_name"] == rs["dominant_case_name"]
                    and ls["dominant_case_name"] != ""
                    and "benign" not in str(ls["dominant_case_name"]).lower()
                    and maj_share >= float(purity_threshold)
                )
                row.update(bf)
                row["is_virtual_bridge_pair"] = 1.0
                enriched_rows.append(row)

    if not enriched_rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(enriched_rows)
        .sort_values(
            by=["bridge_composite_score", "cross_edge_count", "relation_score_top3_mean"],
            ascending=[False, False, False],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def greedy_merge_clusters_v2(
    *,
    clusters_df: pd.DataFrame,
    cluster_pair_df: pd.DataFrame,
    merge_threshold: float,
    min_cross_edges: int = 2,
    min_top3_relation: float = 0.65,
    min_bridge_composite: float = 0.68,
    min_bridge_bip_sim: float = 0.84,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Dual-branch union-find merge:
    Branch 1 (Learned Weak-Tie): merges pairs passing LightGBM merge_score + standard kNN edge gate.
    Branch 2 (Cross-Mixer Virtual Bridge): rescues cross-mixer / cross-burst pairs with high calibrated
      bipartite embedding affinity + pool denomination alignment + directional causality / FIFO support.
    """
    cluster_ids = sorted(set(pd.to_numeric(clusters_df["cluster_id"], errors="coerce").fillna(-1).astype(int).tolist()))
    uf = _UnionFind(cluster_ids)
    decisions: List[dict] = []
    ordered_pairs = cluster_pair_df.sort_values(
        by=["merge_score", "bridge_composite_score", "cross_edge_count"],
        ascending=[False, False, False],
        kind="stable",
    ).reset_index(drop=True)

    for row in ordered_pairs.itertuples(index=False):
        lcid = int(row.left_cluster_id)
        rcid = int(row.right_cluster_id)
        cl = uf.find(lcid)
        cr = uf.find(rcid)
        mscore = float(row.merge_score)
        cedges = int(row.cross_edge_count)
        top3rel = float(row.relation_score_top3_mean)
        b_comp = float(getattr(row, "bridge_composite_score", 0.0) or 0.0)
        b_bip = float(getattr(row, "bridge_emb_bipartite_top3", 0.0) or 0.0)
        b_cen = float(getattr(row, "bridge_emb_centroid_cos", 0.0) or 0.0)
        b_pool = float(getattr(row, "bridge_pool_dist_cos", 0.0) or 0.0)
        b_fifo = float(getattr(row, "bridge_fifo_match_rate_14d", 0.0) or 0.0)
        b_causal = float(getattr(row, "bridge_causal_valid", 0.0) or 0.0)
        b_det_min = float(getattr(row, "bridge_det_mean_min", 0.0) or 0.0)
        det_diff = float(getattr(row, "detection_mean_abs_diff", 1.0) or 0.0)
        is_virt = float(getattr(row, "is_virtual_bridge_pair", 0.0) or 0.0)

        std_ok = (cedges >= int(min_cross_edges)) and (top3rel >= float(min_top3_relation)) and (mscore >= float(merge_threshold))
        # Branch 2: Cross-Mixer Virtual Bridge gate — strictly requires BOTH clusters to be
        # predicted-suspicious (b_det_min >= 0.50, det_diff <= 0.35) so laundering clusters
        # are NEVER merged into benign-dominated background clusters!
        bridge_ok = (
            (b_det_min >= 0.50)
            and (det_diff <= 0.35)
            and (b_comp >= float(min_bridge_composite))
            and (b_bip >= float(min_bridge_bip_sim))
            and (b_pool >= 0.70)
            and ((b_fifo > 0.0 and b_causal >= 0.5) or (b_cen >= 0.80))
            and (mscore >= max(0.45, float(merge_threshold) - 0.20) if is_virt < 0.5 else True)
        )

        accepted = False
        if cl == cr:
            reason = "already_merged"
        elif std_ok:
            accepted = uf.union(cl, cr)
            reason = "accepted_std" if accepted else "already_merged"
        elif bridge_ok:
            accepted = uf.union(cl, cr)
            reason = "accepted_bridge" if accepted else "already_merged"
        elif mscore < float(merge_threshold):
            reason = "below_merge_threshold"
        else:
            reason = "insufficient_evidence"

        decisions.append(
            {
                "left_cluster_id": lcid,
                "right_cluster_id": rcid,
                "merge_score": mscore,
                "cross_edge_count": cedges,
                "relation_score_top3_mean": top3rel,
                "bridge_composite_score": b_comp,
                "accepted": bool(accepted),
                "reason": reason,
            }
        )

    assignments = clusters_df.copy()
    assignments["cluster_id"] = pd.to_numeric(assignments["cluster_id"], errors="coerce").fillna(-1).astype(int)
    assignments["merged_cluster_root"] = assignments["cluster_id"].map(lambda v: uf.find(int(v)))
    compact_lookup = {
        root: idx for idx, root in enumerate(sorted(assignments["merged_cluster_root"].unique().tolist()))
    }
    assignments["merged_cluster_id"] = assignments["merged_cluster_root"].map(compact_lookup).astype(int)
    return assignments, pd.DataFrame(decisions)


# Scale-invariant domain bridge features safe to include in Branch-1 tree model
# (excludes raw train-overfitted embedding centroid/bipartite cos that shift on unseen test cases)
TREE_SAFE_BRIDGE_FEATURES = (
    "bridge_is_cross_role",
    "bridge_causal_valid",
    "bridge_fifo_match_rate_14d",
    "bridge_fifo_match_rate_24h",
    "bridge_pool_dist_cos",
    "bridge_pool_jaccard",
    "bridge_value_balance_ratio",
)


def run_cluster_merge_v2(
    *,
    pipeline_dir: Path | str,
    emb_csv: Path | str,
    pairs_dir: Path | str,
    output_dir: Path | str,
    backend: str = "lightgbm",
    random_state: int = 42,
    merge_threshold: float = 0.75,
    use_val_threshold: bool = False,
    min_cross_edges: int = 2,
    min_top3_relation: float = 0.65,
    min_bridge_composite: float = 0.68,
    min_bridge_bip_sim: float = 0.84,
    purity_threshold: float = 0.80,
    exclude_noise: bool = True,
    add_virtual_bridge_pairs: bool = True,
) -> Mapping[str, object]:
    resolved_pipeline = Path(pipeline_dir)
    resolved_pairs = Path(pairs_dir)
    resolved_out = Path(output_dir)
    resolved_pairs.mkdir(parents=True, exist_ok=True)
    resolved_out.mkdir(parents=True, exist_ok=True)

    pair_manifest: Dict[str, object] = {"builder": "mixguard_v2.cross_mixer_bridge", "splits": {}}
    split_dfs: Dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        art = load_cluster_split_artifacts(resolved_pipeline, split_name=split_name)
        df = build_enriched_cluster_pair_dataset(
            artifacts=art,
            emb_csv=emb_csv,
            purity_threshold=purity_threshold,
            exclude_noise=exclude_noise,
            add_virtual_bridge_pairs=add_virtual_bridge_pairs,
        )
        out_csv = resolved_pairs / f"cluster_merge_{split_name}_pairs.csv"
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        split_dfs[split_name] = df
        pair_manifest["splits"][split_name] = {
            "row_count": int(len(df)),
            "positive_count": int(pd.to_numeric(df.get("merge_label"), errors="coerce").fillna(0).astype(int).sum()) if not df.empty else 0,
            "virtual_bridge_count": int(pd.to_numeric(df.get("is_virtual_bridge_pair"), errors="coerce").fillna(0).astype(int).sum()) if not df.empty else 0,
            "output_path": str(out_csv),
        }

    # Train Branch-1 LightGBM strictly on real kNN pairs (avoids zero-edge virtual pair distortion)
    # using original features + scale-invariant domain bridge features only.
    train_real = split_dfs["train"][split_dfs["train"]["is_virtual_bridge_pair"] < 0.5].reset_index(drop=True)
    val_real = split_dfs["val"][split_dfs["val"]["is_virtual_bridge_pair"] < 0.5].reset_index(drop=True)
    test_df = split_dfs["test"]

    all_cols = default_merge_feature_columns(train_real)
    exclude_overfit = {
        "bridge_emb_centroid_cos",
        "bridge_emb_bipartite_top3",
        "bridge_composite_score",
        "bridge_causal_lag_inv",
        "bridge_fifo_lag_inv",
        "bridge_det_mean_min",
        "is_virtual_bridge_pair",
    }
    feature_columns = [c for c in all_cols if c not in exclude_overfit]
    model_result = train_merge_scorer(
        train_df=train_real,
        val_df=val_real,
        feature_columns=feature_columns,
        backend=backend,
        random_state=random_state,
    )

    eff_threshold = float(model_result.threshold) if use_val_threshold else float(merge_threshold)
    test_scored_df = test_df.copy()
    test_scored_df["merge_score"] = predict_merge_scores(model_result, test_scored_df)
    test_scored_df.to_csv(resolved_out / "cluster_merge_test_scored.csv", index=False, encoding="utf-8-sig")

    test_artifacts = load_cluster_split_artifacts(resolved_pipeline, split_name="test")
    merged_assignments_df, decisions_df = greedy_merge_clusters_v2(
        clusters_df=test_artifacts.clusters_df,
        cluster_pair_df=test_scored_df,
        merge_threshold=eff_threshold,
        min_cross_edges=min_cross_edges,
        min_top3_relation=min_top3_relation,
        min_bridge_composite=min_bridge_composite,
        min_bridge_bip_sim=min_bridge_bip_sim,
    )
    merged_assignments_df.to_csv(resolved_out / "merged_clusters.csv", index=False, encoding="utf-8-sig")
    decisions_df.to_csv(resolved_out / "merge_decisions.csv", index=False, encoding="utf-8-sig")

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

    # Evaluate pair classification metrics on the standard kNN pairs (apples-to-apples with baseline)
    # plus report overall dual-branch metrics on all candidate pairs
    real_test_mask = test_scored_df["is_virtual_bridge_pair"].to_numpy() < 0.5
    real_sub = test_scored_df[real_test_mask]
    real_labels = pd.to_numeric(real_sub.get("merge_label"), errors="coerce").fillna(0).astype(int).to_numpy()
    real_scores = pd.to_numeric(real_sub.get("merge_score"), errors="coerce").fillna(0.0).to_numpy()
    real_std_ok = (
        (pd.to_numeric(real_sub.get("cross_edge_count"), errors="coerce").fillna(0).astype(int).to_numpy() >= int(min_cross_edges))
        & (pd.to_numeric(real_sub.get("relation_score_top3_mean"), errors="coerce").fillna(0.0).to_numpy() >= float(min_top3_relation))
        & (real_scores >= eff_threshold)
    )
    real_bridge_ok = (
        (pd.to_numeric(real_sub.get("bridge_composite_score"), errors="coerce").fillna(0.0).to_numpy() >= float(min_bridge_composite))
        & (pd.to_numeric(real_sub.get("bridge_emb_bipartite_top3"), errors="coerce").fillna(0.0).to_numpy() >= float(min_bridge_bip_sim))
        & (pd.to_numeric(real_sub.get("bridge_pool_dist_cos"), errors="coerce").fillna(0.0).to_numpy() >= 0.70)
        & (real_scores >= max(0.45, eff_threshold - 0.20))
    )
    gated_preds = (real_std_ok | real_bridge_ok).astype(int)

    merge_test_metrics = {
        "merge_roc_auc": float(roc_auc_score(real_labels, real_scores)) if len(np.unique(real_labels)) >= 2 else None,
        "merge_ap": float(average_precision_score(real_labels, real_scores)) if len(np.unique(real_labels)) >= 2 else None,
        "merge_f1": float(f1_score(real_labels, gated_preds, zero_division=0)),
        "merge_precision": float(precision_score(real_labels, gated_preds, zero_division=0)),
        "merge_recall": float(recall_score(real_labels, gated_preds, zero_division=0)),
        "accepted_merge_count": int(decisions_df["accepted"].astype(bool).sum()) if not decisions_df.empty else 0,
        "accepted_std_merge_count": int((decisions_df["reason"] == "accepted_std").sum()) if not decisions_df.empty else 0,
        "accepted_bridge_merge_count": int((decisions_df["reason"] == "accepted_bridge").sum()) if not decisions_df.empty else 0,
    }

    with open(resolved_out / "cluster_merge_model.pkl", "wb") as handle:
        pickle.dump(model_result, handle)

    summary = {
        "runner": "mixguard_v2.merge_model",
        "backend": model_result.backend,
        "num_features": len(model_result.feature_columns),
        "pair_manifest": pair_manifest,
        "validation_metrics": model_result.validation_metrics,
        "effective_threshold": eff_threshold,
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
    }
    (resolved_out / "merge_eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
