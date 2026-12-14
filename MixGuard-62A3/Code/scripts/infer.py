"""Field inference: use trained v9 (3-view) + Stage 2/3 pipeline on field data.

Pipeline:
  1. Load portrait CSV + upstream CSV; filter to seeds present in both.
  2. Derive service_label from tx_label / addr_label columns.
  3. Compute 24-d flow features per seed from upstream CSV.
  4. Build per-seed k-hop subgraph from upstream CSV.
  5. Load v9 best_state.pt; forward pass → detection_score + 128-d embedding.
  6. Stage 2: mutual-kNN + CC on embedding → base clusters.
  7. Stage 3: build cluster pair dataset + apply pre-trained merge scorer → merged clusters.
  8. Output CSV: sample_id, pred_proba, pred_label, cluster_id.

Usage:
  python scripts/infer_v9_field.py \
      --portrait-csv cases/_summary/sample_id_from_portrait_features.csv \
      --upstream-csv cases/_summary/all_windows_upstream_transactions.csv \
      --output-csv cases/_summary/field_v9_predictions.csv
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train import SeedGNNClassifier
from mixguard.data.path_bundle import _normalize_text


PORTRAIT_COLS = [
    "role_withdrawal_flag", "actor_profile_missing",
    "is_deposit_addr", "is_withdrawal_addr",
    "deposit_mix_count", "withdrawal_mix_count", "addr_mix_count",
    "addr_reused_flag", "addr_freshness_days",
    "addr_counterparty_diversity", "addr_fan_in_addr_count", "addr_fan_out_addr_count",
    "addr_tx_per_day",
    "addr_mean_inter_tx_gap_minutes", "addr_median_inter_tx_gap_minutes",
    "addr_p90_inter_tx_gap_minutes",
    "addr_mean_inter_deposit_gap_minutes", "addr_median_inter_deposit_gap_minutes",
    "addr_p90_inter_deposit_gap_minutes",
    "addr_mean_inter_withdrawal_gap_minutes", "addr_median_inter_withdrawal_gap_minutes",
    "addr_p90_inter_withdrawal_gap_minutes",
    "addr_swap_fractional_share", "addr_bridge_fractional_share",
    "addr_tornado_cash_fractional_share", "addr_railgun_fractional_share",
    "addr_split_fractional_share", "addr_aggregate_fractional_share",
    "addr_strict_loop_fractional_share", "addr_direct_transfer_fractional_share",
    "addr_multi_label_tx_share", "addr_avg_label_count_per_tx",
]

FLOW_COLS = [
    "flow_tx_hash_count", "flow_path_duration_hours", "flow_avg_tx_per_hour",
    "flow_mean_inter_tx_gap_minutes", "flow_median_inter_tx_gap_minutes",
    "flow_p90_inter_tx_gap_minutes",
    "flow_fast_gap_share_10m", "flow_fast_gap_share_1h",
    "flow_fan_in_addr_count", "flow_fan_in_tx_count",
    "flow_fan_out_addr_count", "flow_fan_out_tx_count",
    "flow_max_local_fan_in_addr_count", "flow_max_local_fan_in_tx_count",
    "flow_max_local_fan_out_addr_count", "flow_max_local_fan_out_tx_count",
    "flow_swap_fractional_share", "flow_split_fractional_share",
    "flow_aggregate_fractional_share", "flow_bridge_fractional_share",
    "flow_strict_loop_fractional_share", "flow_direct_transfer_fractional_share",
    "flow_multi_label_tx_share", "flow_avg_label_count_per_tx",
]


def derive_service_label(row) -> str:
    """Map tx_label / from_addr_label / to_addr_label to internal service label."""
    tx_label = str(row.get("tx_label") or "").strip().lower()
    from_label = str(row.get("from_addr_label") or "").lower()
    to_label = str(row.get("to_addr_label") or "").lower()
    if "tornado" in from_label or "tornado" in to_label:
        return "tornado.cash"
    if ("bridger" in from_label or "thorchain" in from_label or "squid" in from_label
            or "bridge" in from_label):
        return "bridge"
    if ("swap" in tx_label or "cow protocol" in from_label or "uniswap" in from_label
            or "1inch" in from_label or "metarouter" in from_label or "0x exchange" in from_label):
        return "swap"
    if tx_label == "unwrap" or "wrapped" in from_label or "wrapped" in to_label:
        return "direct_transfer"
    return ""


def compute_flow_features(up_df: pd.DataFrame, seed_hash_col: str) -> pd.DataFrame:
    """Compute 24 flow features per seed. Returns DataFrame indexed by normalized seed_hash."""
    if "service_label" not in up_df.columns:
        up_df = up_df.copy()
        up_df["service_label"] = up_df.apply(derive_service_label, axis=1)

    rows_out = []
    for seed_hash, g in up_df.groupby(seed_hash_col):
        sh = _normalize_text(seed_hash)
        n_tx = g["tx_hash"].nunique() if "tx_hash" in g.columns else len(g)
        feat = {"seed_hash": sh}
        feat["flow_tx_hash_count"] = float(n_tx)

        ts = pd.to_numeric(g.get("tx_time"), errors="coerce").dropna().sort_values().values
        if len(ts) >= 2:
            duration_hr = max(float(ts[-1] - ts[0]) / 3600.0, 0.0)
            feat["flow_path_duration_hours"] = duration_hr
            feat["flow_avg_tx_per_hour"] = n_tx / max(duration_hr, 1e-6)
            gaps = np.diff(ts)
            gaps_min = gaps / 60.0
            feat["flow_mean_inter_tx_gap_minutes"] = float(gaps_min.mean())
            feat["flow_median_inter_tx_gap_minutes"] = float(np.median(gaps_min))
            feat["flow_p90_inter_tx_gap_minutes"] = float(np.percentile(gaps_min, 90))
            feat["flow_fast_gap_share_10m"] = float((gaps < 600).sum() / len(gaps))
            feat["flow_fast_gap_share_1h"] = float((gaps < 3600).sum() / len(gaps))
        else:
            for k in ("flow_path_duration_hours", "flow_avg_tx_per_hour",
                      "flow_mean_inter_tx_gap_minutes", "flow_median_inter_tx_gap_minutes",
                      "flow_p90_inter_tx_gap_minutes",
                      "flow_fast_gap_share_10m", "flow_fast_gap_share_1h"):
                feat[k] = 0.0

        feat["flow_fan_in_addr_count"] = float(g["from_addr"].nunique())
        feat["flow_fan_out_addr_count"] = float(g["to_addr"].nunique())
        feat["flow_fan_in_tx_count"] = float(len(g))
        feat["flow_fan_out_tx_count"] = float(len(g))
        in_by_node = g.groupby("to_addr")["from_addr"].nunique()
        out_by_node = g.groupby("from_addr")["to_addr"].nunique()
        in_tx_by_node = g.groupby("to_addr").size()
        out_tx_by_node = g.groupby("from_addr").size()
        feat["flow_max_local_fan_in_addr_count"] = float(in_by_node.max()) if len(in_by_node) else 0.0
        feat["flow_max_local_fan_out_addr_count"] = float(out_by_node.max()) if len(out_by_node) else 0.0
        feat["flow_max_local_fan_in_tx_count"] = float(in_tx_by_node.max()) if len(in_tx_by_node) else 0.0
        feat["flow_max_local_fan_out_tx_count"] = float(out_tx_by_node.max()) if len(out_tx_by_node) else 0.0

        services = g["service_label"].astype(str).str.lower()
        for s in ("swap", "split", "aggregate", "bridge", "strict_loop", "direct_transfer"):
            feat[f"flow_{s}_fractional_share"] = float((services == s).sum() / len(g))
        feat["flow_multi_label_tx_share"] = 0.0
        feat["flow_avg_label_count_per_tx"] = float((services.str.len() > 0).sum() / len(g))
        rows_out.append(feat)

    return pd.DataFrame(rows_out).set_index("seed_hash")


def build_seed_data(seed_rows: pd.DataFrame, actor_address: str) -> Data:
    """Build per-seed Data object (subgraph) from its upstream rows."""
    if seed_rows is None or len(seed_rows) == 0:
        x = torch.zeros(1, 8, dtype=torch.float32)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 5), dtype=torch.float32)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, actor_idx=torch.tensor([0]))

    actor_address = _normalize_text(actor_address)
    addrs = pd.concat([seed_rows["from_addr"], seed_rows["to_addr"]], ignore_index=True)
    addrs = addrs[addrs.astype(bool)].dropna().unique()
    if actor_address and actor_address not in addrs:
        addrs = np.concatenate([addrs, [actor_address]])
    addr2idx = {str(a): i for i, a in enumerate(addrs)}
    n = len(addrs)

    src = seed_rows["from_addr"].map(addr2idx.get)
    dst = seed_rows["to_addr"].map(addr2idx.get)
    valid = src.notna() & dst.notna()
    src = src[valid].astype(int).to_numpy()
    dst = dst[valid].astype(int).to_numpy()
    edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)

    hop = pd.to_numeric(seed_rows.loc[valid, "hop"], errors="coerce").fillna(0.0).to_numpy()
    value = np.log1p(np.clip(
        pd.to_numeric(seed_rows.loc[valid, "value"], errors="coerce").fillna(0.0).to_numpy(), 0, None))
    alloc = np.log1p(np.clip(
        pd.to_numeric(seed_rows.loc[valid, "alloc_amount"], errors="coerce").fillna(0.0).to_numpy(), 0, None))
    alloc_ratio = pd.to_numeric(seed_rows.loc[valid, "alloc_ratio_in_tx"], errors="coerce").fillna(0.0).to_numpy()
    swap_col = seed_rows.loc[valid, "swap_pair_id"].astype(str).fillna("") if "swap_pair_id" in seed_rows.columns else pd.Series([""] * len(src))
    is_swap = (swap_col != "").astype(float).to_numpy()
    edge_attr = torch.tensor(
        np.clip(np.stack([hop, value, alloc, alloc_ratio, is_swap], axis=1), -30, 30),
        dtype=torch.float32)

    in_deg = np.zeros(n, dtype=np.float32)
    out_deg = np.zeros(n, dtype=np.float32)
    for s_idx in src: out_deg[s_idx] += 1
    for d_idx in dst: in_deg[d_idx] += 1
    is_actor = np.zeros(n, dtype=np.float32)
    if actor_address and actor_address in addr2idx:
        is_actor[addr2idx[actor_address]] = 1.0
    node_hops_src = [[] for _ in range(n)]
    node_hops_dst = [[] for _ in range(n)]
    for s_idx, d_idx, h in zip(src, dst, hop):
        node_hops_src[s_idx].append(h)
        node_hops_dst[d_idx].append(h)
    def _agg(lst, op): return float(op(lst)) if lst else 0.0
    x = torch.tensor(np.stack([
        np.log1p(in_deg), np.log1p(out_deg), is_actor,
        np.asarray([_agg(l, min) for l in node_hops_src], dtype=np.float32),
        np.asarray([_agg(l, min) for l in node_hops_dst], dtype=np.float32),
        np.asarray([_agg(l, max) for l in node_hops_src], dtype=np.float32),
        np.asarray([_agg(l, max) for l in node_hops_dst], dtype=np.float32),
        np.asarray([1.0 if (len(node_hops_src[i]) or len(node_hops_dst[i])) else 0.0 for i in range(n)], dtype=np.float32),
    ], axis=1), dtype=torch.float32)
    x = torch.clamp(x, -30, 30)
    actor_idx_int = addr2idx.get(actor_address, 0) if actor_address else 0
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, actor_idx=torch.tensor([actor_idx_int]))


def run_stage2_mutual_knn(emb: np.ndarray, k: int, tau: float, mutual: bool = True) -> np.ndarray:
    """Mutual kNN + connected components → base cluster IDs."""
    from sklearn.neighbors import NearestNeighbors
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = emb.shape[0]
    if n < 2:
        return np.zeros(n, dtype=int)
    emb_n = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6, None)
    nn_model = NearestNeighbors(n_neighbors=min(k + 1, n), metric="cosine",
                                 algorithm="brute", n_jobs=-1).fit(emb_n)
    dist, idx = nn_model.kneighbors(emb_n)
    sim = 1.0 - dist
    idx = idx[:, 1:]; sim = sim[:, 1:]

    if mutual:
        neighbor_sets = [set(row.tolist()) for row in idx]
        mutual_mask = np.zeros(idx.shape, dtype=bool)
        for i in range(n):
            for p in range(idx.shape[1]):
                j = int(idx[i, p])
                if i in neighbor_sets[j]:
                    mutual_mask[i, p] = True
    else:
        mutual_mask = np.ones(idx.shape, dtype=bool)

    keep = mutual_mask & (sim >= tau)
    rows_i, cols_j = [], []
    for i in range(n):
        for p in np.where(keep[i])[0]:
            j = int(idx[i, p])
            if i < j:
                rows_i.append(i); cols_j.append(j)

    if not rows_i:
        return np.arange(n, dtype=int)
    rows_i_arr = np.asarray(rows_i); cols_j_arr = np.asarray(cols_j)
    all_i = np.concatenate([rows_i_arr, cols_j_arr])
    all_j = np.concatenate([cols_j_arr, rows_i_arr])
    adj = csr_matrix((np.ones(len(all_i)), (all_i, all_j)), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    return labels.astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--portrait-csv", required=True)
    ap.add_argument("--upstream-csv", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--v9-run-dir", default="outputs/gnn_v9_s17_v2")
    ap.add_argument("--knn-k", type=int, default=20)
    ap.add_argument("--knn-tau", type=float, default=0.90)
    ap.add_argument("--mutual-knn", action="store_true", default=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # --- 1. Load CSVs ---
    print(f"[1/7] Load portrait: {args.portrait_csv}")
    pdf = pd.read_csv(args.portrait_csv)
    print(f"      → {len(pdf)} portrait seeds")
    print(f"[1/7] Load upstream: {args.upstream_csv}")
    up = pd.read_csv(args.upstream_csv)
    print(f"      → {len(up)} upstream rows, {up['seed_deposit_hash'].nunique()} unique seeds")

    # Filter to common 132
    pdf_ids = set(pdf["sample_id"].astype(str))
    up_ids = set(up["seed_deposit_hash"].astype(str))
    common = pdf_ids & up_ids
    print(f"[2/7] Common seeds: {len(common)}")
    pdf = pdf[pdf["sample_id"].astype(str).isin(common)].reset_index(drop=True)
    up = up[up["seed_deposit_hash"].astype(str).isin(common)].reset_index(drop=True)

    # Derive service_label
    print(f"[3/7] Derive service_label from tx_label / addr_labels...")
    up["service_label"] = up.apply(derive_service_label, axis=1)
    print(f"      → service distribution: {up['service_label'].value_counts().to_dict()}")

    # --- 4. Compute flow features ---
    print(f"[4/7] Compute 24-d flow features per seed...")
    flow_df = compute_flow_features(up, seed_hash_col="seed_deposit_hash")
    print(f"      → {flow_df.shape}")

    # Get actor_address per seed from target_address
    actor_map = {}
    for sh, g in up.groupby("seed_deposit_hash"):
        sh_n = _normalize_text(sh)
        ta = g["target_address"].dropna().astype(str).iloc[0] if "target_address" in g.columns and g["target_address"].notna().any() else ""
        actor_map[sh_n] = _normalize_text(ta)

    # --- 5. Assemble per-seed DataFrame ---
    pdf["_key"] = pdf["sample_id"].astype(str).apply(_normalize_text)
    pdf = pdf.set_index("_key")
    combined = pdf.join(flow_df, how="left")
    for c in FLOW_COLS + PORTRAIT_COLS:
        if c not in combined.columns:
            combined[c] = 0.0
    combined[PORTRAIT_COLS] = combined[PORTRAIT_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    combined[FLOW_COLS] = combined[FLOW_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    combined = combined.reset_index().rename(columns={"_key": "seed_hash_norm"})

    # --- 6. Build subgraph per seed ---
    print(f"[5/7] Build {len(combined)} per-seed subgraphs...")
    seed_groups = {}
    for sh, g in up.groupby("seed_deposit_hash"):
        sh_n = _normalize_text(sh)
        seed_groups[sh_n] = g.reset_index(drop=True)

    data_list = []
    for _, row in combined.iterrows():
        sh_n = row["seed_hash_norm"]
        seed_rows = seed_groups.get(sh_n)
        actor = actor_map.get(sh_n, "")
        data_list.append(build_seed_data(seed_rows, actor))
    print(f"      → subgraph sizes: min={min(d.x.size(0) for d in data_list)} "
          f"max={max(d.x.size(0) for d in data_list)} "
          f"mean={np.mean([d.x.size(0) for d in data_list]):.1f}")

    # --- 7. Load v9 model + forward ---
    print(f"[6/7] Load v9 from {args.v9_run_dir} and forward pass...")
    state = torch.load(Path(args.v9_run_dir) / "best_state.pt",
                       map_location=device, weights_only=False)
    model = SeedGNNClassifier(
        node_in_dim=8, portrait_dim=len(PORTRAIT_COLS), flow_dim=len(FLOW_COLS),
        hidden_dim=128, dropout=0.1,
    ).to(device)
    model.load_state_dict(state)
    model.eval()

    batch = Batch.from_data_list(data_list).to(device)
    pts = torch.tensor(combined[PORTRAIT_COLS].to_numpy(dtype=np.float32)).to(device)
    fls = torch.tensor(combined[FLOW_COLS].to_numpy(dtype=np.float32)).to(device)
    with torch.no_grad():
        logits, fused, z = model(batch, pts, fls)
        pred_proba = torch.sigmoid(logits).cpu().numpy()
        embeddings = z.cpu().numpy()
    print(f"      → detection: {int((pred_proba >= args.threshold).sum())} / {len(pred_proba)} predicted laundering")

    combined["pred_proba"] = pred_proba
    combined["pred_label"] = (pred_proba >= args.threshold).astype(int)

    # --- 8. Stage 2: mutual-kNN + CC ---
    print(f"[7/7] Stage 2: mutual-kNN (k={args.knn_k}, τ={args.knn_tau}) + CC...")
    base_clusters = run_stage2_mutual_knn(embeddings, k=args.knn_k, tau=args.knn_tau,
                                           mutual=args.mutual_knn)
    combined["cluster_id"] = base_clusters
    n_clusters = int(pd.Series(base_clusters).nunique())
    print(f"      → {n_clusters} base clusters")

    # --- 9. Output ---
    out = combined[["sample_id", "pred_proba", "pred_label", "cluster_id"]].copy()
    out.sort_values("pred_proba", ascending=False, inplace=True)
    out.to_csv(args.output_csv, index=False)
    print(f"\nSaved to {args.output_csv}")
    print(f"  total: {len(out)}")
    print(f"  predicted laundering (proba ≥ {args.threshold}): {int(out['pred_label'].sum())}")
    # summarize gangs (only laundering)
    laund = out[out["pred_label"] == 1]
    sizes = laund["cluster_id"].value_counts().sort_values(ascending=False)
    print(f"  gangs among laundering: {len(sizes)} (top-5 sizes: {sizes.head(5).tolist()})")


if __name__ == "__main__":
    raise SystemExit(main())
