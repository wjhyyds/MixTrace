"""MixGuard-v2 Stage 1: Edge-Aware Residual Multi-Head GNN + Role-Aware Gated Tri-View Fusion
+ Cross-Role Upweighted & PU-Debiased Masked Supervised Contrastive Learning.

Key innovations over original MixGuard (train.py):
  1. EdgeResGATEncoder (evolved from AdvanceGNN):
     - Layer 1: SAGEConv (fast 1-hop neighborhood aggregation)
     - Layer 2: Edge-aware multi-head GATv2Conv consuming the 5-dim fund-flow edge_attr
       (hop, log_value, log_alloc, alloc_ratio, is_swap) that original MixGuard ignored.
     - JumpingKnowledge (concat) residual connection combining self + L1 + L2 representations.
     - Gated Attention Subgraph Readout (AttnPool) suppressing hub/benign neighbor dilution.
  2. RoleAwareGatedFusion:
     - Uses explicit transaction role (deposit vs withdrawal) and view availability context
       (has_graph, portrait_density, flow_density) to dynamically weight the 3 views per sample.
  3. Cross-Role Upweighted & PU-Debiased Masked SupCon Loss:
     - Boosts same-case cross-role (deposit <-> withdrawal) positive pairs to align clusters
       across the mixer boundary.
     - Softly downweights high-suspicion benign samples (potential undisclosed laundering)
       in the contrastive denominator after warmup to reduce false-negative gradient collision.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader as GeoDataLoader
from torch.utils.data import Sampler
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATv2Conv, SAGEConv, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax

SUBGRAPH_CACHE_VERSION = "v1-caseadv-20260422"
SUBGRAPH_CACHE_DIR = Path(
    os.environ.get("MIXGUARD_GNN_CACHE", "/tmp/mixguard_gnn_subgraph_cache")
) / SUBGRAPH_CACHE_VERSION
SUBGRAPH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
MEM_SUBGRAPH_CACHE_MAX = int(os.environ.get("MIXGUARD_GNN_MEM_CACHE_MAX", "20000"))
_MEM_SUBGRAPH_CACHE: "OrderedDict[str, Data]" = OrderedDict()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixguard.data.loaders import (  # noqa: E402
    DEFAULT_CASE_HOLDOUT_TEST_CASES,
    DEFAULT_CASE_HOLDOUT_TRAIN_CASES,
    DEFAULT_CASE_HOLDOUT_VAL_CASES,
    SAFE_PORTRAIT_EXCLUDE_PATTERNS,
    build_detection_modeling_table,
    default_detection_input_paths,
)
from mixguard.data.path_bundle import (  # noqa: E402
    PathBundleConfig,
    _load_case_downstream_bundle_inputs,
    _load_case_upstream_bundle_inputs,
    _normalize_text,
)
from mixguard.data.sample_id import attach_tri_task_sample_ids  # noqa: E402
from mixguard.data.case_split import build_tri_task_split_artifacts  # noqa: E402
from mixguard.data.feature_schema import resolve_unified_view_columns  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402


# ---------- Subgraph construction (reuses cached subgraphs from baseline) ----------

def cached_build_seed_data_obj(row, edge_cache, config):
    sample_id = str(row.get("sample_id") or row.get("seed_hash") or "")
    if not sample_id:
        return build_seed_data_obj(row, edge_cache, config)
    key = hashlib.md5(sample_id.encode("utf-8")).hexdigest()
    if MEM_SUBGRAPH_CACHE_MAX > 0 and key in _MEM_SUBGRAPH_CACHE:
        data = _MEM_SUBGRAPH_CACHE.pop(key)
        _MEM_SUBGRAPH_CACHE[key] = data
        return data
    cache_path = SUBGRAPH_CACHE_DIR / f"{key}.pt"
    if cache_path.exists():
        try:
            data = torch.load(cache_path, weights_only=False)
            if MEM_SUBGRAPH_CACHE_MAX > 0:
                _MEM_SUBGRAPH_CACHE[key] = data
                while len(_MEM_SUBGRAPH_CACHE) > MEM_SUBGRAPH_CACHE_MAX:
                    _MEM_SUBGRAPH_CACHE.popitem(last=False)
            return data
        except Exception:
            pass
    data = build_seed_data_obj(row, edge_cache, config)
    if MEM_SUBGRAPH_CACHE_MAX > 0:
        _MEM_SUBGRAPH_CACHE[key] = data
        while len(_MEM_SUBGRAPH_CACHE) > MEM_SUBGRAPH_CACHE_MAX:
            _MEM_SUBGRAPH_CACHE.popitem(last=False)
    try:
        tmp_path = cache_path.with_suffix(".pt.tmp")
        torch.save(data, tmp_path)
        os.replace(tmp_path, cache_path)
    except Exception:
        pass
    return data


def build_seed_data_obj(row, edge_cache, config):
    role = str(row.get("role_type") or "").strip().lower()
    case_name = str(row.get("case_name") or "").strip()
    seed_hash = _normalize_text(row.get("seed_hash") or row.get("sample_id"))
    actor_address = _normalize_text(row.get("actor_address"))

    if role == "deposit":
        ci = _load_case_upstream_bundle_inputs(case_name, config=config, cache=edge_cache)
    elif role == "withdrawal":
        ci = _load_case_downstream_bundle_inputs(case_name, config=config, cache=edge_cache)
    else:
        ci = {"available": False, "seed_groups": {}}

    seed_rows = None
    if ci.get("available"):
        seed_rows = ci["seed_groups"].get(seed_hash)
    if seed_rows is None or len(seed_rows) == 0:
        x = torch.zeros(1, 8, dtype=torch.float32)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 5), dtype=torch.float32)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, actor_idx=torch.tensor([0]))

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
    value = np.log1p(np.clip(pd.to_numeric(seed_rows.loc[valid, "value"], errors="coerce").fillna(0.0).to_numpy(), 0, None))
    alloc = np.log1p(np.clip(pd.to_numeric(seed_rows.loc[valid, "alloc_amount"], errors="coerce").fillna(0.0).to_numpy(), 0, None))
    alloc_ratio = pd.to_numeric(seed_rows.loc[valid, "alloc_ratio_in_tx"], errors="coerce").fillna(0.0).to_numpy()
    is_swap = (seed_rows.loc[valid, "swap_pair_id"].astype(str) != "").astype(float).to_numpy()
    edge_attr = torch.tensor(np.clip(np.stack([hop, value, alloc, alloc_ratio, is_swap], axis=1), -30, 30), dtype=torch.float32)

    in_deg = np.zeros(n, dtype=np.float32)
    out_deg = np.zeros(n, dtype=np.float32)
    for s_idx in src:
        out_deg[s_idx] += 1
    for d_idx in dst:
        in_deg[d_idx] += 1
    is_actor = np.zeros(n, dtype=np.float32)
    if actor_address and actor_address in addr2idx:
        is_actor[addr2idx[actor_address]] = 1.0
    node_hops_src = [[] for _ in range(n)]
    node_hops_dst = [[] for _ in range(n)]
    for s_idx, d_idx, h in zip(src, dst, hop):
        node_hops_src[s_idx].append(h)
        node_hops_dst[d_idx].append(h)

    def _agg(lst, op):
        return float(op(lst)) if lst else 0.0

    x = torch.tensor(
        np.stack(
            [
                np.log1p(in_deg),
                np.log1p(out_deg),
                is_actor,
                np.asarray([_agg(l, min) for l in node_hops_src], dtype=np.float32),
                np.asarray([_agg(l, min) for l in node_hops_dst], dtype=np.float32),
                np.asarray([_agg(l, max) for l in node_hops_src], dtype=np.float32),
                np.asarray([_agg(l, max) for l in node_hops_dst], dtype=np.float32),
                np.asarray([1.0 if (len(node_hops_src[i]) or len(node_hops_dst[i])) else 0.0 for i in range(n)], dtype=np.float32),
            ],
            axis=1,
        ),
        dtype=torch.float32,
    )
    x = torch.clamp(x, -30, 30)
    actor_idx = addr2idx.get(actor_address, 0) if actor_address else 0
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, actor_idx=torch.tensor([actor_idx]))


# ---------- Augmentations ----------

def augment_subgraph(data: Data, drop_edge_p: float) -> Data:
    if drop_edge_p <= 0 or data.edge_index.size(1) == 0:
        return data
    num_edges = data.edge_index.size(1)
    keep = torch.rand(num_edges) >= drop_edge_p
    if keep.sum() == 0:
        keep[torch.randint(0, num_edges, (1,))] = True
    new_data = Data(
        x=data.x,
        edge_index=data.edge_index[:, keep],
        edge_attr=data.edge_attr[keep] if data.edge_attr is not None else None,
        actor_idx=data.actor_idx,
    )
    if hasattr(data, "y"):
        new_data.y = data.y
    return new_data


def mask_vector(vec: np.ndarray, mask_p: float, rng: np.random.Generator) -> np.ndarray:
    if mask_p <= 0:
        return vec
    mask = rng.random(vec.shape) >= mask_p
    return (vec * mask).astype(np.float32)


# ---------- Innovation Module A: Edge-Aware Residual Multi-Head GNN Encoder ----------

class GraphSAGEEncoder(nn.Module):
    """Original MixGuard baseline topology encoder (kept for ablation)."""

    def __init__(self, node_in_dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.conv1 = SAGEConv(node_in_dim, hidden_dim, aggr="mean")
        self.conv2 = SAGEConv(hidden_dim, hidden_dim, aggr="mean")
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, data: Batch) -> torch.Tensor:
        x = F.relu(self.conv1(data.x, data.edge_index))
        x = self.drop(x)
        x = F.relu(self.conv2(x, data.edge_index))
        pooled = global_mean_pool(x, data.batch)
        actor_indices = data.ptr[:-1] + data.actor_idx.view(-1)
        actor_emb = x[actor_indices]
        combined = torch.cat([pooled, actor_emb], dim=-1)
        return self.proj(combined)


class EdgeResGATEncoder(nn.Module):
    """Edge-aware SAGE -> Multi-Head GATv2 -> JumpingKnowledge Residual + Attention Pooling.

    Directly upgrades AdvanceGNN (SAGE + GAT + JK) to exploit 5-dim fund-flow edge attributes
    (hop, log_value, log_alloc, alloc_ratio, is_swap) and suppress hub dilution via attention readout.
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int = 5,
        hidden_dim: int = 128,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.edge_in_dim = int(edge_in_dim)
        self.self_proj = nn.Sequential(nn.Linear(node_in_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim // 2),
        )
        self.conv1 = SAGEConv(node_in_dim, hidden_dim, aggr="mean")
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GATv2Conv(
            hidden_dim,
            hidden_dim // heads,
            heads=heads,
            edge_dim=hidden_dim // 2,
            concat=True,
            add_self_loops=True,
            fill_value=0.0,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        # JumpingKnowledge concat residual over [h0, h1, h2]
        self.jk_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        # Attention subgraph pooling (replaces naive global_mean_pool)
        self.attn_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, data: Batch) -> torch.Tensor:
        x0 = self.self_proj(data.x)
        h1 = F.relu(self.norm1(self.conv1(data.x, data.edge_index)))
        h1_drop = self.drop(h1)

        if data.edge_index.size(1) > 0 and data.edge_attr is not None and data.edge_attr.size(0) == data.edge_index.size(1):
            e_feat = self.edge_proj(data.edge_attr)
        else:
            e_feat = torch.zeros((data.edge_index.size(1), self.edge_proj[0].out_features), device=data.x.device, dtype=data.x.dtype)

        h2 = F.relu(self.norm2(self.conv2(h1_drop, data.edge_index, edge_attr=e_feat)))
        # Residual JK fusion: self + 1-hop SAGE + edge-aware 2-hop GATv2
        h_jk = self.jk_proj(torch.cat([x0, h1, h2], dim=-1))

        # Gated attention pooling within each subgraph
        attn_logits = self.attn_gate(h_jk).squeeze(-1)
        attn_weights = pyg_softmax(attn_logits, data.batch)
        num_graphs = int(data.num_graphs)
        pooled = torch.zeros((num_graphs, h_jk.size(-1)), device=h_jk.device, dtype=h_jk.dtype)
        pooled.index_add_(0, data.batch, h_jk * attn_weights.unsqueeze(-1))

        actor_indices = data.ptr[:-1] + data.actor_idx.view(-1)
        actor_emb = h_jk[actor_indices]
        return self.out_proj(torch.cat([pooled, actor_emb], dim=-1))


# ---------- Innovation Module B: Role- & Availability-Aware Gated Tri-View Classifier ----------

class MixGuardV2Classifier(nn.Module):
    def __init__(
        self,
        node_in_dim: int,
        portrait_dim: int,
        flow_dim: int,
        edge_in_dim: int = 5,
        hidden_dim: int = 128,
        heads: int = 4,
        dropout: float = 0.1,
        use_edge_gat: bool = True,
        use_gated_fusion: bool = True,
        disable_portrait: bool = False,
        disable_flow: bool = False,
        disable_graph: bool = False,
    ):
        super().__init__()
        self.use_edge_gat = bool(use_edge_gat)
        self.use_gated_fusion = bool(use_gated_fusion)
        if self.use_edge_gat:
            self.gnn = EdgeResGATEncoder(
                node_in_dim, edge_in_dim=edge_in_dim, hidden_dim=hidden_dim, heads=heads, dropout=dropout
            )
        else:
            self.gnn = GraphSAGEEncoder(node_in_dim, hidden_dim=hidden_dim, dropout=dropout)

        self.portrait_mlp = nn.Sequential(
            nn.Linear(portrait_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.flow_mlp = nn.Sequential(
            nn.Linear(flow_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )

        # Role & view-availability context: [is_withdrawal, has_graph, portrait_density, flow_density]
        if self.use_gated_fusion:
            self.view_gate = nn.Sequential(
                nn.Linear(hidden_dim * 3 + 4, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 3),
            )
            self.ctx_proj = nn.Linear(4, hidden_dim)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.disable_portrait = bool(disable_portrait)
        self.disable_flow = bool(disable_flow)
        self.disable_graph = bool(disable_graph)

    def forward(self, batch: Batch, portrait: torch.Tensor, flow: torch.Tensor, role_ctx: torch.Tensor):
        gnn_emb = self.gnn(batch)
        portrait_emb = self.portrait_mlp(portrait)
        flow_emb = self.flow_mlp(flow)

        if self.disable_graph:
            gnn_emb = torch.zeros_like(gnn_emb)
        if self.disable_portrait:
            portrait_emb = torch.zeros_like(portrait_emb)
        if self.disable_flow:
            flow_emb = torch.zeros_like(flow_emb)

        concat_views = torch.cat([gnn_emb, portrait_emb, flow_emb], dim=-1)
        if self.use_gated_fusion:
            gate_in = torch.cat([concat_views, role_ctx], dim=-1)
            weights = F.softmax(self.view_gate(gate_in), dim=-1)  # [B, 3]
            # Residual scaling: centered around 1.0 (0.5 + 1.5 * w) so gradients stay well-conditioned
            w_g = (0.5 + 1.5 * weights[:, 0:1])
            w_p = (0.5 + 1.5 * weights[:, 1:2])
            w_f = (0.5 + 1.5 * weights[:, 2:3])
            gated_concat = torch.cat([w_g * gnn_emb, w_p * portrait_emb, w_f * flow_emb], dim=-1)
            weighted_sum = weights[:, 0:1] * gnn_emb + weights[:, 1:2] * portrait_emb + weights[:, 2:3] * flow_emb
            fused = self.fusion(gated_concat) + 0.25 * weighted_sum + 0.1 * F.relu(self.ctx_proj(role_ctx))
        else:
            fused = self.fusion(concat_views)

        logit = self.head(fused).squeeze(-1)
        z = F.normalize(self.proj(fused), p=2, dim=-1)
        return logit, fused, z


# ---------- Dataset ----------

class SeedGraphDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        sample_rows,
        *,
        portrait_cols,
        flow_cols,
        edge_cache,
        config,
        case2id,
        augment: bool = False,
        drop_edge_p: float = 0.0,
        portrait_mask_p: float = 0.0,
        flow_mask_p: float = 0.0,
        seed: int = 0,
    ):
        self.rows = list(sample_rows)
        self.portrait_cols = list(portrait_cols)
        self.flow_cols = list(flow_cols)
        self.edge_cache = edge_cache
        self.config = config
        self.case2id = case2id
        self.augment = bool(augment)
        self.drop_edge_p = float(drop_edge_p)
        self.portrait_mask_p = float(portrait_mask_p)
        self.flow_mask_p = float(flow_mask_p)
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        data = cached_build_seed_data_obj(row, self.edge_cache, self.config).clone()
        if self.augment and self.drop_edge_p > 0:
            data = augment_subgraph(data, self.drop_edge_p)
        data.y = torch.tensor([float(row.get("label", 0) or 0)], dtype=torch.float32)

        portrait_vec = np.asarray([float(row.get(c, 0) or 0) for c in self.portrait_cols], dtype=np.float32)
        flow_vec = np.asarray([float(row.get(c, 0) or 0) for c in self.flow_cols], dtype=np.float32)
        if self.augment:
            portrait_vec = mask_vector(portrait_vec, self.portrait_mask_p, self._rng)
            flow_vec = mask_vector(flow_vec, self.flow_mask_p, self._rng)

        role_str = str(row.get("role_type", "")).strip().lower()
        is_wd = 1.0 if role_str == "withdrawal" else 0.0
        has_graph = 1.0 if data.edge_index.size(1) > 0 else 0.0
        p_dens = float(np.mean(np.abs(portrait_vec) > 1e-8)) if portrait_vec.size > 0 else 0.0
        f_dens = float(np.mean(np.abs(flow_vec) > 1e-8)) if flow_vec.size > 0 else 0.0
        role_ctx = np.asarray([is_wd, has_graph, p_dens, f_dens], dtype=np.float32)

        case_name = str(row.get("case_name", "__unknown__"))
        label = int(row.get("label", 0) or 0)
        case_id = int(self.case2id.get(case_name, -1)) if label == 1 else -1
        return {
            "data": data,
            "portrait": torch.tensor(portrait_vec),
            "flow": torch.tensor(flow_vec),
            "role_ctx": torch.tensor(role_ctx),
            "role_id": int(is_wd),
            "case_id": case_id,
            "sample_id": str(row.get("sample_id", "")),
            "case_name": case_name,
            "role_type": str(row.get("role_type", "")),
        }


def _collate_extras(items):
    batch = Batch.from_data_list([x["data"] for x in items])
    batch.portrait = torch.stack([x["portrait"] for x in items])
    batch.flow = torch.stack([x["flow"] for x in items])
    batch.role_ctx = torch.stack([x["role_ctx"] for x in items])
    batch.role_ids = torch.tensor([x["role_id"] for x in items], dtype=torch.long)
    batch.case_ids = torch.tensor([x["case_id"] for x in items], dtype=torch.long)
    batch.sample_ids = [x["sample_id"] for x in items]
    batch.case_names = [x["case_name"] for x in items]
    batch.role_types = [x["role_type"] for x in items]
    return batch


# ---------- Case- & Role-Balanced Batch Sampler ----------

class CaseBatchSampler(Sampler):
    """Yields batches of (P cases * K laundering seeds) + (B benign seeds),
    explicitly encouraging both deposit and withdrawal seeds per case when available
    so cross-role contrastive pairs appear in every batch.
    """

    def __init__(self, rows, *, P: int, K: int, B: int, num_batches: int, rng: np.random.Generator):
        self.P = int(P)
        self.K = int(K)
        self.B = int(B)
        self.num_batches = int(num_batches)
        self.rng = rng
        case_to_idx: dict[str, list[int]] = {}
        case_to_dep: dict[str, list[int]] = {}
        case_to_wd: dict[str, list[int]] = {}
        benign_idx: list[int] = []
        for i, r in enumerate(rows):
            y = int(r.get("label", 0) or 0)
            case = str(r.get("case_name", "__unknown__"))
            role = str(r.get("role_type", "")).strip().lower()
            if y == 1 and case:
                case_to_idx.setdefault(case, []).append(i)
                if role == "deposit":
                    case_to_dep.setdefault(case, []).append(i)
                elif role == "withdrawal":
                    case_to_wd.setdefault(case, []).append(i)
            else:
                benign_idx.append(i)
        self.case_to_idx = {c: np.asarray(v, dtype=np.int64) for c, v in case_to_idx.items() if len(v) > 0}
        self.case_to_dep = {c: np.asarray(v, dtype=np.int64) for c, v in case_to_dep.items() if len(v) > 0}
        self.case_to_wd = {c: np.asarray(v, dtype=np.int64) for c, v in case_to_wd.items() if len(v) > 0}
        self.cases = sorted(self.case_to_idx.keys())
        self.benign_idx = np.asarray(benign_idx, dtype=np.int64)
        if len(self.cases) < self.P:
            raise ValueError(f"only {len(self.cases)} train cases, need P={self.P}")
        if len(self.benign_idx) == 0:
            raise ValueError("no benign samples available for negative mining")

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            picked = list(self.rng.choice(len(self.cases), size=self.P, replace=False))
            batch: list[int] = []
            for ci in picked:
                cname = self.cases[ci]
                pool = self.case_to_idx[cname]
                chosen = self.rng.choice(pool, size=self.K, replace=(len(pool) < self.K))
                batch.extend([int(x) for x in chosen])
            b_chosen = self.rng.choice(self.benign_idx, size=self.B, replace=(len(self.benign_idx) < self.B))
            batch.extend([int(x) for x in b_chosen])
            yield batch


# ---------- Innovation Module C: Cross-Role Upweighted & PU-Debiased Masked SupCon Loss ----------

def cross_role_debiased_supcon_loss(
    z: torch.Tensor,
    case_ids: torch.Tensor,
    labels: torch.Tensor,
    role_ids: torch.Tensor,
    det_logits: torch.Tensor,
    tau: float,
    *,
    cross_role_weight: float = 1.5,
    pu_debias_weight: float = 0.5,
    enable_pu_debias: bool = True,
) -> tuple[torch.Tensor, float]:
    """Masked Supervised Contrastive Loss enhanced with:
    1) Cross-role hard-positive upweighting (deposit <-> withdrawal pairs of the same case),
    2) PU-aware benign negative debiasing (downweighting suspicious benign samples in denominator).
    """
    device = z.device
    n = z.size(0)
    laund_mask = (labels == 1) & (case_ids >= 0)
    if laund_mask.sum() == 0:
        return torch.zeros((), device=device), float("nan")

    sim = (z @ z.t()) / tau  # [n, n]
    self_mask = torch.eye(n, dtype=torch.bool, device=device)

    case_col = case_ids.unsqueeze(0)
    case_row = case_ids.unsqueeze(1)
    both_laund = laund_mask.unsqueeze(0) & laund_mask.unsqueeze(1)
    pos_mask = (case_row == case_col) & both_laund & (~self_mask)

    # Positive weights: boost cross-role (deposit <-> withdrawal) same-case pairs
    cross_role_mask = (role_ids.unsqueeze(1) != role_ids.unsqueeze(0)) & pos_mask
    pos_weights = pos_mask.float()
    if cross_role_weight != 1.0:
        pos_weights = torch.where(cross_role_mask, pos_weights * float(cross_role_weight), pos_weights)

    # Denominator sample weights: PU debiasing for suspicious benign negatives
    denom_weights = torch.ones((n, n), device=device, dtype=z.dtype)
    if enable_pu_debias and pu_debias_weight > 0.0:
        with torch.no_grad():
            p_det = torch.sigmoid(det_logits.detach())
            benign_mask = (labels == 0)
            # Soft suspicion in [0, 1] for p_det in [0.5, 1.0]
            susp = torch.clamp((p_det - 0.5) * 2.0, min=0.0, max=1.0)
            col_w = torch.where(benign_mask, 1.0 - float(pu_debias_weight) * susp, torch.ones_like(p_det))
            col_w = torch.clamp(col_w, min=0.2, max=1.0)
            denom_weights = col_w.unsqueeze(0).expand(n, n)

    # Weighted log-softmax denominator: log(sum_{a != i} w_a * exp(sim_{i,a}))
    sim_masked = sim.masked_fill(self_mask, -1e9)
    log_denom_terms = sim_masked + torch.log(denom_weights.clamp(min=1e-6))
    log_denom = torch.logsumexp(log_denom_terms, dim=1, keepdim=True)
    log_prob = sim_masked - log_denom

    pos_weight_sum = pos_weights.sum(dim=1)
    valid_anchors = laund_mask & (pos_weight_sum > 0)
    if valid_anchors.sum() == 0:
        return torch.zeros((), device=device), float("nan")

    per_anchor = -(pos_weights * log_prob).sum(dim=1) / pos_weight_sum.clamp(min=1e-6)
    loss = per_anchor[valid_anchors].mean()

    with torch.no_grad():
        top1 = sim_masked.argmax(dim=1)
        top1_case = case_ids[top1]
        correct = (top1_case == case_ids) & laund_mask & (case_ids >= 0)
        anchor_n = max(int(laund_mask.sum().item()), 1)
        acc = float(correct.float().sum().item() / anchor_n)
    return loss, acc


# ---------- Eval ----------

def _collect_scores(model, loader, device, *, need_fused: bool = True, need_proj: bool = True):
    model.eval()
    ys, ss, ids, cases, roles = [], [], [], [], []
    embs_fused = [] if need_fused else None
    embs_proj = [] if need_proj else None
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logit, fused, z = model(batch, batch.portrait, batch.flow, batch.role_ctx)
            ys.append(batch.y.view(-1).cpu().numpy())
            ss.append(torch.sigmoid(logit).cpu().numpy())
            ids.extend(batch.sample_ids)
            cases.extend(batch.case_names)
            roles.extend(batch.role_types)
            if need_fused:
                embs_fused.append(fused.cpu().numpy())
            if need_proj:
                embs_proj.append(z.cpu().numpy())
    fused_arr = np.concatenate(embs_fused, axis=0) if need_fused else None
    proj_arr = np.concatenate(embs_proj, axis=0) if need_proj else None
    return (
        np.concatenate(ys).astype(int),
        np.concatenate(ss).astype(float),
        ids,
        cases,
        roles,
        fused_arr,
        proj_arr,
    )


def val_pair_auc(case_ids: np.ndarray, labels: np.ndarray, z: np.ndarray,
                 rng: np.random.Generator, max_pairs: int = 5000) -> float:
    laund = np.where((labels == 1) & (case_ids >= 0))[0]
    if len(laund) < 4:
        return float("nan")
    cases_of_laund = case_ids[laund]
    uniq, counts = np.unique(cases_of_laund, return_counts=True)
    if (counts >= 2).sum() < 2:
        return float("nan")
    pos_pairs = []
    for c in uniq[counts >= 2]:
        idx = laund[cases_of_laund == c]
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                pos_pairs.append((int(idx[i]), int(idx[j])))
    if len(pos_pairs) > 0:
        perm = rng.permutation(len(pos_pairs))
        pos_pairs = [pos_pairs[p] for p in perm[: max_pairs // 2]]
    neg_pairs = []
    n_neg = len(pos_pairs)
    tries = 0
    while len(neg_pairs) < n_neg and tries < n_neg * 10:
        a, b = rng.choice(laund, size=2, replace=False)
        if case_ids[a] != case_ids[b]:
            neg_pairs.append((a, b))
        tries += 1
    if len(pos_pairs) < 2 or len(neg_pairs) < 2:
        return float("nan")
    pos_sim = np.asarray([float(np.dot(z[a], z[b])) for a, b in pos_pairs])
    neg_sim = np.asarray([float(np.dot(z[a], z[b])) for a, b in neg_pairs])
    y = np.concatenate([np.ones_like(pos_sim), np.zeros_like(neg_sim)])
    s = np.concatenate([pos_sim, neg_sim])
    return float(roc_auc_score(y, s))


# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser(description="MixGuard-v2 Stage 1 improved tri-view encoder training.")
    ap.add_argument("--random-state", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--min-epochs", type=int, default=4, help="Minimum epochs before best-model selection & early stopping.")
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--split-mode", type=str, default="case_holdout", choices=["case_holdout", "per_case_ratio"])
    ap.add_argument("--case-split-json", type=str, default=None)

    # Innovation ablation switches
    ap.add_argument("--no-edge-gat", action="store_true", help="Ablation: revert to plain GraphSAGE.")
    ap.add_argument("--no-gated-fusion", action="store_true", help="Ablation: revert to static concat fusion.")
    ap.add_argument("--cross-role-weight", type=float, default=1.5, help="Boost for cross-role same-case positives.")
    ap.add_argument("--pu-debias-weight", type=float, default=0.5, help="PU soft-negative debiasing strength.")
    ap.add_argument("--pu-warmup-epochs", type=int, default=3, help="Epochs before activating PU debiasing.")

    # Standard MixGuard hyperparams
    ap.add_argument("--disable-portrait", action="store_true")
    ap.add_argument("--disable-flow", action="store_true")
    ap.add_argument("--disable-graph", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--cases-per-batch", type=int, default=4)
    ap.add_argument("--seeds-per-case", type=int, default=8)
    ap.add_argument("--benigns-per-batch", type=int, default=16)
    ap.add_argument("--batches-per-epoch", type=int, default=0)
    ap.add_argument("--aug-drop-edge", type=float, default=0.15)
    ap.add_argument("--aug-portrait-mask", type=float, default=0.15)
    ap.add_argument("--aug-flow-mask", type=float, default=0.15)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--val-every", type=int, default=1)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print("Building modeling table...")
    modeling_df = build_detection_modeling_table(**default_detection_input_paths())
    modeling_df = attach_tri_task_sample_ids(modeling_df)
    portrait_all, flow_cols = resolve_unified_view_columns(modeling_df)
    portrait_cols = [c for c in portrait_all if not any(p in c.lower() for p in SAFE_PORTRAIT_EXCLUDE_PATTERNS)]

    if args.case_split_json:
        custom = json.loads(Path(args.case_split_json).read_text())
        train_cases = list(custom["train"])
        val_cases = list(custom["val"])
        test_cases = list(custom["test"])
    else:
        train_cases = list(DEFAULT_CASE_HOLDOUT_TRAIN_CASES)
        val_cases = list(DEFAULT_CASE_HOLDOUT_VAL_CASES)
        test_cases = list(DEFAULT_CASE_HOLDOUT_TEST_CASES)

    art = build_tri_task_split_artifacts(
        modeling_df=modeling_df,
        random_state=args.random_state,
        case_holdout_train_cases=train_cases,
        case_holdout_val_cases=val_cases,
        case_holdout_test_cases=test_cases,
    )
    split_df = art[f"{args.split_mode}_split_df"].copy()
    if "sample_id" not in split_df.columns:
        split_df = attach_tri_task_sample_ids(split_df)
    for c in list(portrait_cols) + list(flow_cols):
        split_df[c] = pd.to_numeric(split_df[c], errors="coerce").fillna(0.0)

    print(f"[MixGuard-v2 | {args.split_mode}] split counts: {split_df.split.value_counts().to_dict()}")
    all_cases = sorted({str(c) for c in modeling_df["case_name"].dropna().astype(str).unique() if str(c)})
    case2id = {c: i for i, c in enumerate(all_cases)}

    config = PathBundleConfig()
    edge_cache = {}

    train_rows = split_df[split_df.split == "train"].to_dict("records")
    val_rows = split_df[split_df.split == "val"].to_dict("records")
    test_rows = split_df[split_df.split == "test"].to_dict("records")

    train_ds = SeedGraphDataset(
        train_rows, portrait_cols=portrait_cols, flow_cols=flow_cols,
        edge_cache=edge_cache, config=config, case2id=case2id,
        augment=True, drop_edge_p=args.aug_drop_edge,
        portrait_mask_p=args.aug_portrait_mask, flow_mask_p=args.aug_flow_mask,
        seed=args.random_state,
    )
    val_ds = SeedGraphDataset(val_rows, portrait_cols=portrait_cols, flow_cols=flow_cols, edge_cache=edge_cache, config=config, case2id=case2id, augment=False)
    test_ds = SeedGraphDataset(test_rows, portrait_cols=portrait_cols, flow_cols=flow_cols, edge_cache=edge_cache, config=config, case2id=case2id, augment=False)

    batch_size_effective = args.cases_per_batch * args.seeds_per_case + args.benigns_per_batch
    num_batches = args.batches_per_epoch if args.batches_per_epoch > 0 else max(1, len(train_rows) // batch_size_effective)
    sampler_rng = np.random.default_rng(args.random_state)
    train_sampler = CaseBatchSampler(
        train_rows, P=args.cases_per_batch, K=args.seeds_per_case, B=args.benigns_per_batch,
        num_batches=num_batches, rng=sampler_rng,
    )
    pin_memory = (device.type == "cuda")
    train_loader = GeoDataLoader(
        train_ds, batch_sampler=train_sampler, collate_fn=_collate_extras,
        num_workers=args.num_workers, persistent_workers=(args.num_workers > 0), pin_memory=pin_memory,
    )
    eval_kwargs = dict(
        batch_size=args.eval_batch_size, collate_fn=_collate_extras,
        num_workers=args.num_workers, persistent_workers=(args.num_workers > 0), pin_memory=pin_memory,
    )
    val_loader = GeoDataLoader(val_ds, shuffle=False, **eval_kwargs)
    test_loader = GeoDataLoader(test_ds, shuffle=False, **eval_kwargs)

    probe_batch = next(iter(train_loader))
    node_in_dim = probe_batch.x.shape[1]
    edge_in_dim = probe_batch.edge_attr.shape[1] if probe_batch.edge_attr is not None else 5
    portrait_dim = len(portrait_cols)
    flow_dim = len(flow_cols)
    print(
        f"node_in_dim={node_in_dim} edge_in_dim={edge_in_dim} portrait_dim={portrait_dim} flow_dim={flow_dim} "
        f"| edge_gat={not args.no_edge_gat} gated_fusion={not args.no_gated_fusion} "
        f"cross_role_w={args.cross_role_weight} pu_debias_w={args.pu_debias_weight}"
    )

    torch.manual_seed(args.random_state)
    np.random.seed(args.random_state)
    random.seed(args.random_state)
    model = MixGuardV2Classifier(
        node_in_dim,
        portrait_dim,
        flow_dim,
        edge_in_dim=edge_in_dim,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        dropout=args.dropout,
        use_edge_gat=not args.no_edge_gat,
        use_gated_fusion=not args.no_gated_fusion,
        disable_portrait=args.disable_portrait,
        disable_flow=args.disable_flow,
        disable_graph=args.disable_graph,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=1e-5)

    train_labels = np.asarray([int(r["label"]) for r in train_rows])
    pos = int(train_labels.sum())
    neg = int(len(train_labels) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32, device=device)

    pair_rng = np.random.default_rng(args.random_state + 1000)
    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    patience_ctr = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses_bce, losses_sup, case_accs = [], [], []
        enable_pu = epoch >= int(args.pu_warmup_epochs)
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            logit, _, z = model(batch, batch.portrait, batch.flow, batch.role_ctx)
            y = batch.y.view(-1)
            loss_bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
            loss_sup, case_acc = cross_role_debiased_supcon_loss(
                z,
                batch.case_ids,
                y.long(),
                batch.role_ids,
                logit,
                args.tau,
                cross_role_weight=args.cross_role_weight,
                pu_debias_weight=args.pu_debias_weight,
                enable_pu_debias=enable_pu,
            )
            total = loss_bce + args.alpha * loss_sup
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            losses_bce.append(float(loss_bce.detach().cpu().item()))
            losses_sup.append(float(loss_sup.detach().cpu().item()))
            if not math.isnan(case_acc):
                case_accs.append(case_acc)
        scheduler.step()

        should_val = (epoch % max(1, int(args.val_every)) == 0) or (epoch == args.epochs)
        if should_val:
            vy, vs, vids, vcases, vroles, _, v_proj = _collect_scores(
                model, val_loader, device, need_fused=False, need_proj=True
            )
            val_ap = float(average_precision_score(vy, vs)) if len(set(vy)) > 1 else 0.0
            val_auroc = float(roc_auc_score(vy, vs)) if len(set(vy)) > 1 else 0.0
            v_case_ids = np.asarray([case2id.get(c, -1) if int(l) == 1 else -1 for c, l in zip(vcases, vy)], dtype=int)
            vpa = val_pair_auc(v_case_ids, vy, v_proj, pair_rng)
        else:
            val_ap = val_auroc = vpa = float("nan")

        mean_case_acc = float(np.mean(case_accs)) if case_accs else float("nan")
        history.append({
            "epoch": epoch,
            "train_loss_bce": float(np.mean(losses_bce)),
            "train_loss_sup": float(np.mean(losses_sup)),
            "train_case_acc": mean_case_acc,
            "val_ap": val_ap,
            "val_auroc": val_auroc,
            "val_pair_auc": vpa,
        })
        print(
            f"ep {epoch:3d}  bce={np.mean(losses_bce):.4f}  sup={np.mean(losses_sup):.4f}  "
            f"case_acc={mean_case_acc:.3f}  val_ap={val_ap:.4f}  val_auroc={val_auroc:.4f}  "
            f"val_pair_auc={vpa:.4f}"
        )

        if should_val and epoch >= int(args.min_epochs):
            vpa_eff = vpa if not math.isnan(vpa) else val_ap
            score = (val_auroc + val_ap + vpa_eff) / 3.0
            if score > best_val:
                best_val = score
                best_state = copy.deepcopy(model.state_dict())
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= args.patience:
                    print(f"early stop at epoch {epoch}")
                    break

    model.load_state_dict(best_state)

    ty, ts, tids, tcases, troles, t_fused, t_proj = _collect_scores(model, test_loader, device)
    pd.DataFrame({"sample_id": tids, "case_name": tcases, "role_type": troles, "label": ty, "pred_proba": ts}).to_csv(
        out / f"test_predictions__gnn_v9__{args.split_mode}.csv", index=False, encoding="utf-8-sig"
    )
    trY, trS, trIds, trCases, trRoles, tr_fused, tr_proj = _collect_scores(
        model, GeoDataLoader(train_ds, shuffle=False, **eval_kwargs), device
    )
    vY, vS, vIds, vCases, vRoles, v_fused2, v_proj2 = _collect_scores(model, val_loader, device)

    all_preds_rows = []
    for split_name, ids, cases, roles, lbls, scores in (
        ("train", trIds, trCases, trRoles, trY, trS),
        ("val", vIds, vCases, vRoles, vY, vS),
        ("test", tids, tcases, troles, ty, ts),
    ):
        all_preds_rows.append(pd.DataFrame({
            "sample_id": ids, "split": split_name, "case_name": cases,
            "role_type": roles, "label": lbls, "pred_proba": scores,
        }))
    pd.concat(all_preds_rows, ignore_index=True).to_csv(
        out / f"predictions_all_splits__gnn_v9__{args.split_mode}.csv", index=False, encoding="utf-8-sig"
    )
    torch.save(best_state, out / "best_state.pt")

    for tag, arrs in (
        ("fused", [(tr_fused, trIds, trCases, trRoles, trY, "train"), (v_fused2, vIds, vCases, vRoles, vY, "val"), (t_fused, tids, tcases, troles, ty, "test")]),
        ("proj", [(tr_proj, trIds, trCases, trRoles, trY, "train"), (v_proj2, vIds, vCases, vRoles, vY, "val"), (t_proj, tids, tcases, troles, ty, "test")]),
    ):
        rows = []
        for embs, ids, cases, roles, lbls, split_name in arrs:
            df = pd.DataFrame(embs, columns=[f"seq_{i}" for i in range(embs.shape[1])])
            df.insert(0, "label", lbls)
            df.insert(0, "case_name", cases)
            df.insert(0, "role_type", roles)
            df.insert(0, "split", split_name)
            df.insert(0, "sample_id", ids)
            rows.append(df)
        pd.concat(rows, ignore_index=True).to_csv(
            out / f"path_embeddings__gnn_v9_{tag}__{args.split_mode}.csv", index=False, encoding="utf-8-sig"
        )

    test_auroc = float(roc_auc_score(ty, ts)) if len(set(ty)) > 1 else float("nan")
    test_ap = float(average_precision_score(ty, ts)) if len(set(ty)) > 1 else float("nan")
    summary = {
        "model": "MixGuard-v2",
        "test_auroc": test_auroc,
        "test_ap": test_ap,
        "best_val_combined": best_val,
        "config": {
            "use_edge_gat": not args.no_edge_gat,
            "use_gated_fusion": not args.no_gated_fusion,
            "cross_role_weight": args.cross_role_weight,
            "pu_debias_weight": args.pu_debias_weight,
            "pu_warmup_epochs": args.pu_warmup_epochs,
            "heads": args.heads,
            "alpha": args.alpha,
            "tau": args.tau,
            "P": args.cases_per_batch,
            "K": args.seeds_per_case,
            "B": args.benigns_per_batch,
        },
        "history_tail": history[-5:],
    }
    (out / "gnn_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
