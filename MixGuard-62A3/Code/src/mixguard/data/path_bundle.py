from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


UNKNOWN_CATEGORY = "__unknown__"
UPSTREAM_FILE_CANDIDATES = (
    "upstream_edges_multihop_del_small_amt.csv",
    "upstream_edges_multihop.csv",
    "upstream_all_transactions.csv",
    "benign_upstream_edges_multihop_del_small_amt.csv",
    "benign_upstream_edges_multihop.csv",
    "benign_upstream_all_transactions.csv",
)
DOWNSTREAM_FILE_CANDIDATES = (
    "downstream_edges_multihop.csv",
    "downstream_edges_multihop_del_small_amt.csv",
    "benign_downstream_edges_multihop.csv",
    "benign_downstream_edges_multihop_del_small_amt.csv",
)
# Maps modeling_df case_name to actual directory name under dataset_root.
# Used for both upstream and downstream resolution.
CASE_DIR_OVERRIDES: dict[str, str] = {
    "benign_upstream_0420": "benign_upstream",
    "benign_full_run_2026-03-31": "benign_downstream",
}
@dataclass(frozen=True)
class PathBundleConfig:
    max_paths: int = 8
    max_path_len: int = 8
    token_dim: int = 16
    mode: str = "upstream_real_bundle"
    dataset_root: str = str(Path(__file__).resolve().parents[4] / "dataset_linked")

    @property
    def total_token_slots(self) -> int:
        return int(self.max_paths) * int(self.max_path_len)

    @property
    def flat_capacity(self) -> int:
        return int(self.total_token_slots) * int(self.token_dim)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _normalize_text(value: object) -> str:
    text = str(value or "").strip().lower()
    return text if text and text != "nan" else ""


def _normalize_service_label(value: object) -> str:
    label = str(value or "").strip()
    return label if label and label.lower() != "nan" else UNKNOWN_CATEGORY


def _safe_float(value: object, default: float = 0.0) -> float:
    series = pd.to_numeric(pd.Series([value]), errors="coerce").fillna(default)
    return float(series.iloc[0])


def _log1p_signed(value: float) -> float:
    v = float(np.sign(value) * np.log1p(abs(value)))
    # Clip for numerical stability: benign upstream can have values up to 1e21.
    return float(np.clip(v, -30.0, 30.0))


def _resolve_case_dir(case_name: str, *, config: PathBundleConfig) -> Path:
    resolved_name = CASE_DIR_OVERRIDES.get(str(case_name), str(case_name))
    return Path(config.dataset_root) / resolved_name


def _resolve_first_existing_file(case_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        path = case_dir / name
        if path.exists():
            return path
    return None


def _prepare_edges_df(frame: pd.DataFrame, *, seed_key_column: str) -> pd.DataFrame:
    df = frame.copy()
    string_columns = [
        seed_key_column,
        "chain",
        "from_addr",
        "to_addr",
        "tx_hash",
        "token_contract",
        "swap_pair_id",
        "upstream_tx_hash",
    ]
    for column in string_columns:
        if column not in df.columns:
            df[column] = ""
        df[column] = df[column].map(_normalize_text)
    for column in ("symbol", "tx_type", "tx_label"):
        if column not in df.columns:
            df[column] = UNKNOWN_CATEGORY
        df[column] = df[column].map(_normalize_service_label)
    for column in ("hop", "tx_time", "value", "alloc_amount", "alloc_ratio_in_tx"):
        if column not in df.columns:
            df[column] = 0.0
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0.0)
    return df.reset_index(drop=True)


def _prepare_upstream_df(frame: pd.DataFrame) -> pd.DataFrame:
    return _prepare_edges_df(frame, seed_key_column="seed_deposit_hash")


def _prepare_downstream_df(frame: pd.DataFrame) -> pd.DataFrame:
    return _prepare_edges_df(frame, seed_key_column="seed_withdrawal_hash")


def _load_case_upstream_bundle_inputs(
    case_name: str,
    *,
    config: PathBundleConfig,
    cache: dict[str, dict[str, object]],
) -> dict[str, object]:
    return _load_case_edges_inputs(
        case_name,
        config=config,
        cache=cache,
        file_candidates=UPSTREAM_FILE_CANDIDATES,
        prepare_fn=_prepare_upstream_df,
        seed_key_column="seed_deposit_hash",
    )


def _load_case_downstream_bundle_inputs(
    case_name: str,
    *,
    config: PathBundleConfig,
    cache: dict[str, dict[str, object]],
) -> dict[str, object]:
    return _load_case_edges_inputs(
        case_name,
        config=config,
        cache=cache,
        file_candidates=DOWNSTREAM_FILE_CANDIDATES,
        prepare_fn=_prepare_downstream_df,
        seed_key_column="seed_withdrawal_hash",
    )


def _load_case_edges_inputs(
    case_name: str,
    *,
    config: PathBundleConfig,
    cache: dict[str, dict[str, object]],
    file_candidates: tuple[str, ...],
    prepare_fn,
    seed_key_column: str,
) -> dict[str, object]:
    normalized_case = str(case_name or "").strip()
    # Different cache namespace per direction to avoid collision.
    cache_key = f"{seed_key_column}::{normalized_case}"
    if cache_key in cache:
        return cache[cache_key]

    case_dir = _resolve_case_dir(normalized_case, config=config)
    edges_path = _resolve_first_existing_file(case_dir, file_candidates)

    if edges_path is None:
        cache[cache_key] = {
            "available": False,
            "seed_groups": {},
        }
        return cache[cache_key]

    edges_df = prepare_fn(pd.read_csv(edges_path))
    seed_groups: dict[str, pd.DataFrame] = {
        str(seed_hash): group.reset_index(drop=True)
        for seed_hash, group in edges_df.groupby(seed_key_column, sort=False, dropna=False)
        if str(seed_hash)
    }

    cache[cache_key] = {
        "available": True,
        "seed_groups": seed_groups,
    }
    return cache[cache_key]


def _branch_rows_from_origin(
    seed_rows: pd.DataFrame,
    origin_tx_hash: str,
    *,
    direction: str = "upstream",
) -> pd.DataFrame:
    """Expand a branch starting from origin_tx_hash.

    direction == "upstream" (default, for deposit seeds):
        traverse backwards via ``current_row.upstream_tx_hash`` to collect
        ancestors (hops AWAY from seed).
    direction == "downstream" (for withdrawal seeds):
        traverse outwards by finding rows whose ``upstream_tx_hash`` equals
        the current tx_hash — i.e. successors that reference me as their
        upstream (hops AWAY from seed).
    """
    if seed_rows.empty or not origin_tx_hash:
        return seed_rows.iloc[0:0].copy()
    working = seed_rows.copy()
    working["_tx_hash_norm"] = working["tx_hash"].map(_normalize_text)
    working["_upstream_tx_hash_norm"] = working["upstream_tx_hash"].map(_normalize_text)
    visited: set[str] = set()
    frontier: set[str] = {str(origin_tx_hash)}
    while frontier:
        next_frontier: set[str] = set()
        for tx_hash in frontier:
            if not tx_hash or tx_hash in visited:
                continue
            visited.add(tx_hash)
            if direction == "upstream":
                # Rows matching current tx_hash contribute their upstream_tx_hash
                # as ancestors to explore next.
                current_rows = working.loc[working["_tx_hash_norm"] == tx_hash]
                if current_rows.empty:
                    continue
                next_frontier.update(
                    current_rows["_upstream_tx_hash_norm"].replace("", pd.NA).dropna().tolist()
                )
            else:  # downstream
                # Successors are rows whose upstream_tx_hash == current tx_hash.
                successor_rows = working.loc[working["_upstream_tx_hash_norm"] == tx_hash]
                if successor_rows.empty:
                    continue
                next_frontier.update(
                    successor_rows["_tx_hash_norm"].replace("", pd.NA).dropna().tolist()
                )
        frontier = {item for item in next_frontier if item and item not in visited}
    branch_rows = working.loc[working["_tx_hash_norm"].isin(visited)].copy()
    return branch_rows.drop(columns=["_tx_hash_norm", "_upstream_tx_hash_norm"], errors="ignore").reset_index(drop=True)


def _ordered_branch_rows(branch_rows: pd.DataFrame, *, direction: str = "upstream") -> pd.DataFrame:
    """Order step-rows within a branch so that step_index reflects natural
    temporal flow from origin toward seed-neighborhood.

    upstream (deposit seeds):
        step 0 = farthest hop (root of chain), step N = hop=1 (right before seed)
        → hop DESCENDING, time ASCENDING (natural)
    downstream (withdrawal seeds):
        step 0 = hop=1 (right after seed), step N = farthest hop (final sink)
        → hop ASCENDING, time ASCENDING (natural)
    """
    if branch_rows.empty:
        return branch_rows.copy()
    ordered = branch_rows.copy()
    ordered["hop"] = pd.to_numeric(ordered["hop"], errors="coerce").fillna(0.0)
    ordered["tx_time"] = pd.to_numeric(ordered["tx_time"], errors="coerce").fillna(0.0)
    hop_ascending = (direction != "upstream")
    return ordered.sort_values(
        by=["hop", "tx_time", "tx_hash"],
        ascending=[hop_ascending, True, True],
        kind="stable",
    ).reset_index(drop=True)


def _empty_bundle(*, config: PathBundleConfig) -> dict[str, np.ndarray]:
    return {
        "path_tokens": np.zeros((int(config.max_paths), int(config.max_path_len), int(config.token_dim)), dtype=np.float32),
        "path_token_mask": np.zeros((int(config.max_paths), int(config.max_path_len)), dtype=bool),
        "path_mask": np.zeros((int(config.max_paths),), dtype=bool),
    }


def _build_token_from_row(
    row: Mapping[str, object],
    *,
    seed_time: float,
    seed_value: float,
    branch_rank: int,
    step_index: int,
    branch_alloc_total: float,
    branch_start_time: float,
    prev_time: float | None,
) -> np.ndarray:
    hop = _safe_float(row.get("hop"), default=0.0)
    tx_time = _safe_float(row.get("tx_time"), default=0.0)
    value = max(_safe_float(row.get("value"), default=0.0), 0.0)
    alloc_amount = max(_safe_float(row.get("alloc_amount"), default=0.0), 0.0)
    alloc_ratio_in_tx = np.clip(_safe_float(row.get("alloc_ratio_in_tx"), default=0.0), 0.0, 1.0)
    swap_pair_flag = 1.0 if _normalize_text(row.get("swap_pair_id")) else 0.0
    value_ratio_to_seed = value / seed_value if seed_value > 0 else 0.0
    alloc_ratio_to_branch = alloc_amount / branch_alloc_total if branch_alloc_total > 0 else 0.0
    delta_to_prev = 0.0 if prev_time is None else max(tx_time - float(prev_time), 0.0)
    delta_to_seed = max(seed_time - tx_time, 0.0) if seed_time > 0 else 0.0
    delta_to_branch_start = max(tx_time - branch_start_time, 0.0) if branch_start_time > 0 else 0.0

    return np.asarray(
        [
            float(hop),
            float(step_index),
            float(branch_rank),
            1.0 if step_index == 0 else 0.0,
            1.0 if int(hop) == 1 else 0.0,
            _log1p_signed(value),
            _log1p_signed(alloc_amount),
            float(alloc_ratio_in_tx),
            _log1p_signed(value_ratio_to_seed),
            float(alloc_ratio_to_branch),
            swap_pair_flag,
            _log1p_signed(delta_to_prev),
            _log1p_signed(delta_to_seed),
            _log1p_signed(delta_to_branch_start),
            1.0 if _normalize_service_label(row.get("tx_type")) != UNKNOWN_CATEGORY else 0.0,
            1.0 if _normalize_service_label(row.get("tx_label")) != UNKNOWN_CATEGORY else 0.0,
        ],
        dtype=np.float32,
    )


def _build_real_upstream_bundle_from_seed_rows(
    seed_rows: pd.DataFrame,
    *,
    seed_value: float,
    config: PathBundleConfig,
    direction: str = "upstream",
) -> dict[str, np.ndarray]:
    if seed_rows.empty:
        return _empty_bundle(config=config)

    seed_time = float(pd.to_numeric(seed_rows["tx_time"], errors="coerce").max()) if not seed_rows.empty else 0.0
    origin_rows = (
        seed_rows.loc[pd.to_numeric(seed_rows["hop"], errors="coerce").fillna(-1).eq(1)]
        .sort_values(by=["alloc_amount", "value", "tx_hash"], ascending=[False, False, True], kind="stable")
        .reset_index(drop=True)
    )
    if origin_rows.empty:
        return _empty_bundle(config=config)

    branch_records: list[dict[str, object]] = []
    for _, origin_row in origin_rows.iterrows():
        origin_tx_hash = _normalize_text(origin_row.get("tx_hash"))
        if not origin_tx_hash:
            continue
        branch_rows = _ordered_branch_rows(
            _branch_rows_from_origin(seed_rows, origin_tx_hash, direction=direction),
            direction=direction,
        )
        if branch_rows.empty:
            continue
        branch_alloc_total = float(pd.to_numeric(branch_rows["alloc_amount"], errors="coerce").fillna(0.0).sum())
        branch_value_total = float(pd.to_numeric(branch_rows["value"], errors="coerce").fillna(0.0).sum())
        branch_min_seed_gap = max(seed_time - float(pd.to_numeric(branch_rows["tx_time"], errors="coerce").fillna(0.0).max()), 0.0)
        branch_records.append(
            {
                "origin_tx_hash": origin_tx_hash,
                "rows": branch_rows,
                "branch_alloc_total": branch_alloc_total,
                "branch_value_total": branch_value_total,
                "branch_min_seed_gap": branch_min_seed_gap,
            }
        )

    if not branch_records:
        return _empty_bundle(config=config)

    branch_records.sort(
        key=lambda item: (
            -float(item["branch_alloc_total"]),
            -float(item["branch_value_total"]),
            float(item["branch_min_seed_gap"]),
            str(item["origin_tx_hash"]),
        )
    )

    bundle = np.zeros((int(config.max_paths), int(config.max_path_len), int(config.token_dim)), dtype=np.float32)
    token_mask = np.zeros((int(config.max_paths), int(config.max_path_len)), dtype=bool)
    path_mask = np.zeros((int(config.max_paths),), dtype=bool)

    for branch_rank, branch in enumerate(branch_records[: int(config.max_paths)]):
        rows = branch["rows"]
        branch_alloc_total = float(branch["branch_alloc_total"])
        branch_start_time = float(pd.to_numeric(rows["tx_time"], errors="coerce").fillna(0.0).min()) if not rows.empty else 0.0
        prev_time: float | None = None
        steps_written = 0
        for _, row in rows.iterrows():
            if steps_written >= int(config.max_path_len):
                break
            token = _build_token_from_row(
                row,
                seed_time=seed_time,
                seed_value=float(seed_value),
                branch_rank=branch_rank,
                step_index=steps_written,
                branch_alloc_total=branch_alloc_total,
                branch_start_time=branch_start_time,
                prev_time=prev_time,
            )
            bundle[branch_rank, steps_written, : int(config.token_dim)] = token[: int(config.token_dim)]
            token_mask[branch_rank, steps_written] = True
            path_mask[branch_rank] = True
            prev_time = _safe_float(row.get("tx_time"), default=0.0)
            steps_written += 1

    return {
        "path_tokens": bundle,
        "path_token_mask": token_mask,
        "path_mask": path_mask,
    }


def _squash_feature_vector(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.size == 0:
        return array
    return np.sign(array) * np.log1p(np.abs(array))


def build_flow_chunk_path_bundle(
    flow_features: np.ndarray,
    *,
    config: PathBundleConfig,
) -> dict[str, np.ndarray]:
    squashed = _squash_feature_vector(flow_features)
    bundle = np.zeros((int(config.max_paths), int(config.max_path_len), int(config.token_dim)), dtype=np.float32)
    token_mask = np.zeros((int(config.max_paths), int(config.max_path_len)), dtype=bool)
    path_mask = np.zeros((int(config.max_paths),), dtype=bool)

    if squashed.size == 0:
        return {
            "path_tokens": bundle,
            "path_token_mask": token_mask,
            "path_mask": path_mask,
        }

    capacity = min(int(config.flat_capacity), int(squashed.size))
    flat = np.zeros((int(config.flat_capacity),), dtype=np.float32)
    flat[:capacity] = squashed[:capacity]
    bundle = flat.reshape(int(config.max_paths), int(config.max_path_len), int(config.token_dim))

    token_count = int(np.ceil(float(capacity) / max(int(config.token_dim), 1)))
    token_count = min(token_count, int(config.total_token_slots))
    for token_index in range(token_count):
        path_index = token_index // int(config.max_path_len)
        step_index = token_index % int(config.max_path_len)
        token_mask[path_index, step_index] = True
        path_mask[path_index] = True

    return {
        "path_tokens": bundle,
        "path_token_mask": token_mask,
        "path_mask": path_mask,
    }


def build_path_bundle_for_sample(
    *,
    sample_row: Mapping[str, object],
    flow_features: np.ndarray,
    config: PathBundleConfig,
    case_cache: dict[str, dict[str, object]] | None = None,
) -> dict[str, np.ndarray]:
    role_type = str(sample_row.get("role_type") or "").strip().lower()
    if role_type not in ("deposit", "withdrawal"):
        return build_flow_chunk_path_bundle(flow_features, config=config)

    if str(config.mode).strip().lower() != "upstream_real_bundle":
        return build_flow_chunk_path_bundle(flow_features, config=config)

    cache = case_cache if case_cache is not None else {}
    case_name = str(sample_row.get("case_name") or "").strip()
    # Seed groups are keyed by bare seed_deposit_hash / seed_withdrawal_hash;
    # prefer that over the composite sample_id.
    seed_hash = _normalize_text(sample_row.get("seed_hash") or sample_row.get("sample_id"))
    if not case_name or not seed_hash:
        return build_flow_chunk_path_bundle(flow_features, config=config)

    # Dispatch to upstream (deposit) or downstream (withdrawal) loader.
    if role_type == "deposit":
        case_inputs = _load_case_upstream_bundle_inputs(case_name, config=config, cache=cache)
    else:  # withdrawal
        case_inputs = _load_case_downstream_bundle_inputs(case_name, config=config, cache=cache)

    if not bool(case_inputs.get("available")):
        return build_flow_chunk_path_bundle(flow_features, config=config)

    seed_rows = case_inputs["seed_groups"].get(seed_hash)
    if seed_rows is None or seed_rows.empty:
        return build_flow_chunk_path_bundle(flow_features, config=config)

    seed_value = max(_safe_float(sample_row.get("seed_value"), default=0.0), 0.0)
    direction = "upstream" if role_type == "deposit" else "downstream"
    bundle = _build_real_upstream_bundle_from_seed_rows(
        seed_rows,
        seed_value=seed_value,
        config=config,
        direction=direction,
    )
    # If real-bundle construction produced an all-masked-out result (e.g. no hop=1 origin),
    # fall back to the flow chunk so transformer gets at least one valid token.
    if not bool(bundle["path_mask"].any()):
        return build_flow_chunk_path_bundle(flow_features, config=config)
    return bundle


def _build_real_upstream_bundle_for_sample_trampoline(
    seed_rows, seed_value, config
):  # pragma: no cover - helper kept for legacy imports
    return _build_real_upstream_bundle_from_seed_rows(
        seed_rows,
        seed_value=seed_value,
        config=config,
    )
