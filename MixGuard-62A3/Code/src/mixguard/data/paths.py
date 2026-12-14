from __future__ import annotations

from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[3]
PRIMARY_ROOT = ROOT.parent.parent if ROOT.parent.name == ".worktrees" else ROOT
DEFAULT_SCRATCH_PROJECT_ROOT = Path("/scratch/bx82/qfu/mixer-laundering-data-collection")

DEFAULT_COMPARABLE_UPSTREAM_DIRNAME = "comparable_upstream_2026-04-20"
LEGACY_COMPARABLE_UPSTREAM_DIRNAME = "comparable_upstream_2026-04-14"
OLDER_COMPARABLE_UPSTREAM_DIRNAME = "comparable_upstream_2026-04-06"
DEFAULT_COMPARABLE_DOWNSTREAM_DIRNAME = "comparable_downstream_2026-04-07"
DEFAULT_BENIGN_FULL_RUN_DIRNAME = "benign_full_run_2026-03-31"


def resolve_repo_path(*relative_parts: str) -> Path:
    worktree_candidate = ROOT.joinpath(*relative_parts)
    if worktree_candidate.exists():
        return worktree_candidate
    return PRIMARY_ROOT.joinpath(*relative_parts)


def resolve_existing_path(*candidate_roots: Path, relative_parts: tuple[str, ...]) -> Path:
    for root in candidate_roots:
        candidate = root.joinpath(*relative_parts)
        if candidate.exists():
            return candidate
    return candidate_roots[0].joinpath(*relative_parts)


def resolve_summary_dir(summary_dir_candidates: Iterable[str]) -> Path:
    candidates = list(summary_dir_candidates)
    if not candidates:
        raise ValueError("At least one summary directory candidate is required.")
    for dirname in candidates:
        candidate = resolve_repo_path("cases", "_summary", dirname)
        if candidate.exists():
            return candidate
    return resolve_repo_path("cases", "_summary", candidates[0])


def default_upstream_summary_dir() -> Path:
    return resolve_summary_dir(
        [
            DEFAULT_COMPARABLE_UPSTREAM_DIRNAME,
            LEGACY_COMPARABLE_UPSTREAM_DIRNAME,
            OLDER_COMPARABLE_UPSTREAM_DIRNAME,
        ]
    )


def default_downstream_summary_dir() -> Path:
    return resolve_repo_path("cases", "_summary", DEFAULT_COMPARABLE_DOWNSTREAM_DIRNAME)


def default_upstream_summary_file(filename: str) -> Path:
    return default_upstream_summary_dir() / filename


def default_downstream_summary_file(filename: str) -> Path:
    return default_downstream_summary_dir() / filename


def default_benign_full_run_file(*relative_parts: str) -> Path:
    return resolve_existing_path(
        DEFAULT_SCRATCH_PROJECT_ROOT,
        ROOT,
        PRIMARY_ROOT,
        relative_parts=("cases", "_summary", DEFAULT_BENIGN_FULL_RUN_DIRNAME, *relative_parts),
    )
