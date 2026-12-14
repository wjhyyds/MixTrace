from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
try:
    from catboost import CatBoostClassifier, Pool
except ImportError:  # pragma: no cover - optional dependency
    CatBoostClassifier = None
    Pool = None

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover - optional dependency
    LGBMClassifier = None

from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None


FIXED_DECISION_THRESHOLD = 0.5
FIXED_THRESHOLD_SOURCE = "fixed_0_5"
ADAPTIVE_THRESHOLD_SOURCES = {"auto", "validation", "train_oof"}
ALLOWED_THRESHOLD_SOURCES = ADAPTIVE_THRESHOLD_SOURCES | {FIXED_THRESHOLD_SOURCE}


def _build_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:  # pragma: no cover - older scikit-learn
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def _extract_tree_leaf_matrix(estimator, features: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "apply"):
        leaves = estimator.apply(features)
        leaves = np.asarray(leaves)
        if leaves.ndim == 3 and leaves.shape[-1] == 1:
            leaves = leaves[:, :, 0]
        if leaves.ndim == 1:
            leaves = leaves.reshape(-1, 1)
        if leaves.ndim == 2:
            return leaves.astype(np.int64, copy=False)

    if LGBMClassifier is not None and isinstance(estimator, LGBMClassifier):
        leaves = estimator.predict(features, pred_leaf=True)
        leaves = np.asarray(leaves)
        if leaves.ndim == 1:
            leaves = leaves.reshape(-1, 1)
        return leaves.astype(np.int64, copy=False)

    if CatBoostClassifier is not None and isinstance(estimator, CatBoostClassifier):
        if Pool is None:
            raise ValueError("CatBoost leaf extraction requires catboost.Pool")
        leaves = estimator.calc_leaf_indexes(Pool(features))
        leaves = np.asarray(leaves)
        if leaves.ndim == 1:
            leaves = leaves.reshape(-1, 1)
        return leaves.astype(np.int64, copy=False)

    raise ValueError(f"Leaf-index embeddings are not supported for {type(estimator).__name__}")


@dataclass
class TreeLeafEmbeddingPipeline:
    estimator: object
    embedding_dim: int = 16
    random_state: int = 42

    def __post_init__(self) -> None:
        self.encoder = None
        self.reducer = None

    def fit(self, features: np.ndarray) -> "TreeLeafEmbeddingPipeline":
        leaf_matrix = _extract_tree_leaf_matrix(self.estimator, features)
        self.encoder = _build_one_hot_encoder()
        encoded = self.encoder.fit_transform(leaf_matrix)
        n_components = min(
            int(self.embedding_dim),
            max(1, int(encoded.shape[1]) - 1),
            max(1, int(encoded.shape[0]) - 1),
        )
        if n_components >= 1 and int(encoded.shape[1]) > 1 and int(encoded.shape[0]) > 1:
            self.reducer = TruncatedSVD(n_components=n_components, random_state=self.random_state)
            self.reducer.fit(encoded)
        else:
            self.reducer = None
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        if self.encoder is None:
            raise ValueError("TreeLeafEmbeddingPipeline must be fit before transform")
        leaf_matrix = _extract_tree_leaf_matrix(self.estimator, features)
        encoded = self.encoder.transform(leaf_matrix)
        if self.reducer is None:
            return encoded.toarray().astype(float, copy=False)
        return self.reducer.transform(encoded).astype(float, copy=False)

    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        return self.fit(features).transform(features)


def build_tree_leaf_embedding_pipeline(
    *,
    estimator: object,
    embedding_dim: int = 16,
    random_state: int = 42,
) -> TreeLeafEmbeddingPipeline:
    return TreeLeafEmbeddingPipeline(
        estimator=estimator,
        embedding_dim=embedding_dim,
        random_state=random_state,
    )


@dataclass
class DepositSeedRiskModel:
    address_feature_columns: List[str]
    flow_feature_columns: List[str]
    embedding_dim: int = 16
    random_state: int = 42
    classifier_name: str = "logistic_regression"

    def __post_init__(self) -> None:
        self.classifier_name = str(self.classifier_name or "logistic_regression").strip().lower()
        self.address_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("scaler", StandardScaler()),
            ]
        )
        self.flow_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("scaler", StandardScaler()),
            ]
        )
        self.classifier = self._build_classifier()
        self.embedding_reducer = None
        self.embedding_backend = "pca"

    def _build_classifier(self):
        if self.classifier_name == "logistic_regression":
            return LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=self.random_state,
            )
        if self.classifier_name == "random_forest":
            return RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=self.random_state,
            )
        if self.classifier_name == "extra_trees":
            return ExtraTreesClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=self.random_state,
            )
        if self.classifier_name == "hist_gradient_boosting":
            return HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_depth=6,
                max_iter=300,
                min_samples_leaf=20,
                random_state=self.random_state,
            )
        if self.classifier_name == "xgboost":
            if XGBClassifier is None:
                raise ValueError("Unsupported classifier_name: xgboost (xgboost is not installed)")
            return XGBClassifier(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=self.random_state,
                n_jobs=1,
            )
        if self.classifier_name == "lightgbm":
            if LGBMClassifier is None:
                raise ValueError("Unsupported classifier_name: lightgbm (lightgbm is not installed)")
            return LGBMClassifier(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.9,
                colsample_bytree=0.9,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=1,
                verbosity=-1,
            )
        if self.classifier_name == "catboost":
            if CatBoostClassifier is None:
                raise ValueError("Unsupported classifier_name: catboost (catboost is not installed)")
            return CatBoostClassifier(
                iterations=400,
                learning_rate=0.05,
                depth=6,
                loss_function="Logloss",
                random_seed=self.random_state,
                verbose=False,
                allow_writing_files=False,
            )
        raise ValueError(f"Unsupported classifier_name: {self.classifier_name}")

    def _select_frame(self, modeling_df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
        selected = modeling_df.loc[:, list(columns)].copy()
        for column in selected.columns:
            selected[column] = pd.to_numeric(selected[column], errors="coerce")
        return selected.astype(float)

    def _transform_single_view(self, frame: pd.DataFrame, *, pipeline: Pipeline, fit: bool) -> np.ndarray:
        if frame.shape[1] == 0:
            return np.zeros((len(frame), 0), dtype=float)
        if fit:
            return pipeline.fit_transform(frame)
        return pipeline.transform(frame)

    def _transform_views(self, modeling_df: pd.DataFrame, *, fit: bool) -> np.ndarray:
        address_frame = self._select_frame(modeling_df, self.address_feature_columns)
        flow_frame = self._select_frame(modeling_df, self.flow_feature_columns)

        address_array = self._transform_single_view(address_frame, pipeline=self.address_pipeline, fit=fit)
        flow_array = self._transform_single_view(flow_frame, pipeline=self.flow_pipeline, fit=fit)

        return np.concatenate([address_array, flow_array], axis=1)

    def fit(self, modeling_df: pd.DataFrame) -> "DepositSeedRiskModel":
        fused = self._transform_views(modeling_df, fit=True)
        if fused.shape[1] == 0:
            raise ValueError("DepositSeedRiskModel requires at least one address or flow feature")
        labels = pd.to_numeric(modeling_df["label"], errors="coerce").fillna(0).astype(int).to_numpy()
        fit_kwargs = {}
        if self.classifier_name in {"hist_gradient_boosting", "xgboost", "lightgbm", "catboost"}:
                fit_kwargs["sample_weight"] = compute_sample_weight(class_weight="balanced", y=labels)
        self.classifier.fit(fused, labels, **fit_kwargs)

        tree_backends = {"random_forest", "extra_trees", "xgboost", "lightgbm", "catboost"}
        if self.classifier_name in tree_backends:
            try:
                tree_pipeline = build_tree_leaf_embedding_pipeline(
                    estimator=self.classifier,
                    embedding_dim=self.embedding_dim,
                    random_state=self.random_state,
                )
                tree_pipeline.fit(fused)
                self.embedding_reducer = tree_pipeline
                self.embedding_backend = "tree_leaf"
                return self
            except ValueError:
                self.embedding_reducer = None
                self.embedding_backend = "pca"

        n_samples, n_features = fused.shape
        n_components = min(int(self.embedding_dim), int(n_features), max(1, int(n_samples) - 1))
        if n_components >= 1 and n_features >= 1:
            self.embedding_reducer = PCA(n_components=n_components, random_state=self.random_state)
            self.embedding_reducer.fit(fused)
            self.embedding_backend = "pca"
        else:
            self.embedding_reducer = None
            self.embedding_backend = "raw"
        return self

    def predict_proba(self, modeling_df: pd.DataFrame) -> np.ndarray:
        fused = self._transform_views(modeling_df, fit=False)
        return self.classifier.predict_proba(fused)[:, 1]

    def transform_embedding(self, modeling_df: pd.DataFrame) -> np.ndarray:
        fused = self._transform_views(modeling_df, fit=False)
        if self.embedding_reducer is None:
            return fused
        return self.embedding_reducer.transform(fused)


def _safe_metric(metric_fn: Callable[..., float], y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    unique = np.unique(y_true)
    if len(unique) < 2:
        return None
    return float(metric_fn(y_true, y_score))


def _normalize_case_list(cases: Optional[Sequence[str]]) -> List[str]:
    if not cases:
        return []
    normalized: List[str] = []
    for case_name in cases:
        candidate = str(case_name).strip()
        if candidate and candidate not in normalized:
            normalized.append(candidate)
    return normalized


def _normalize_split_mode(value: Optional[str]) -> str:
    candidate = str(value or "").strip().lower()
    if not candidate:
        return "grouped_holdout"
    return candidate


def _validate_split_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> np.ndarray:
    ratios = np.asarray([train_ratio, val_ratio, test_ratio], dtype=float)
    if np.any(ratios < 0):
        raise ValueError("Split ratios must be non-negative")
    total = float(ratios.sum())
    if total <= 0:
        raise ValueError("At least one split ratio must be positive")
    return ratios / total


def _assign_items_by_ratio(
    items: Sequence[str],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    rng: np.random.Generator,
) -> Dict[str, str]:
    normalized = _validate_split_ratios(train_ratio, val_ratio, test_ratio)
    ordered_items = [str(item) for item in items if str(item)]
    if not ordered_items:
        return {}

    shuffled_items = list(rng.permutation(ordered_items))
    boundaries = np.cumsum(normalized)
    split_names = ["train", "val", "test"]
    mapping: Dict[str, str] = {}

    for index, item in enumerate(shuffled_items):
        position = float(index) / float(len(shuffled_items))
        split_name = "test"
        for boundary, candidate_name in zip(boundaries, split_names):
            if position < float(boundary):
                split_name = candidate_name
                break
        mapping[item] = split_name

    return mapping


def _assign_rows_by_group_mapping(
    split_df: pd.DataFrame,
    *,
    mask: pd.Series,
    group_series: pd.Series,
    group_to_split: Dict[str, str],
) -> None:
    mapped = group_series.astype(str).map(group_to_split)
    split_df.loc[mask, "split"] = mapped


def _resolve_laundering_address_series(modeling_df: pd.DataFrame) -> Optional[pd.Series]:
    addresses = (
        modeling_df.get("actor_address")
        if modeling_df.get("actor_address") is not None
        else modeling_df.get("deposit_address")
    )
    if addresses is None:
        addresses = modeling_df.get("withdrawal_address")
    if addresses is None:
        return None
    return addresses.astype(str).str.strip()


def _resolve_laundering_canonical_id_series(modeling_df: pd.DataFrame) -> pd.Series:
    canonical = pd.Series("", index=modeling_df.index, dtype="object")
    for column_name in ("seed_hash", "seed_deposit_hash", "seed_withdrawal_hash"):
        if column_name not in modeling_df.columns:
            continue
        values = modeling_df[column_name].where(~pd.isna(modeling_df[column_name]), "").astype(str).str.strip()
        mask = canonical.eq("") & values.ne("")
        canonical.loc[mask] = column_name + "::" + values.loc[mask]
    return canonical


def _resolve_laundering_group_series(modeling_df: pd.DataFrame) -> pd.Series:
    canonical = _resolve_laundering_canonical_id_series(modeling_df)
    addresses = _resolve_laundering_address_series(modeling_df)
    if addresses is None:
        fallback = pd.Series(modeling_df.index, index=modeling_df.index, dtype="object").astype(str)
    else:
        fallback = addresses.where(addresses != "", pd.Series(modeling_df.index, index=modeling_df.index, dtype="object").astype(str))
    return canonical.where(canonical != "", fallback.astype(str))


def _build_laundering_case_components(modeling_df: pd.DataFrame) -> List[List[str]]:
    labels = pd.to_numeric(modeling_df["label"], errors="coerce").fillna(0).astype(int)
    laundering_df = modeling_df.loc[labels == 1].copy()
    if laundering_df.empty:
        return []

    laundering_df["case_name"] = laundering_df["case_name"].astype(str).str.strip()
    laundering_df = laundering_df.loc[laundering_df["case_name"].ne("")].copy()
    if laundering_df.empty:
        return []

    canonical_ids = _resolve_laundering_canonical_id_series(modeling_df).loc[laundering_df.index].astype(str)
    laundering_df["_canonical_id"] = canonical_ids
    case_names = sorted(set(laundering_df["case_name"].tolist()))
    parent = {case_name: case_name for case_name in case_names}

    def _find(case_name: str) -> str:
        root = parent[case_name]
        while root != parent[root]:
            root = parent[root]
        while case_name != root:
            next_case = parent[case_name]
            parent[case_name] = root
            case_name = next_case
        return root

    def _union(left: str, right: str) -> None:
        left_root = _find(left)
        right_root = _find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            parent[right_root] = left_root
        else:
            parent[left_root] = right_root

    canonical_case_sets = (
        laundering_df.loc[laundering_df["_canonical_id"].ne("")]
        .groupby("_canonical_id", sort=False)["case_name"]
        .agg(lambda values: sorted(set(values)))
    )
    for linked_cases in canonical_case_sets.tolist():
        if len(linked_cases) <= 1:
            continue
        anchor = linked_cases[0]
        for case_name in linked_cases[1:]:
            _union(anchor, case_name)

    components: Dict[str, List[str]] = {}
    for case_name in case_names:
        components.setdefault(_find(case_name), []).append(case_name)
    return [sorted(case_group) for case_group in sorted(components.values(), key=lambda group: tuple(group))]


def _expand_case_assignments_by_component(
    *,
    case_components: Sequence[Sequence[str]],
    train_cases: Sequence[str],
    val_cases: Sequence[str],
    test_cases: Sequence[str],
) -> Dict[str, str]:
    case_to_component: Dict[str, str] = {}
    component_lookup: Dict[str, List[str]] = {}
    for component_cases in case_components:
        component_key = "||".join(sorted(str(case_name) for case_name in component_cases))
        component_lookup[component_key] = [str(case_name) for case_name in component_cases]
        for case_name in component_cases:
            case_to_component[str(case_name)] = component_key

    assignments: Dict[str, str] = {}
    for split_name, case_list in (
        ("train", train_cases),
        ("val", val_cases),
        ("test", test_cases),
    ):
        for case_name in case_list:
            component_key = case_to_component.get(str(case_name))
            if component_key is None:
                continue
            previous_split = assignments.get(component_key)
            if previous_split is not None and previous_split != split_name:
                linked_cases = component_lookup[component_key]
                raise ValueError(
                    "Canonical laundering tx groups cannot span multiple splits; "
                    f"cases {linked_cases} were assigned to both {previous_split} and {split_name}"
                )
            assignments[component_key] = split_name
    return assignments


def _compute_thresholded_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, Optional[float]]:
    y_pred = (y_score >= float(threshold)).astype(int)
    return {
        "auroc": _safe_metric(roc_auc_score, y_true, y_score),
        "average_precision": _safe_metric(average_precision_score, y_true, y_score),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "sample_count": int(len(y_true)),
        "positive_count": int(np.sum(y_true == 1)),
        "predicted_positive_count": int(np.sum(y_pred == 1)),
    }


def select_decision_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true_array = np.asarray(y_true, dtype=int)
    y_score_array = np.asarray(y_score, dtype=float)
    if len(y_true_array) == 0 or len(y_score_array) == 0:
        return FIXED_DECISION_THRESHOLD

    positive_scores = y_score_array[y_true_array == 1]
    negative_scores = y_score_array[y_true_array == 0]
    if len(positive_scores) > 0 and len(negative_scores) > 0:
        max_negative = float(np.max(negative_scores))
        min_positive = float(np.min(positive_scores))
        if max_negative < min_positive:
            return float((max_negative + min_positive) / 2.0)

    candidate_thresholds = np.unique(
        np.concatenate(
            [
                y_score_array,
                (np.sort(np.unique(y_score_array))[:-1] + np.sort(np.unique(y_score_array))[1:]) / 2.0
                if len(np.unique(y_score_array)) > 1
                else np.asarray([], dtype=float),
                np.asarray([0.0, FIXED_DECISION_THRESHOLD, 1.0], dtype=float),
            ]
        )
    )

    best_threshold = FIXED_DECISION_THRESHOLD
    best_f1 = float("-inf")
    best_candidates: List[float] = []

    for threshold in candidate_thresholds.tolist():
        y_pred = (y_score_array >= float(threshold)).astype(int)
        score = float(f1_score(y_true_array, y_pred, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_candidates = [float(threshold)]
            continue
        if np.isclose(score, best_f1):
            best_candidates.append(float(threshold))

    if best_candidates:
        best_threshold = float(np.median(np.asarray(best_candidates, dtype=float)))

    return float(best_threshold)


def assign_formal_case_splits(
    *,
    modeling_df: pd.DataFrame,
    train_cases: Optional[Sequence[str]] = None,
    val_cases: Optional[Sequence[str]] = None,
    test_cases: Optional[Sequence[str]] = None,
    benign_random_state: int = 42,
) -> pd.DataFrame:
    split_df = modeling_df.copy()

    normalized_train = _normalize_case_list(train_cases)
    normalized_val = _normalize_case_list(val_cases)
    normalized_test = _normalize_case_list(test_cases)

    assigned_cases = normalized_train + normalized_val + normalized_test
    if len(set(assigned_cases)) != len(assigned_cases):
        raise ValueError("train_cases, val_cases, and test_cases must be disjoint")

    laundering_mask = pd.to_numeric(split_df["label"], errors="coerce").fillna(0).astype(int) == 1
    laundering_cases = sorted(set(split_df.loc[laundering_mask, "case_name"].astype(str).tolist()))
    case_components = _build_laundering_case_components(split_df)
    component_assignments = _expand_case_assignments_by_component(
        case_components=case_components,
        train_cases=normalized_train,
        val_cases=normalized_val,
        test_cases=normalized_test,
    )
    case_to_component = {
        str(case_name): "||".join(sorted(str(component_case) for component_case in component_cases))
        for component_cases in case_components
        for case_name in component_cases
    }
    unknown_cases = sorted(set(assigned_cases) - set(laundering_cases))
    if unknown_cases:
        raise ValueError(f"Unknown laundering cases in formal split: {unknown_cases}")

    case_to_split: Dict[str, str] = {}
    for case_name in laundering_cases:
        component_key = case_to_component.get(str(case_name))
        assigned_split = component_assignments.get(component_key, "train")
        case_to_split[str(case_name)] = assigned_split

    split_df["split"] = pd.NA
    split_df.loc[laundering_mask, "split"] = (
        split_df.loc[laundering_mask, "case_name"].astype(str).map(case_to_split)
    )
    if split_df.loc[laundering_mask, "split"].isna().any():
        missing_cases = sorted(
            split_df.loc[laundering_mask & split_df["split"].isna(), "case_name"].astype(str).unique().tolist()
        )
        raise ValueError(f"Unable to assign laundering split for cases: {missing_cases}")

    benign_mask = ~laundering_mask
    benign_groups = split_df.loc[benign_mask, "eval_group"].astype(str).drop_duplicates().tolist()
    if benign_groups:
        rng = np.random.default_rng(benign_random_state)
        shuffled_groups = list(rng.permutation(benign_groups))
        active_splits = [
            split_name
            for split_name in ("train", "val", "test")
            if int(np.sum(split_df.loc[laundering_mask, "split"] == split_name)) > 0
        ]
        if not active_splits:
            active_splits = ["train"]

        laundering_counts = np.asarray(
            [int(np.sum(split_df.loc[laundering_mask, "split"] == split_name)) for split_name in active_splits],
            dtype=float,
        )
        if laundering_counts.sum() <= 0:
            laundering_counts = np.ones(len(active_splits), dtype=float)

        target = laundering_counts / laundering_counts.sum() * len(shuffled_groups)
        split_group_counts = np.floor(target).astype(int)
        split_group_counts = np.maximum(split_group_counts, 0)

        if len(shuffled_groups) >= len(active_splits):
            for index in range(len(active_splits)):
                if split_group_counts[index] == 0:
                    split_group_counts[index] = 1

        while split_group_counts.sum() > len(shuffled_groups):
            largest_idx = int(np.argmax(split_group_counts))
            if split_group_counts[largest_idx] == 0:
                break
            split_group_counts[largest_idx] -= 1

        remainder = int(len(shuffled_groups) - split_group_counts.sum())
        if remainder > 0:
            fractional = target - np.floor(target)
            order = np.argsort(-fractional)
            for index in order.tolist():
                if remainder <= 0:
                    break
                split_group_counts[int(index)] += 1
                remainder -= 1

        group_to_split: Dict[str, str] = {}
        cursor = 0
        for split_name, group_count in zip(active_splits, split_group_counts.tolist()):
            for benign_group in shuffled_groups[cursor : cursor + int(group_count)]:
                group_to_split[str(benign_group)] = split_name
            cursor += int(group_count)

        leftovers = shuffled_groups[cursor:]
        if leftovers:
            for offset, benign_group in enumerate(leftovers):
                split_name = active_splits[offset % len(active_splits)]
                group_to_split[str(benign_group)] = split_name

        split_df.loc[benign_mask, "split"] = (
            split_df.loc[benign_mask, "eval_group"].astype(str).map(group_to_split)
        )

    if split_df["split"].isna().any():
        raise ValueError("Unable to assign split labels to all modeling rows")

    return split_df


def assign_protocol_splits(
    *,
    modeling_df: pd.DataFrame,
    split_mode: str,
    train_cases: Optional[Sequence[str]] = None,
    val_cases: Optional[Sequence[str]] = None,
    test_cases: Optional[Sequence[str]] = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    resolved_mode = _normalize_split_mode(split_mode)
    if resolved_mode == "case_holdout":
        normalized_train = _normalize_case_list(train_cases)
        normalized_val = _normalize_case_list(val_cases)
        normalized_test = _normalize_case_list(test_cases)

        if not (normalized_train or normalized_val or normalized_test):
            case_components = _build_laundering_case_components(modeling_df)
            component_items = ["||".join(component_cases) for component_cases in case_components]
            rng = np.random.default_rng(random_state)
            component_to_split = _assign_items_by_ratio(
                component_items,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                rng=rng,
            )
            normalized_train = [
                str(case_name)
                for component_cases in case_components
                if component_to_split.get("||".join(component_cases)) == "train"
                for case_name in component_cases
            ]
            normalized_val = [
                str(case_name)
                for component_cases in case_components
                if component_to_split.get("||".join(component_cases)) == "val"
                for case_name in component_cases
            ]
            normalized_test = [
                str(case_name)
                for component_cases in case_components
                if component_to_split.get("||".join(component_cases)) == "test"
                for case_name in component_cases
            ]

        return assign_formal_case_splits(
            modeling_df=modeling_df,
            train_cases=normalized_train,
            val_cases=normalized_val,
            test_cases=normalized_test,
            benign_random_state=random_state,
        )

    if resolved_mode not in {"per_case_ratio", "global_random"}:
        raise ValueError("split_mode must be one of: case_holdout, per_case_ratio, global_random")

    split_df = modeling_df.copy()
    split_df["split"] = pd.NA
    labels = pd.to_numeric(split_df["label"], errors="coerce").fillna(0).astype(int)
    laundering_mask = labels == 1
    benign_mask = labels == 0
    rng = np.random.default_rng(random_state)

    laundering_group_series = _resolve_laundering_group_series(split_df)
    if resolved_mode == "per_case_ratio":
        for case_name, case_group in split_df.loc[laundering_mask].groupby("case_name", sort=True):
            case_indices = case_group.index
            case_groups = laundering_group_series.loc[case_indices].astype(str).drop_duplicates().tolist()
            group_to_split = _assign_items_by_ratio(
                case_groups,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                rng=rng,
            )
            case_mask = split_df.index.isin(case_indices)
            _assign_rows_by_group_mapping(
                split_df,
                mask=case_mask,
                group_series=laundering_group_series,
                group_to_split=group_to_split,
            )
    else:
        laundering_groups = laundering_group_series.loc[laundering_mask].astype(str).drop_duplicates().tolist()
        laundering_group_to_split = _assign_items_by_ratio(
            laundering_groups,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            rng=rng,
        )
        _assign_rows_by_group_mapping(
            split_df,
            mask=laundering_mask,
            group_series=laundering_group_series,
            group_to_split=laundering_group_to_split,
        )

    benign_groups = split_df.loc[benign_mask, "eval_group"].astype(str).drop_duplicates().tolist()
    benign_group_to_split = _assign_items_by_ratio(
        benign_groups,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        rng=rng,
    )
    _assign_rows_by_group_mapping(
        split_df,
        mask=benign_mask,
        group_series=split_df["eval_group"],
        group_to_split=benign_group_to_split,
    )

    if split_df["split"].isna().any():
        raise ValueError("Unable to assign split labels to all modeling rows")

    required_splits = {"train", "val", "test"}
    present_splits = set(split_df["split"].astype(str).tolist())
    if not required_splits.issubset(present_splits):
        raise ValueError("Protocol split assignment requires non-empty train, val, and test partitions")

    return split_df


def generate_grouped_oof_predictions(
    *,
    modeling_df: pd.DataFrame,
    address_feature_columns: List[str],
    flow_feature_columns: List[str],
    classifier_name: str = "logistic_regression",
    random_state: int = 42,
    embedding_dim: int = 16,
    n_splits: int = 5,
) -> pd.DataFrame:
    if "eval_group" not in modeling_df.columns:
        raise ValueError("Grouped OOF prediction requires an 'eval_group' column")

    indexed = modeling_df.reset_index(drop=True)
    groups = indexed["eval_group"].astype(str)
    unique_groups = int(groups.nunique())
    if unique_groups < 2:
        raise ValueError("Grouped OOF prediction requires at least two groups")

    split_count = min(int(n_splits), unique_groups)
    if split_count < 2:
        raise ValueError("Grouped OOF prediction requires at least two splits")

    for candidate_splits in range(split_count, 1, -1):
        splitter = GroupKFold(n_splits=candidate_splits)
        oof_scores = np.full(len(indexed), np.nan, dtype=float)
        valid_splitter = True

        for train_idx, val_idx in splitter.split(indexed, groups=groups):
            fold_train = indexed.iloc[train_idx].reset_index(drop=True)
            train_labels = pd.to_numeric(fold_train["label"], errors="coerce").fillna(0).astype(int)
            if train_labels.nunique() < 2:
                valid_splitter = False
                break

            fold_model = DepositSeedRiskModel(
                address_feature_columns=address_feature_columns,
                flow_feature_columns=flow_feature_columns,
                embedding_dim=embedding_dim,
                random_state=random_state,
                classifier_name=classifier_name,
            )
            fold_model.fit(fold_train)
            oof_scores[val_idx] = fold_model.predict_proba(indexed.iloc[val_idx].reset_index(drop=True))

        if valid_splitter and np.isfinite(oof_scores).all():
            predictions = indexed.copy()
            predictions["pred_proba"] = oof_scores
            predictions["pred_label"] = (oof_scores >= FIXED_DECISION_THRESHOLD).astype(int)
            return predictions

    raise ValueError("Unable to build grouped OOF predictions with valid class coverage in each training fold")


def train_with_protocol_split(
    *,
    modeling_df: pd.DataFrame,
    address_feature_columns: List[str],
    flow_feature_columns: List[str],
    classifier_name: str = "logistic_regression",
    split_mode: str,
    train_cases: Optional[Sequence[str]] = None,
    val_cases: Optional[Sequence[str]] = None,
    test_cases: Optional[Sequence[str]] = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
    embedding_dim: int = 16,
    threshold_source: str = FIXED_THRESHOLD_SOURCE,
    oof_splits: int = 5,
) -> Dict[str, object]:
    resolved_mode = _normalize_split_mode(split_mode)
    split_df = assign_protocol_splits(
        modeling_df=modeling_df,
        split_mode=resolved_mode,
        train_cases=train_cases,
        val_cases=val_cases,
        test_cases=test_cases,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
    )
    result = train_with_formal_split(
        modeling_df=split_df,
        address_feature_columns=address_feature_columns,
        flow_feature_columns=flow_feature_columns,
        classifier_name=classifier_name,
        random_state=random_state,
        embedding_dim=embedding_dim,
        threshold_source=threshold_source,
        oof_splits=oof_splits,
    )
    result["split_df"] = split_df
    result["split_mode"] = resolved_mode
    return result


def train_with_formal_split(
    *,
    modeling_df: pd.DataFrame,
    address_feature_columns: List[str],
    flow_feature_columns: List[str],
    classifier_name: str = "logistic_regression",
    random_state: int = 42,
    embedding_dim: int = 16,
    threshold_source: str = FIXED_THRESHOLD_SOURCE,
    oof_splits: int = 5,
) -> Dict[str, object]:
    if "split" not in modeling_df.columns:
        raise ValueError("Formal split training requires a 'split' column")

    split_df = modeling_df.copy()
    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Formal split training requires non-empty train, val, and test partitions")

    train_labels = pd.to_numeric(train_df["label"], errors="coerce").fillna(0).astype(int)
    if train_labels.nunique() < 2:
        raise ValueError("Training split must contain at least two classes")

    model = DepositSeedRiskModel(
        address_feature_columns=address_feature_columns,
        flow_feature_columns=flow_feature_columns,
        embedding_dim=embedding_dim,
        random_state=random_state,
        classifier_name=classifier_name,
    )
    model.fit(train_df)

    val_true = pd.to_numeric(val_df["label"], errors="coerce").fillna(0).astype(int).to_numpy()
    val_score = model.predict_proba(val_df)
    validation_predictions = val_df.copy()
    validation_predictions["pred_proba"] = val_score

    resolved_threshold_source = (
        str(threshold_source or FIXED_THRESHOLD_SOURCE).strip().lower() or FIXED_THRESHOLD_SOURCE
    )
    threshold_selection_predictions = validation_predictions.copy()
    if resolved_threshold_source not in ALLOWED_THRESHOLD_SOURCES:
        raise ValueError(
            "threshold_source must be one of: fixed_0_5, auto, validation, train_oof"
        )

    threshold = FIXED_DECISION_THRESHOLD if resolved_threshold_source == FIXED_THRESHOLD_SOURCE else None
    if threshold is None and resolved_threshold_source in {"auto", "train_oof"}:
        try:
            threshold_selection_predictions = generate_grouped_oof_predictions(
                modeling_df=train_df,
                address_feature_columns=address_feature_columns,
                flow_feature_columns=flow_feature_columns,
                classifier_name=classifier_name,
                random_state=random_state,
                embedding_dim=embedding_dim,
                n_splits=oof_splits,
            )
            selection_true = pd.to_numeric(
                threshold_selection_predictions["label"], errors="coerce"
            ).fillna(0).astype(int).to_numpy()
            selection_score = pd.to_numeric(
                threshold_selection_predictions["pred_proba"], errors="coerce"
            ).fillna(0.0).astype(float).to_numpy()
            threshold = select_decision_threshold(selection_true, selection_score)
            resolved_threshold_source = "train_oof"
        except ValueError:
            if resolved_threshold_source == "train_oof":
                raise
            resolved_threshold_source = "validation"

    if threshold is None:
        threshold_selection_predictions = validation_predictions.copy()
        selection_true = val_true
        selection_score = val_score
        threshold = select_decision_threshold(selection_true, selection_score)
        resolved_threshold_source = "validation"

    val_metrics = _compute_thresholded_metrics(val_true, val_score, threshold)
    val_metrics["threshold_source"] = resolved_threshold_source

    test_true = pd.to_numeric(test_df["label"], errors="coerce").fillna(0).astype(int).to_numpy()
    test_score = model.predict_proba(test_df)
    test_metrics = _compute_thresholded_metrics(test_true, test_score, threshold)
    test_metrics["threshold_source"] = resolved_threshold_source

    validation_predictions["pred_label"] = (val_score >= threshold).astype(int)

    test_predictions = test_df.copy()
    test_predictions["pred_proba"] = test_score
    test_predictions["pred_label"] = (test_score >= threshold).astype(int)

    return {
        "model": model,
        "threshold": float(threshold),
        "threshold_source": resolved_threshold_source,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "validation_predictions": validation_predictions,
        "test_predictions": test_predictions,
        "threshold_selection_predictions": threshold_selection_predictions,
    }


def evaluate_grouped_holdout(
    *,
    modeling_df: pd.DataFrame,
    address_feature_columns: List[str],
    flow_feature_columns: List[str],
    classifier_name: str = "logistic_regression",
    test_size: float = 0.25,
    random_state: int = 42,
) -> Dict[str, object]:
    groups = modeling_df["eval_group"].astype(str)
    splitter = GroupShuffleSplit(n_splits=20, test_size=test_size, random_state=random_state)

    train_idx = None
    test_idx = None
    for candidate_train_idx, candidate_test_idx in splitter.split(modeling_df, groups=groups):
        train_labels = pd.to_numeric(modeling_df.iloc[candidate_train_idx]["label"], errors="coerce").fillna(0).astype(int)
        if train_labels.nunique() >= 2:
            train_idx = candidate_train_idx
            test_idx = candidate_test_idx
            break

    if train_idx is None or test_idx is None:
        raise ValueError("Unable to find a grouped holdout split with at least two classes in training data")

    train_df = modeling_df.iloc[train_idx].reset_index(drop=True)
    test_df = modeling_df.iloc[test_idx].reset_index(drop=True)

    model = DepositSeedRiskModel(
        address_feature_columns=address_feature_columns,
        flow_feature_columns=flow_feature_columns,
        random_state=random_state,
        classifier_name=classifier_name,
    )
    model.fit(train_df)

    y_true = pd.to_numeric(test_df["label"], errors="coerce").fillna(0).astype(int).to_numpy()
    y_score = model.predict_proba(test_df)
    metrics = _compute_thresholded_metrics(y_true, y_score, threshold=FIXED_DECISION_THRESHOLD)
    metrics["holdout_size"] = int(len(test_df))

    predictions = test_df.copy()
    predictions["pred_proba"] = y_score
    predictions["pred_label"] = (y_score >= FIXED_DECISION_THRESHOLD).astype(int)

    return {
        "metrics": metrics,
        "holdout_predictions": predictions,
        "holdout_groups": sorted(set(groups.iloc[test_idx].tolist())),
        "model": model,
    }
