"""Small, fast tree primitives used by the NumPy fallback estimators.

The trees are histogram based (pre-binned features), which keeps training
practical on a phone without scikit-learn.  They implement:
* CART classification trees with a variance/Gini-equivalent split criterion,
* second-order (XGBoost-style) regression trees for logistic boosting.

scikit-learn / XGBoost / LightGBM are used automatically when installed; these
implementations are the dependency-free fallback and remain fully functional.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TreeArrays:
    feature: np.ndarray  # int16, -1 for a leaf
    bin_threshold: np.ndarray  # int16, left child is bin <= threshold
    left: np.ndarray  # int32
    right: np.ndarray  # int32
    value: np.ndarray  # float64 leaf value
    n_samples: np.ndarray  # int32
    gains: np.ndarray  # float64 per node (0 for leaves)


class _TreeBuilder:
    def __init__(self, n_bins: int):
        self.n_bins = n_bins
        self.feature: list[int] = []
        self.threshold: list[int] = []
        self.left: list[int] = []
        self.right: list[int] = []
        self.value: list[float] = []
        self.n_samples: list[int] = []
        self.gains: list[float] = []

    def add_node(self, value: float, n_samples: int, gain: float = 0.0) -> int:
        node_id = len(self.feature)
        self.feature.append(-1)
        self.threshold.append(-1)
        self.left.append(-1)
        self.right.append(-1)
        self.value.append(float(value))
        self.n_samples.append(int(n_samples))
        self.gains.append(float(gain))
        return node_id

    def set_split(
        self, node_id: int, feature: int, threshold: int, left: int, right: int, gain: float
    ) -> None:
        self.feature[node_id] = int(feature)
        self.threshold[node_id] = int(threshold)
        self.left[node_id] = int(left)
        self.right[node_id] = int(right)
        self.gains[node_id] = float(gain)

    def finish(self) -> TreeArrays:
        return TreeArrays(
            feature=np.asarray(self.feature, dtype=np.int16),
            bin_threshold=np.asarray(self.threshold, dtype=np.int16),
            left=np.asarray(self.left, dtype=np.int32),
            right=np.asarray(self.right, dtype=np.int32),
            value=np.asarray(self.value, dtype=np.float64),
            n_samples=np.asarray(self.n_samples, dtype=np.int32),
            gains=np.asarray(self.gains, dtype=np.float64),
        )


def build_classification_tree(
    binned: np.ndarray,
    y: np.ndarray,
    rows: np.ndarray,
    features: np.ndarray,
    *,
    n_bins: int,
    max_depth: int,
    min_samples_leaf: int,
    prior: float,
    prior_strength: float = 10.0,
    sample_weight: np.ndarray | None = None,
) -> TreeArrays:
    builder = _TreeBuilder(n_bins)
    n_features = binned.shape[1]
    y_values = np.asarray(y, dtype=np.float64)
    weights = (
        np.ones_like(y_values)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )

    def leaf_value(indices: np.ndarray) -> float:
        if indices.size == 0:
            return prior
        w = weights[indices]
        positives = float(np.dot(y_values[indices], w))
        total = float(np.sum(w))
        return (positives + prior * prior_strength) / max(total + prior_strength, 1e-9)

    def grow(indices: np.ndarray, depth: int) -> int:
        node_id = builder.add_node(leaf_value(indices), indices.size)
        if indices.size < 2 * min_samples_leaf or depth >= max_depth:
            return node_id
        target = y_values[indices]
        node_weight = weights[indices]
        total_positive = float(np.dot(target, node_weight))
        total_weight = float(np.sum(node_weight))
        if total_positive <= 0.0 or total_positive >= total_weight:
            return node_id

        parent_score = total_positive**2 / max(total_weight, 1e-9)
        best_score = parent_score
        best_gain = 0.0
        best: tuple[int, int, np.ndarray, np.ndarray] | None = None
        for feature in features:
            feature = int(feature)
            if feature < 0 or feature >= n_features:
                continue
            bins = binned[indices, feature]
            positive = np.bincount(bins, weights=target * node_weight, minlength=n_bins)
            counts = np.bincount(bins, weights=node_weight, minlength=n_bins)
            left_positive = np.cumsum(positive)[:-1]
            left_count = np.cumsum(counts)[:-1]
            right_positive = total_positive - left_positive
            right_count = total_weight - left_count
            valid = (left_count >= min_samples_leaf) & (right_count >= min_samples_leaf)
            if not np.any(valid):
                continue
            score = np.zeros_like(left_count, dtype=np.float64)
            score[valid] = (
                left_positive[valid] ** 2 / np.maximum(left_count[valid], 1e-9)
                + right_positive[valid] ** 2 / np.maximum(right_count[valid], 1e-9)
            )
            position = int(np.argmax(score))
            if valid[position] and score[position] > best_score + 1e-12:
                threshold = position
                mask = bins <= threshold
                left_rows = indices[mask]
                right_rows = indices[~mask]
                if left_rows.size >= min_samples_leaf and right_rows.size >= min_samples_leaf:
                    best_score = float(score[position])
                    best_gain = best_score - parent_score
                    best = (feature, threshold, left_rows, right_rows)

        if best is None or best_gain <= 1e-12:
            return node_id
        feature, threshold, left_rows, right_rows = best
        left_id = grow(left_rows, depth + 1)
        right_id = grow(right_rows, depth + 1)
        builder.set_split(node_id, feature, threshold, left_id, right_id, best_gain)
        return node_id

    grow(np.asarray(rows, dtype=np.int64), 0)
    return builder.finish()


def build_regression_tree(
    binned: np.ndarray,
    gradients: np.ndarray,
    hessians: np.ndarray,
    rows: np.ndarray,
    features: np.ndarray,
    *,
    n_bins: int,
    max_depth: int,
    min_samples_leaf: int,
    min_child_weight: float,
    l2: float,
    learning_rate: float,
) -> TreeArrays:
    builder = _TreeBuilder(n_bins)
    n_features = binned.shape[1]
    grad = np.asarray(gradients, dtype=np.float64)
    hess = np.asarray(hessians, dtype=np.float64)

    def grow(indices: np.ndarray, depth: int) -> int:
        grad_sum = float(np.sum(grad[indices]))
        hess_sum = float(np.sum(hess[indices]))
        leaf = -grad_sum / max(hess_sum + l2, 1e-9) * learning_rate
        leaf = float(np.clip(leaf, -4.0, 4.0))
        node_id = builder.add_node(leaf, indices.size)
        if (
            indices.size < 2 * min_samples_leaf
            or depth >= max_depth
            or hess_sum < 2.0 * min_child_weight
        ):
            return node_id

        best_gain = 0.0
        best: tuple[int, int, np.ndarray, np.ndarray] | None = None
        parent_score = grad_sum**2 / max(hess_sum + l2, 1e-9)
        for feature in features:
            feature = int(feature)
            if feature < 0 or feature >= n_features:
                continue
            bins = binned[indices, feature]
            g_hist = np.bincount(bins, weights=grad[indices], minlength=n_bins)
            h_hist = np.bincount(bins, weights=hess[indices], minlength=n_bins)
            left_g = np.cumsum(g_hist)[:-1]
            left_h = np.cumsum(h_hist)[:-1]
            right_g = grad_sum - left_g
            right_h = hess_sum - left_h
            valid = (left_h >= min_child_weight) & (right_h >= min_child_weight)
            if not np.any(valid):
                continue
            score = np.zeros_like(left_g)
            score[valid] = (
                left_g[valid] ** 2 / (left_h[valid] + l2)
                + right_g[valid] ** 2 / (right_h[valid] + l2)
            )
            position = int(np.argmax(score))
            gain = float(score[position] - parent_score)
            if valid[position] and gain > best_gain + 1e-12:
                threshold = position
                mask = bins <= threshold
                left_rows = indices[mask]
                right_rows = indices[~mask]
                if left_rows.size >= min_samples_leaf and right_rows.size >= min_samples_leaf:
                    best_gain = gain
                    best = (feature, threshold, left_rows, right_rows)

        if best is None or best_gain <= 1e-12:
            return node_id
        feature, threshold, left_rows, right_rows = best
        left_id = grow(left_rows, depth + 1)
        right_id = grow(right_rows, depth + 1)
        builder.set_split(node_id, feature, threshold, left_id, right_id, best_gain)
        return node_id

    grow(np.asarray(rows, dtype=np.int64), 0)
    return builder.finish()


def predict_tree(tree: TreeArrays, binned: np.ndarray) -> np.ndarray:
    """Predict for every row of a binned matrix."""
    n_rows = binned.shape[0]
    if n_rows == 0:
        return np.zeros(0, dtype=np.float64)
    node = np.zeros(n_rows, dtype=np.int32)
    row_index = np.arange(n_rows)
    max_iterations = int(np.max(tree.feature)) + 2 if tree.feature.size else 1
    for _ in range(max(1, max_iterations) + 8):
        feature = tree.feature[node]
        active = feature >= 0
        if not np.any(active):
            break
        safe_feature = np.where(active, feature, 0).astype(np.intp)
        values = binned[row_index, safe_feature]
        go_left = values <= tree.bin_threshold[node]
        next_node = np.where(go_left, tree.left[node], tree.right[node])
        node = np.where(active, next_node, node).astype(np.int32)
    return tree.value[node]


@dataclass
class TreeModel:
    trees: list[TreeArrays]
    binner: object
    init_score: float = 0.0
    learning_rate: float = 1.0
    kind: str = "regression"  # classification | regression
    feature_importance: np.ndarray | None = None

    def predict_binned(self, binned: np.ndarray) -> np.ndarray:
        if not self.trees:
            return np.full(binned.shape[0], 0.5 if self.kind == "classification" else 0.0)
        if self.kind == "classification":
            total = np.zeros(binned.shape[0], dtype=np.float64)
            for tree in self.trees:
                total += predict_tree(tree, binned)
            return total / len(self.trees)
        total = np.full(binned.shape[0], self.init_score, dtype=np.float64)
        for tree in self.trees:
            total += predict_tree(tree, binned)
        return total
