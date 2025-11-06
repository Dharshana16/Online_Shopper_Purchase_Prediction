# algorithms/decision_tree_manual.py
import numpy as np
from collections import Counter

class DecisionTreeManual:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):
        data = np.concatenate((X, y.reshape(-1, 1)), axis=1)
        self.tree = self._build_tree(data, depth=0)

    def predict(self, X):
        return np.array([self._predict_one(sample, self.tree) for sample in X])

    # ---------------- Internal Helpers ---------------- #

    def _gini(self, y):
        classes = np.unique(y)
        impurity = 1.0
        for c in classes:
            p = np.sum(y == c) / len(y)
            impurity -= p ** 2
        return impurity

    def _best_split(self, data):
        X, y = data[:, :-1], data[:, -1]
        n_samples, n_features = X.shape
        best_gini, best_col, best_thresh = 1.0, None, None

        for col in range(n_features):
            thresholds = np.unique(X[:, col])
            for thresh in thresholds:
                left = y[X[:, col] <= thresh]
                right = y[X[:, col] > thresh]
                if len(left) == 0 or len(right) == 0:
                    continue
                gini = (len(left) / len(y)) * self._gini(left) + (len(right) / len(y)) * self._gini(right)
                if gini < best_gini:
                    best_gini, best_col, best_thresh = gini, col, thresh

        return best_col, best_thresh

    def _build_tree(self, data, depth):
        X, y = data[:, :-1], data[:, -1]
        num_samples, num_features = X.shape
        num_labels = len(np.unique(y))

        # stopping criteria
        if (depth >= self.max_depth or num_labels == 1 or num_samples < self.min_samples_split):
            most_common = Counter(y).most_common(1)[0][0]
            return most_common

        best_col, best_thresh = self._best_split(data)
        if best_col is None:
            return Counter(y).most_common(1)[0][0]

        left_idx = X[:, best_col] <= best_thresh
        right_idx = X[:, best_col] > best_thresh

        left_subtree = self._build_tree(data[left_idx], depth + 1)
        right_subtree = self._build_tree(data[right_idx], depth + 1)

        return (best_col, best_thresh, left_subtree, right_subtree)

    def _predict_one(self, sample, tree):
        # Leaf node
        if not isinstance(tree, tuple):
            return tree
        feature_idx, threshold, left_subtree, right_subtree = tree
        if sample[feature_idx] <= threshold:
            return self._predict_one(sample, left_subtree)
        else:
            return self._predict_one(sample, right_subtree)
