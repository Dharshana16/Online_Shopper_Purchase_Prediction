import numpy as np
from algorithms.decision_tree import DecisionTreeManual

class RandomForestManual:
    def __init__(self, n_trees=5, max_depth=3, sample_size=0.8):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.trees = []

    def fit(self, X, y):
        n_samples = X.shape[0]
        for _ in range(self.n_trees):
            # Bootstrap sampling
            idxs = np.random.choice(n_samples, int(n_samples * self.sample_size), replace=True)
            tree = DecisionTreeManual(max_depth=self.max_depth)
            tree.fit(X[idxs], y[idxs])
            self.trees.append(tree)

    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        return np.sign(np.mean(tree_preds, axis=0))
