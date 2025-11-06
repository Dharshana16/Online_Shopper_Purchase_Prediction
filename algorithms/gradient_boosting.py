import numpy as np
from algorithms.decision_tree import DecisionTreeManual

class GradientBoostingManual:
    def __init__(self, n_estimators=10, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.models = []
        self.initial_pred = None

    def fit(self, X, y):
        # For classification, convert labels to 0/1 or -1/1
        y = np.array(y)
        if len(np.unique(y)) == 2:
            classes = np.unique(y)
            y = np.where(y == classes[0], 0, 1)
        self.classes_ = classes

        # Initial prediction = mean of target
        self.initial_pred = np.full(y.shape, np.mean(y))

        pred = self.initial_pred.copy()
        for i in range(self.n_estimators):
            # Compute residual (negative gradient)
            residual = y - pred

            # Fit weak learner (decision tree)
            tree = DecisionTreeManual(max_depth=self.max_depth)
            tree.fit(X, residual)
            update = tree.predict(X)

            # Update prediction
            pred += self.learning_rate * update
            self.models.append(tree)

    def predict(self, X):
        # Start from initial prediction
        pred = np.full((X.shape[0],), np.mean(self.initial_pred))
        for tree in self.models:
            pred += self.learning_rate * tree.predict(X)

        # Threshold for classification
        return np.where(pred >= 0.5, self.classes_[1], self.classes_[0])
