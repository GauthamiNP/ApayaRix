"""Every detector has fit(X, y) and score(X). A higher score means more suspicious.

The anomaly detectors use y only to keep known fraud out of their picture of "normal".
They never learn what fraud looks like. The two supervised models at the end do, and are
here for comparison.

PyTorch is imported only inside the neural models. On a Mac, PyTorch and scikit-learn
each bring their own OpenMP library, and using both in one program can crash it.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


class AnomalyDetector:
    """Shared scaling and sampling around a scikit-learn model."""

    max_rows = None  # some methods get very slow on large data, so they learn from a sample

    def __init__(self, seed=42):
        self.seed = seed

    def fit(self, X, y):
        normal = np.asarray(X, dtype=float)[np.asarray(y) == 0]
        if self.max_rows and len(normal) > self.max_rows:
            rng = np.random.default_rng(self.seed)
            normal = normal[rng.choice(len(normal), self.max_rows, replace=False)]
        self.scaler = StandardScaler().fit(normal)
        self._fit(self.scaler.transform(normal))
        return self

    def score(self, X):
        return self._score(self.scaler.transform(np.asarray(X, dtype=float)))

    def _fit(self, Z):
        self.model = self._build().fit(Z)

    def _score(self, Z):
        return -self.model.score_samples(Z)


class IsolationForestDetector(AnomalyDetector):
    """Unusual points are easy to separate with a few random cuts."""

    def _build(self):
        return IsolationForest(n_estimators=300, random_state=self.seed, n_jobs=-1)


class LocalOutlierFactorDetector(AnomalyDetector):
    """Unusual points sit in much emptier space than their neighbours do."""

    max_rows = 30_000

    def _build(self):
        return LocalOutlierFactor(n_neighbors=50, novelty=True, n_jobs=-1)


class OneClassSVMDetector(AnomalyDetector):
    """Draws a boundary around normal data (from the article)."""

    max_rows = 10_000

    def _build(self):
        return OneClassSVM(kernel="rbf", nu=0.01, gamma="scale")


class KMeansDetector(AnomalyDetector):
    """Scores the distance to the nearest cluster centre.

    The article reads the two cluster numbers as fraud and normal, but those numbers
    are arbitrary. Distance gives a real suspicion score.
    """

    def _build(self):
        return KMeans(n_clusters=8, n_init=5, random_state=self.seed)

    def _score(self, Z):
        return self.model.transform(Z).min(axis=1)


def _batches(n, size, generator):
    import torch

    return torch.randperm(n, generator=generator).split(size)


class AutoencoderDetector(AnomalyDetector):
    """Learns to compress and rebuild normal transactions. Fraud is rebuilt badly."""

    epochs = 15

    def _fit(self, Z):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        g = torch.Generator().manual_seed(self.seed)
        d = Z.shape[1]
        self.model = nn.Sequential(
            nn.Linear(d, 24), nn.Tanh(), nn.Linear(24, 12), nn.Tanh(),
            nn.Linear(12, 24), nn.Tanh(), nn.Linear(24, d),
        )
        data = torch.tensor(Z, dtype=torch.float32)
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        for _ in range(self.epochs):
            for idx in _batches(len(data), 256, g):
                opt.zero_grad()
                nn.functional.mse_loss(self.model(data[idx]), data[idx]).backward()
                opt.step()
        self.model.eval()

    def _score(self, Z):
        import torch

        z = torch.tensor(Z, dtype=torch.float32)
        with torch.no_grad():
            return ((self.model(z) - z) ** 2).mean(dim=1).numpy()


class LogisticBaseline:
    """The simplest sensible model that learns from fraud labels."""

    def __init__(self, seed=42):
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.scaler = StandardScaler().fit(X)
        self.model = LogisticRegression(max_iter=1000, random_state=self.seed)
        self.model.fit(self.scaler.transform(X), np.asarray(y))
        return self

    def score(self, X):
        return self.model.decision_function(self.scaler.transform(np.asarray(X, dtype=float)))


class SupervisedNet:
    """The article's neural network, which also learns from fraud labels."""

    epochs = 10

    def __init__(self, seed=42):
        self.seed = seed

    def fit(self, X, y):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        g = torch.Generator().manual_seed(self.seed)
        self.scaler = StandardScaler().fit(np.asarray(X, dtype=float))
        x = torch.tensor(self.scaler.transform(np.asarray(X, dtype=float)), dtype=torch.float32)
        t = torch.tensor(np.asarray(y), dtype=torch.float32)
        self.model = nn.Sequential(
            nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1),
        )
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        loss = nn.BCEWithLogitsLoss()
        for _ in range(self.epochs):
            for idx in _batches(len(x), 256, g):
                opt.zero_grad()
                loss(self.model(x[idx]).squeeze(1), t[idx]).backward()
                opt.step()
        self.model.eval()
        return self

    def score(self, X):
        import torch

        x = torch.tensor(self.scaler.transform(np.asarray(X, dtype=float)), dtype=torch.float32)
        with torch.no_grad():
            return self.model(x).squeeze(1).numpy()


ANOMALY_DETECTORS = {
    "Isolation Forest": IsolationForestDetector,
    "Local Outlier Factor": LocalOutlierFactorDetector,
    "Autoencoder": AutoencoderDetector,
    "One-Class SVM": OneClassSVMDetector,
    "K-Means distance": KMeansDetector,
}
SUPERVISED = {
    "Logistic regression (uses labels)": LogisticBaseline,
    "Neural network (uses labels)": SupervisedNet,
}
