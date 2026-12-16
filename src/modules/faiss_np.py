import numpy as np


def normalize_L2(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    np.divide(x, n, out=x)


class IndexFlatIP:
    def __init__(self, d):
        self.d = d
        self._x = np.zeros((0, d), dtype="float32")

    @property
    def ntotal(self):
        return len(self._x)

    def add(self, x):
        self._x = np.vstack([self._x, np.asarray(x, dtype="float32")])

    def search(self, q, k):
        q = np.asarray(q, dtype="float32")
        scores = q @ self._x.T
        k = min(k, scores.shape[1])
        idx = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, idx, axis=1), idx