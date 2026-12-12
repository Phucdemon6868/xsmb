"""Convex combination fitted on validation log loss. Weights may be exactly zero."""
import numpy as np
from scipy.optimize import minimize
from models import clip


def fit_weights(P, y, va):
    names = list(P)
    M = np.stack([clip(P[k][va]).ravel() for k in names], 1)
    t = y[va].ravel().astype(float)

    def f(w):
        p = M @ w
        return -(t * np.log(p) + (1 - t) * np.log(1 - p)).mean(), -(M.T @ ((t - p) / (p * (1 - p)))) / len(t)

    w0 = np.ones(len(names)) / len(names)
    r = minimize(f, w0, jac=True, bounds=[(0, 1)] * len(names), method="SLSQP",
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
                 options={"ftol": 1e-12, "maxiter": 500})
    w = np.where(r.x < 1e-3, 0, r.x); w /= w.sum()
    return {k: float(v) for k, v in zip(names, w)}, sum(v * P[k] for k, v in zip(names, w))
