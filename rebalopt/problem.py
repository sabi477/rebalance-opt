"""Problem definition for transaction-cost-aware portfolio rebalancing.

Convex model (P1):
    min_w   (gamma/2) w' S w - mu' w + sum_i c_i |w_i - w0_i|
    s.t.    1' w = 1,  lo <= w <= hi

Mixed-integer model (P2) adds, with trade t = w - w0 = b - s:
    at most K assets traded, a fixed cost f per traded asset,
    and a minimum trade size l for every asset that is traded.
"""
from dataclasses import dataclass, field, replace
import numpy as np


@dataclass
class RebalanceProblem:
    mu: np.ndarray            # expected returns (n,)
    Sigma: np.ndarray         # covariance (n,n), PSD
    w0: np.ndarray            # current (drifted) weights (n,)
    gamma: float = 5.0        # risk aversion
    c: np.ndarray = None      # proportional cost per unit traded (n,) or scalar
    lo: np.ndarray = None     # lower bounds (default 0: long-only)
    hi: np.ndarray = None     # upper bounds (default 1)
    K: int = None             # max number of traded assets (P2)
    fixed: float = 0.0        # fixed cost per traded asset (P2)
    lmin: float = 0.0         # minimum trade size if traded (P2)
    budget: float = 1.0       # 1'w = budget (1 for the full problem; <1 for reduced subproblems)
    Dfac: np.ndarray = None   # optional diagonal d with Sigma - diag(d) PSD (e.g. idiosyncratic
                              # variances of a factor model); used by the perspective formulation

    def __post_init__(self):
        n = len(self.mu)
        self.mu = np.asarray(self.mu, float)
        self.Sigma = np.asarray(self.Sigma, float)
        self.w0 = np.asarray(self.w0, float)
        self.c = np.full(n, 0.0 if self.c is None else self.c) if np.isscalar(self.c) or self.c is None else np.asarray(self.c, float)
        self.lo = np.zeros(n) if self.lo is None else np.broadcast_to(np.asarray(self.lo, float), (n,)).copy()
        self.hi = np.ones(n) if self.hi is None else np.broadcast_to(np.asarray(self.hi, float), (n,)).copy()

    @property
    def n(self):
        return len(self.mu)

    def copy(self, **kw):
        return replace(self, **kw)

    # ---------- objective pieces ----------
    def smooth(self, w):
        return 0.5 * self.gamma * w @ self.Sigma @ w - self.mu @ w

    def grad(self, w):
        return self.gamma * (self.Sigma @ w) - self.mu

    def tcost(self, w):
        return float(self.c @ np.abs(w - self.w0))

    def objective(self, w, tol=1e-7):
        """Full objective incl. fixed costs of trades larger than tol."""
        ntr = int(np.sum(np.abs(w - self.w0) > tol))
        return self.smooth(w) + self.tcost(w) + self.fixed * ntr

    # ---------- feasibility ----------
    def violation(self, w, tol=1e-6, mixed=False):
        v = max(abs(w.sum() - self.budget), np.max(self.lo - w, initial=0), np.max(w - self.hi, initial=0))
        if mixed:
            t = np.abs(w - self.w0)
            traded = t > tol
            if self.K is not None and traded.sum() > self.K:
                v = max(v, float(traded.sum() - self.K))
            if self.lmin > 0 and traded.any():
                v = max(v, float(np.max(self.lmin - t[traded], initial=0)))
        return float(v)
