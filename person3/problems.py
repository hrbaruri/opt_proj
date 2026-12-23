"""Shared problem generator for Topic 2: quadratic minimization over the unit simplex.

Problem:
    min_{x in Delta_d}  f(x) = 0.5 * <A x, x> - <b, x>
where A is symmetric positive semidefinite and Delta_d = {x >= 0 : sum(x) = 1}.

To avoid slow/inaccurate reference solvers, each instance constructs an exact
KKT-optimal ground truth (x_star, f_star) with controllable dimension d,
support sparsity s = |supp(x_star)|, and spectral condition number kappa.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SimplexQuadratic:
    A: np.ndarray          # (d, d) symmetric PSD
    b: np.ndarray          # (d,)
    x_star: np.ndarray     # (d,) exact minimizer in Delta_d
    f_star: float          # exact optimal value f(x_star)
    L2: float              # lambda_max(A), Euclidean smoothness constant
    mu2: float             # lambda_min(A)
    A_inf: float           # max_{i,j} |A_{ij}|
    L_inf: float           # max_j ||A_{:,j}||_inf (also = A_inf)
    d: int
    sparsity: int
    kappa: float
    seed: int

    def value(self, x: np.ndarray) -> float:
        Ax = self.A @ x
        return float(0.5 * np.dot(Ax, x) - np.dot(self.b, x))

    def grad(self, x: np.ndarray) -> np.ndarray:
        return self.A @ x - self.b

    def gap(self, x: np.ndarray) -> float:
        return max(0.0, self.value(x) - self.f_star)


def generate_simplex_quadratic(
    d: int = 500,
    sparsity: int = 10,
    kappa: float = 100.0,
    rank: int | None = None,
    margin: float = 0.25,
    seed: int = 42,
) -> SimplexQuadratic:
    """Generate a symmetric PSD quadratic on Delta_d with exact known minimizer.

    KKT conditions on the unit simplex Delta_d:
        g_star = A x_star - b = c * 1 + nu,
        with nu_i = 0 for i in supp(x_star), and nu_i >= 0 for i not in supp(x_star).
    Choosing c = 0 and nu_i > 0 off support guarantees x_star is a global minimizer.
    """
    rng = np.random.default_rng(seed)
    s = min(max(1, sparsity), d)

    # Construct symmetric PSD matrix A with controlled spectrum in [1/kappa, 1]
    if rank is None or rank >= d:
        # Random orthogonal basis via QR or fast Gram-like structured spectrum
        # For large d, a random orthogonal matrix via QR is O(d^3); use fast
        # Householder / DCT-like or low-rank + diagonal when d > 1200.
        if d <= 1000:
            G = rng.standard_normal((d, d))
            Q, _ = np.linalg.qr(G)
            eigs = np.geomspace(1.0 / kappa, 1.0, d)
            A = (Q * eigs) @ Q.T
            A = 0.5 * (A + A.T)
            L2 = float(eigs[-1])
            mu2 = float(eigs[0])
        else:
            # Fast O(d^2 r) construction with exact top/bottom eigenvalues
            r = min(d, 200)
            U = rng.standard_normal((d, r))
            U, _ = np.linalg.qr(U, mode="reduced")
            eigs = np.geomspace(1.0 / kappa, 1.0 - 1.0 / kappa, r)
            A = (U * eigs) @ U.T
            A[np.diag_indices(d)] += 1.0 / kappa
            A = 0.5 * (A + A.T)
            L2 = 1.0
            mu2 = 1.0 / kappa
    else:
        r = min(rank, d)
        U = rng.standard_normal((d, r))
        U, _ = np.linalg.qr(U, mode="reduced")
        eigs = np.geomspace(1.0 / kappa, 1.0, r)
        A = (U * eigs) @ U.T
        A = 0.5 * (A + A.T)
        L2 = 1.0
        mu2 = 0.0

    # Construct ground-truth x_star in Delta_d with exact support size s
    support = rng.choice(d, size=s, replace=False)
    weights = rng.exponential(scale=1.0, size=s)
    weights /= weights.sum()
    x_star = np.zeros(d)
    x_star[support] = weights

    # Construct nu >= 0 vanishing on support so KKT holds with multiplier c = 0
    nu = np.zeros(d)
    off = np.ones(d, dtype=bool)
    off[support] = False
    if np.any(off):
        nu[off] = rng.uniform(margin * 0.2, margin, size=int(np.sum(off)))

    b = A @ x_star - nu
    f_star = float(0.5 * np.dot(A @ x_star, x_star) - np.dot(b, x_star))
    A_inf = float(np.max(np.abs(A)))

    return SimplexQuadratic(
        A=A,
        b=b,
        x_star=x_star,
        f_star=f_star,
        L2=L2,
        mu2=mu2,
        A_inf=A_inf,
        L_inf=A_inf,
        d=d,
        sparsity=s,
        kappa=kappa,
        seed=seed,
    )
