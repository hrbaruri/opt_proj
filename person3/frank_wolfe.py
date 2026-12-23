"""Person 3 core solver: Frank-Wolfe (Conditional Gradient) on the unit simplex.

Implements:
  - standard step size gamma_k = 2 / (k + 2)
  - exact line search for quadratics (Seminar 4, Section 2.1)
  - both standard full-Ax cost (d column reads / iter) and incremental-Ax
    tracking for quadratics (1 column read / iter after initial Ax_0).
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from problems import SimplexQuadratic


@dataclass
class RunHistory:
    method: str
    iters: np.ndarray
    col_reads: np.ndarray
    times: np.ndarray
    gaps: np.ndarray
    fw_gaps: np.ndarray | None = None
    nnz: np.ndarray | None = None
    x_final: np.ndarray | None = None


def frank_wolfe_simplex(
    prob: SimplexQuadratic,
    max_col_reads: int,
    step_rule: str = "exact",
    incremental_ax: bool = False,
    log_every: int = 1,
    x0: np.ndarray | None = None,
    label: str | None = None,
) -> RunHistory:
    """Run Frank-Wolfe on min_{x in Delta_d} 0.5 <Ax, x> - <b, x>.

    Args:
        prob: SimplexQuadratic instance.
        max_col_reads: budget in number of column reads of A.
        step_rule: 'exact' (Seminar 4 line search) or 'oblivious' (2 / (k + 2)).
        incremental_ax: if True, maintain Ax_{k+1} = (1-g)Ax_k + g A_{:,j}
            using 1 column read per iteration (quadratic-specific shortcut).
            If False, recompute A @ x_k each step (d column reads / iteration,
            matching the standard general-purpose oracle model).
        log_every: record metrics every `log_every` iterations.
    """
    A, b, d = prob.A, prob.b, prob.d
    if x0 is None:
        x = np.full(d, 1.0 / d)
    else:
        x = x0.copy()

    t0 = time.perf_counter()
    Ax = A @ x
    col_reads = d

    iters_l, cols_l, times_l, gaps_l, fwg_l, nnz_l = [], [], [], [], [], []

    def record(k: int, g_val: float, fw_gap_val: float) -> None:
        iters_l.append(k)
        cols_l.append(col_reads)
        times_l.append(time.perf_counter() - t0)
        gaps_l.append(max(0.0, g_val - prob.f_star))
        fwg_l.append(max(0.0, fw_gap_val))
        nnz_l.append(int(np.sum(x > 1e-12)))

    k = 0
    while True:
        grad = Ax - b
        # Simplex LMO: s_k = e_j where j = argmin_i grad_i
        j = int(np.argmin(grad))
        fw_gap = float(np.dot(grad, x) - grad[j])
        f_val = float(0.5 * np.dot(Ax, x) - np.dot(b, x))

        if k % log_every == 0:
            record(k, f_val, fw_gap)

        step_cost = 1 if incremental_ax else d
        if col_reads + step_cost > max_col_reads or fw_gap <= 1e-13:
            if len(iters_l) == 0 or iters_l[-1] != k:
                record(k, f_val, fw_gap)
            break

        if step_rule == "oblivious":
            gamma = 2.0 / (k + 2.0)
            if incremental_ax:
                Aj = A[:, j]
                col_reads += 1
        elif step_rule == "exact":
            # Seminar 4 §2.1: d_k = e_j - x, A d_k = A_{:,j} - Ax
            Aj = A[:, j]
            if incremental_ax:
                col_reads += 1
            Ad = Aj - Ax
            denom = float(Ad[j] - np.dot(x, Ad))
            if denom > 1e-16:
                gamma = min(1.0, max(0.0, fw_gap / denom))
            else:
                gamma = 1.0 if fw_gap > 0 else 0.0
        else:
            raise ValueError(f"Unknown step_rule: {step_rule}")

        x *= (1.0 - gamma)
        x[j] += gamma

        if incremental_ax:
            Ax = (1.0 - gamma) * Ax + gamma * Aj
        else:
            Ax = A @ x
            col_reads += d

        k += 1

    name = label or f"FW ({step_rule}{', incr' if incremental_ax else ''})"
    return RunHistory(
        method=name,
        iters=np.array(iters_l),
        col_reads=np.array(cols_l),
        times=np.array(times_l),
        gaps=np.array(gaps_l),
        fw_gaps=np.array(fwg_l),
        nnz=np.array(nnz_l),
        x_final=x,
    )
