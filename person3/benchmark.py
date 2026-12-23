#!/usr/bin/env python3
"""Standalone unified benchmark for Topic 2 (Person 3).

Compares Projected Nesterov, full Entropic MD, Randomized MD (m=1, m=8),
standard Frank-Wolfe (2/(k+2) and exact line search), and 1-column incremental
Frank-Wolfe under both column-read budgets and NumPy wall-clock time.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent


def make_problem(d: int, s: int, kappa: float = 20.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d, d))
    Q, _ = np.linalg.qr(G)
    eigs = np.geomspace(1.0, kappa, d)
    A = (Q * eigs) @ Q.T
    A = 0.5 * (A + A.T)

    supp = rng.choice(d, size=min(s, d), replace=False)
    w = rng.exponential(1.0, size=len(supp))
    w /= w.sum()
    x_star = np.zeros(d)
    x_star[supp] = w

    b = A @ x_star
    f_star = float(0.5 * np.dot(A @ x_star, x_star) - np.dot(b, x_star))
    return {"A": A, "b": b, "x_star": x_star, "f_star": f_star, "L2": float(kappa), "d": d, "s": s}


def f_gap(p: dict, x: np.ndarray) -> float:
    Ax = p["A"] @ x
    return max(1e-16, float(0.5 * np.dot(Ax, x) - np.dot(p["b"], x) - p["f_star"]))


def project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def run_proj_nesterov(p: dict, budget_reads: int):
    A, b, d, L = p["A"], p["b"], p["d"], p["L2"]
    x = np.full(d, 1.0 / d)
    y = x.copy()
    t_nes = 1.0
    t0 = time.perf_counter()
    reads, gaps, times = [0], [f_gap(p, x)], [0.0]
    col_reads = 0
    while col_reads + d <= budget_reads:
        grad = A @ y - b
        col_reads += d
        x_next = project_simplex(y - grad / L)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_nes * t_nes))
        y = x_next + ((t_nes - 1.0) / t_next) * (x_next - x)
        t_nes = t_next
        x = x_next
        elapsed = time.perf_counter() - t0
        td = time.perf_counter()
        g = f_gap(p, x)
        t0 += time.perf_counter() - td
        reads.append(col_reads)
        gaps.append(g)
        times.append(elapsed)
    return np.array(reads), np.array(gaps), np.array(times)


def run_entropic_md(p: dict, budget_reads: int, batch_size: int | None = None, eta: float = 0.12, seed: int = 0):
    A, b, d = p["A"], p["b"], p["d"]
    rng = np.random.default_rng(seed + 1000)
    x = np.full(d, 1.0 / d)
    avg = np.zeros(d)
    step_cost = d if batch_size is None else batch_size
    n_steps = budget_reads // step_cost
    log_step = max(1, n_steps // 60)

    t0 = time.perf_counter()
    reads, gaps, times = [0], [f_gap(p, x)], [0.0]
    for k in range(1, n_steps + 1):
        if batch_size is None:
            grad = A @ x - b
        elif batch_size == 1:
            j = int(rng.choice(d, p=x))
            grad = A[:, j] - b
        else:
            idx = rng.choice(d, size=batch_size, replace=True, p=x)
            grad = A[:, idx].mean(axis=1) - b

        log_w = np.log(np.maximum(x, 1e-300)) - eta * grad
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        x = w / w.sum()
        avg += (x - avg) / k

        if k % log_step == 0 or k == n_steps:
            elapsed = time.perf_counter() - t0
            td = time.perf_counter()
            g = f_gap(p, avg)
            t0 += time.perf_counter() - td
            reads.append(k * step_cost)
            gaps.append(g)
            times.append(elapsed)
    return np.array(reads), np.array(gaps), np.array(times)


def run_frank_wolfe(p: dict, budget_reads: int, step_rule: str = "exact", incremental_ax: bool = False):
    A, b, d = p["A"], p["b"], p["d"]
    x = np.full(d, 1.0 / d)
    t0 = time.perf_counter()
    Ax = A @ x
    col_reads = d
    step_cost = 1 if incremental_ax else d
    n_max = max(1, (budget_reads - d) // step_cost)
    log_step = max(1, n_max // 60)

    reads, gaps, times = [col_reads], [f_gap(p, x)], [time.perf_counter() - t0]
    for k in range(n_max):
        grad = Ax - b
        j = int(np.argmin(grad))
        if step_rule == "oblivious":
            gamma = 2.0 / (k + 2.0)
            Aj = A[:, j] if incremental_ax else None
        else:
            Aj = A[:, j]
            fw_gap = float(np.dot(grad, x) - grad[j])
            Ad = Aj - Ax
            denom = float(Ad[j] - np.dot(x, Ad))
            gamma = min(1.0, max(0.0, fw_gap / denom)) if denom > 1e-16 else 0.0

        x *= (1.0 - gamma)
        x[j] += gamma
        if incremental_ax:
            Ax = (1.0 - gamma) * Ax + gamma * Aj
            col_reads += 1
        else:
            Ax = A @ x
            col_reads += d

        if (k + 1) % log_step == 0 or k + 1 == n_max:
            elapsed = time.perf_counter() - t0
            td = time.perf_counter()
            g = f_gap(p, x)
            t0 += time.perf_counter() - td
            reads.append(col_reads)
            gaps.append(g)
            times.append(elapsed)
    return np.array(reads), np.array(gaps), np.array(times)


def eval_at_grid(reads: np.ndarray, gaps: np.ndarray, grid: np.ndarray) -> np.ndarray:
    out = []
    for target in grid:
        idx = np.searchsorted(reads, target, side="right") - 1
        idx = max(0, min(len(gaps) - 1, idx))
        out.append(gaps[idx])
    return np.array(out)


def main():
    settings = [
        ("d=100, sparse (s=10)", 100, 10, 20.0, 10000),
        ("d=200, sparse (s=20)", 200, 20, 20.0, 10000),
        ("d=500, sparse (s=25)", 500, 25, 20.0, 15000),
        ("d=200, dense (s=200)", 200, 200, 20.0, 10000),
    ]
    methods = [
        "Proj-Nesterov (full Ax)",
        "Entropic MD (full Ax)",
        "Rand-MD (m=1 col)",
        "Rand-MD (m=8 cols)",
        "FW 2/(k+2) (full Ax)",
        "FW exact-LS (full Ax)",
        "FW exact-LS (1-col incr)",
    ]
    summary = {}
    for title, d, s, kappa, budget in settings:
        early_budget = min(budget, 10 * d)
        med_early = {m: [] for m in methods}
        med_final = {m: [] for m in methods}
        med_times = {m: [] for m in methods}
        for seed in (11, 22, 33):
            p = make_problem(d=d, s=s, kappa=kappa, seed=seed)
            res = {
                "Proj-Nesterov (full Ax)": run_proj_nesterov(p, budget),
                "Entropic MD (full Ax)": run_entropic_md(p, budget, batch_size=None, eta=0.12, seed=seed),
                "Rand-MD (m=1 col)": run_entropic_md(p, budget, batch_size=1, eta=0.12, seed=seed),
                "Rand-MD (m=8 cols)": run_entropic_md(p, budget, batch_size=8, eta=0.12, seed=seed),
                "FW 2/(k+2) (full Ax)": run_frank_wolfe(p, budget, step_rule="oblivious", incremental_ax=False),
                "FW exact-LS (full Ax)": run_frank_wolfe(p, budget, step_rule="exact", incremental_ax=False),
                "FW exact-LS (1-col incr)": run_frank_wolfe(p, budget, step_rule="exact", incremental_ax=True),
            }
            for m in methods:
                r, g, t = res[m]
                med_early[m].append(float(eval_at_grid(r, g, np.array([early_budget]))[0]))
                med_final[m].append(float(g[-1]))
                med_times[m].append(float(t[-1]))
        summary[title] = {
            m: {
                "early_gap_10passes": float(np.median(med_early[m])),
                "final_gap": float(np.median(med_final[m])),
                "wall_time_ms": round(float(np.median(med_times[m])) * 1000.0, 2),
            }
            for m in methods
        }
    (OUT / "final_summary.json").write_text(json.dumps({"settings": summary}, indent=2), encoding="utf-8")
    print("Saved benchmark summary to", OUT / "final_summary.json")


if __name__ == "__main__":
    main()
