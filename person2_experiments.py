"""End-to-end comparison for Person 2: full, single-column, and minibatch entropy MD.

The synthetic quadratic has a known simplex minimizer x_star:
    A = Q diag(lam) Q.T (SPD), b = A @ x_star.
Thus f(x)-f(x_star) = 0.5 (x-x_star).T A (x-x_star).

Column-read accounting: full gradient = d column reads/update; single = 1;
minibatch = m. Entropic mirror-map work and categorical-sampling overhead are
not column reads; they are included in wall-clock timing.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from person2_algorithms import entropic_mirror_step

OUT = Path(__file__).resolve().parent
DIMENSIONS = (50, 100, 200)
BATCH_SIZE = 8
BUDGETS = (1_000, 2_000, 5_000, 10_000)
ETA_GRID = (0.08, 0.12, 0.16, 0.20)
TEST_SEEDS = (31, 32, 33)
TUNING_SEEDS = (901,)
METHODS = ("full", "single", "batch8")


def _mirror_step_unchecked(x: np.ndarray, grad: np.ndarray, eta: float) -> np.ndarray:
    """Same stable exponentiated update; inputs are validated once per run."""
    log_weights = np.log(x) - eta * grad
    log_weights -= np.max(log_weights)
    weights = np.exp(log_weights)
    return weights / weights.sum()


def make_quadratic(d: int, support_size: int, seed: int, condition: float = 20.0):
    """Create an SPD quadratic with a known minimizer of exact support size."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d, d))
    Q, _ = np.linalg.qr(G)
    eigenvalues = np.geomspace(1.0, condition, d)
    A = (Q * eigenvalues) @ Q.T
    A = 0.5 * (A + A.T)

    x_star = np.zeros(d, dtype=np.float64)
    support = rng.choice(d, size=support_size, replace=False)
    x_star[support] = rng.dirichlet(np.full(support_size, 2.0))
    b = A @ x_star
    return A, b, x_star


def objective_gap(A: np.ndarray, x: np.ndarray, x_star: np.ndarray) -> float:
    # Exact gap for b=A x_star and symmetric A; avoids subtractive cancellation.
    delta = x - x_star
    return float(0.5 * delta @ A @ delta)


def method_cost(method: str, d: int) -> int:
    if method == "full":
        return d
    if method == "single":
        return 1
    if method == "batch8":
        return BATCH_SIZE
    raise ValueError(method)


def run_track(
    A: np.ndarray,
    b: np.ndarray,
    x_star: np.ndarray,
    method: str,
    eta: float,
    sample_seed: int,
    budgets: tuple[int, ...] = BUDGETS,
):
    """Run one method, snapshotting its averaged iterate at exact read budgets."""
    d = A.shape[0]
    reads_per_step = method_cost(method, d)
    max_budget = max(budgets)
    if any(b % reads_per_step for b in budgets):
        raise ValueError(f"Budgets must be divisible by {reads_per_step} for {method}")
    n_steps = max_budget // reads_per_step
    x = np.full(d, 1.0 / d)
    average = np.zeros(d)
    rng = np.random.default_rng(sample_seed)
    snapshots: dict[int, np.ndarray] = {}

    for k in range(1, n_steps + 1):
        if method == "full":
            grad = A @ x - b
        elif method == "single":
            idx = int(rng.choice(d, p=x))
            grad = A[:, idx] - b
        else:
            idx = rng.choice(d, size=BATCH_SIZE, replace=True, p=x)
            grad = A[:, idx].mean(axis=1) - b

        x = _mirror_step_unchecked(x, grad, eta)
        average += (x - average) / k  # average x_1,...,x_k, matching supplied code
        reads = k * reads_per_step
        if reads in budgets:
            snapshots[reads] = average.copy()

    gaps = {str(budget): objective_gap(A, snapshots[budget], x_star) for budget in budgets}
    return gaps


def run_timed(
    A: np.ndarray,
    b: np.ndarray,
    method: str,
    eta: float,
    sample_seed: int,
    read_budget: int = 10_000,
) -> float:
    """Return algorithm-loop wall time; excludes setup and objective evaluation."""
    d = A.shape[0]
    reads_per_step = method_cost(method, d)
    if read_budget % reads_per_step:
        raise ValueError("read_budget must be divisible by per-step cost")
    n_steps = read_budget // reads_per_step
    x = np.full(d, 1.0 / d)
    rng = np.random.default_rng(sample_seed)
    start = time.perf_counter()
    for _ in range(n_steps):
        if method == "full":
            grad = A @ x - b
        elif method == "single":
            idx = int(rng.choice(d, p=x))
            grad = A[:, idx] - b
        else:
            idx = rng.choice(d, size=BATCH_SIZE, replace=True, p=x)
            grad = A[:, idx].mean(axis=1) - b
        x = _mirror_step_unchecked(x, grad, eta)
    return time.perf_counter() - start


def tune_eta(d: int, s: int, pilot_seed: int) -> dict[str, float]:
    """Select each method's eta on separate pilot instances, at max read budget."""
    candidate_gaps = {method: {eta: [] for eta in ETA_GRID} for method in METHODS}
    for j, tune_seed in enumerate(TUNING_SEEDS):
        A, b, xs = make_quadratic(d, s, pilot_seed + tune_seed)
        for method in METHODS:
            for eta in ETA_GRID:
                gaps = run_track(
                    A, b, xs, method, eta,
                    sample_seed=70_000 + tune_seed * 10 + j,
                    budgets=(max(BUDGETS),),
                )
                candidate_gaps[method][eta].append(gaps[str(max(BUDGETS))])
    selected = {}
    for method in METHODS:
        selected[method] = float(min(
            ETA_GRID,
            key=lambda eta: statistics.median(candidate_gaps[method][eta]),
        ))
    return selected


def main():
    # Keep timing and numerical results more reproducible across BLAS setups.
    try:
        from threadpoolctl import threadpool_limits
        thread_limit_context = threadpool_limits(limits=1)
    except Exception:
        from contextlib import nullcontext
        thread_limit_context = nullcontext()

    settings = []
    summary_rows = []
    all_curve_rows = []
    tuning_table = []

    with thread_limit_context:
        for d in DIMENSIONS:
            for s in (max(5, d // 10), d):
                setting_seed = 12_000 + 19 * d + s
                etas = tune_eta(d, s, setting_seed)
                tuning_table.append({"d": d, "support": s, **etas})

                seed_gaps = {method: {budget: [] for budget in BUDGETS} for method in METHODS}
                for rep, test_seed in enumerate(TEST_SEEDS):
                    A, b, xs = make_quadratic(d, s, 50_000 + 101 * d + 17 * s + test_seed)
                    for mi, method in enumerate(METHODS):
                        gaps = run_track(
                            A, b, xs, method, etas[method],
                            sample_seed=60_000 + 31 * test_seed + 7 * mi,
                        )
                        for budget in BUDGETS:
                            seed_gaps[method][budget].append(gaps[str(budget)])

                curves = {}
                for method in METHODS:
                    curves[method] = {}
                    for budget in BUDGETS:
                        vals = seed_gaps[method][budget]
                        med = float(np.median(vals))
                        q25, q75 = np.quantile(vals, [0.25, 0.75])
                        curves[method][str(budget)] = {
                            "median": med,
                            "q25": float(q25),
                            "q75": float(q75),
                            "runs": [float(v) for v in vals],
                        }
                        all_curve_rows.append({
                            "d": d, "support": s, "method": method,
                            "column_reads": budget, "median_gap": med,
                            "q25_gap": float(q25), "q75_gap": float(q75),
                        })

                    final_gap = curves[method][str(max(BUDGETS))]["median"]
                    summary_rows.append({
                        "d": d,
                        "support": s,
                        "support_fraction": s / d,
                        "method": method,
                        "eta": etas[method],
                        "final_median_gap": final_gap,
                    })

                settings.append({
                    "dimension": d,
                    "support_size": s,
                    "support_fraction": s / d,
                    "etas": etas,
                    "curves": curves,
                })
                print(f"finished d={d}, support={s}, etas={etas}", flush=True)

        # Hardware-dependent wall-clock measurement on a sparse d=200 case.
        d, s = 200, 20
        eta_row = next(row for row in tuning_table if row["d"] == d and row["support"] == s)
        A, b, _ = make_quadratic(d, s, 123_456)
        timings = {}
        for mi, method in enumerate(METHODS):
            reps = [run_timed(A, b, method, eta_row[method], 88_000 + mi * 100 + r) for r in range(5)]
            timings[method] = {
                "median_seconds": float(np.median(reps)),
                "runs_seconds": [float(x) for x in reps],
                "column_reads": max(BUDGETS),
            }

    result = {
        "experiment": "synthetic SPD quadratic with exact simplex minimizer",
        "generator": "A=Q diag(geomspace(1,20,d)) Q^T; x_star has exact support s; b=A x_star",
        "condition_number": 20.0,
        "dimensions": list(DIMENSIONS),
        "support_rule": "s=max(5,d//10) (10% sparse) or s=d (dense)",
        "methods": {
            "full": "exact A @ x - b; d column reads per update",
            "single": "one column A[:,I]-b, I~Categorical(x); 1 column read per update",
            "batch8": "mean of 8 iid sampled column gradients with replacement; 8 column reads per update",
        },
        "budgets": list(BUDGETS),
        "batch_size": BATCH_SIZE,
        "eta_grid": list(ETA_GRID),
        "tuning_seeds": list(TUNING_SEEDS),
        "test_seeds": list(TEST_SEEDS),
        "averaging": "arithmetic average of x_1,...,x_N, consistent with person2_algorithms.py",
        "gap": "0.5*(x-x_star)^T A (x-x_star), exact for b=A x_star",
        "column_read_model": "counts matrix columns used by the gradient oracle; excludes O(d) mirror-map and categorical-sampling work",
        "wall_clock_note": "median of 5 runs, 10,000 column reads, one BLAS thread; includes algorithm update/sampling loop, excludes problem generation and gap evaluation; hardware/software dependent",
        "wall_clock_d200_s20": timings,
        "settings": settings,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
    }

    (OUT / "person2_experiment_results.json").write_text(json.dumps(result, indent=2))
    with (OUT / "person2_experiment_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader(); writer.writerows(summary_rows)
    with (OUT / "person2_experiment_curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_curve_rows[0]))
        writer.writeheader(); writer.writerows(all_curve_rows)
    with (OUT / "person2_tuned_stepsizes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tuning_table[0]))
        writer.writeheader(); writer.writerows(tuning_table)

    # Main performance plot: median over five independent test instances.
    representative = next(x for x in settings if x["dimension"] == 100 and x["support_size"] == 10)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for method, label in (("full", "Full gradient"), ("single", "One sampled column"), ("batch8", "Minibatch (m=8)")):
        y = [representative["curves"][method][str(b)]["median"] for b in BUDGETS]
        ax.plot(BUDGETS, y, marker="o", linewidth=2, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Cumulative column reads")
    ax.set_ylabel("Objective gap of averaged iterate")
    ax.set_title("Entropic mirror descent: d=100, support=10 (median of 3 runs)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "person2_gap_vs_column_reads.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Final-budget relative gap: randomized/full; separate curves for sparse and dense.
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for support_type, support_fn, marker in (
        ("10% support", lambda d: max(5, d // 10), "o"),
        ("Dense support", lambda d: d, "s"),
    ):
        for method, label, linestyle in (
            ("single", f"{support_type}: one column / full", "-"),
            ("batch8", f"{support_type}: batch 8 / full", "--"),
        ):
            ratios = []
            for d in DIMENSIONS:
                s = support_fn(d)
                setting = next(x for x in settings if x["dimension"] == d and x["support_size"] == s)
                random_gap = setting["curves"][method][str(max(BUDGETS))]["median"]
                full_gap = setting["curves"]["full"][str(max(BUDGETS))]["median"]
                ratios.append(random_gap / full_gap)
            ax.plot(DIMENSIONS, ratios, marker=marker, linestyle=linestyle, linewidth=2, label=label)
    ax.axhline(1.0, linewidth=1, linestyle=":")
    ax.set_yscale("log")
    ax.set_xlabel("Dimension d")
    ax.set_ylabel("Final median gap / full-gradient gap")
    ax.set_title("Relative objective gap after 10,000 column reads")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "person2_gap_ratio_dimension_sparsity.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Plot wall-clock times for the same column-read budget.
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    labels = ["Full", "One column", "Batch 8"]
    vals = [timings[m]["median_seconds"] for m in METHODS]
    ax.bar(labels, vals)
    ax.set_ylabel("Median wall-clock seconds (log scale)")
    ax.set_yscale("log")
    ax.set_title("Wall-clock for 10,000 column reads (d=200, support=20)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "person2_wallclock.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    print("\nFINAL MEDIAN GAPS AT 10,000 COLUMN READS")
    for row in summary_rows:
        if row["method"] == "full":
            d, s = row["d"], row["support"]
            entries = [r for r in summary_rows if r["d"] == d and r["support"] == s]
            msg = ", ".join(f"{r['method']}={r['final_median_gap']:.3e}" for r in entries)
            print(f"d={d:3d}, s={s:3d}: {msg}")
    print("\nWALL-CLOCK (same 10,000 reads, d=200, s=20)")
    for method in METHODS:
        print(f"{method}: {timings[method]['median_seconds']:.6f} s")
    print("\nWrote results JSON, CSV tables, and three plots to", OUT)


if __name__ == "__main__":
    main()
