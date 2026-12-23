"""Reproduce the Person 2 oracle checks and write JSON + variance plot."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from person2_algorithms import exact_gradient, sampled_column_gradient, minibatch_column_gradient, entropic_mirror_step

OUT = Path(__file__).resolve().parent


def make_instance(d: int = 50, seed: int = 777, cond: float = 20.0):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d, d))
    Q, _ = np.linalg.qr(G)
    eigenvalues = np.geomspace(1.0, cond, d)
    A = (Q * eigenvalues) @ Q.T
    A = 0.5 * (A + A.T)
    x_star = rng.dirichlet(np.ones(d))
    b = A @ x_star
    return A, b, x_star


def run_validation():
    d = 50
    A, b, _ = make_instance(d=d, seed=777)
    rng = np.random.default_rng(778)
    x = rng.dirichlet(np.ones(d))
    g_exact = exact_gradient(A, b, x)

    # Exact expectation identity, computed by explicit probability weighting.
    all_g = A - b[:, None]
    weighted_mean = all_g @ x
    exact_identity_error = float(np.linalg.norm(weighted_mean - g_exact))

    # Monte Carlo estimate of E[g | x].
    n_single = 300_000
    ids = rng.choice(d, size=n_single, replace=True, p=x)
    sampled = (A[:, ids] - b[:, None]).T
    empirical_mean = sampled.mean(axis=0)
    relative_mean_error = float(
        np.linalg.norm(empirical_mean - g_exact) / (np.linalg.norm(g_exact) + 1e-12)
    )
    single_trace_variance = float(
        np.mean(np.sum((sampled - g_exact) ** 2, axis=1))
    )

    # Independent minibatch samples with replacement.  We use blocks to keep
    # memory bounded while estimating the trace of the conditional covariance.
    num_batches = 50_000
    batch_size = 8
    batch_sq_errors = []
    remaining = num_batches
    while remaining:
        block = min(5_000, remaining)
        batch_ids = rng.choice(d, size=(block, batch_size), replace=True, p=x)
        # Shape: block x d x batch_size; average across the last axis.
        batch_gradients = A[:, batch_ids].transpose(1, 0, 2) - b[None, :, None]
        batch_mean = batch_gradients.mean(axis=2)
        sq = np.sum((batch_mean - g_exact[None, :]) ** 2, axis=1)
        batch_sq_errors.extend(sq.tolist())
        remaining -= block
    batch8_trace_variance = float(np.mean(batch_sq_errors))
    variance_ratio = batch8_trace_variance / single_trace_variance

    # Verify the mirror map keeps the iterate strictly positive and normalized.
    x1 = entropic_mirror_step(x, g_exact, eta=0.01)
    simplex_sum_error = float(abs(x1.sum() - 1.0))
    min_coordinate_after_step = float(x1.min())

    result = {
        "dimension": d,
        "fixed_iterate_seed": 778,
        "draws_for_single_mean": n_single,
        "exact_weighted_identity_error_l2": exact_identity_error,
        "relative_monte_carlo_mean_error": relative_mean_error,
        "single_sample_trace_variance": single_trace_variance,
        "minibatch_size": batch_size,
        "minibatch_count": num_batches,
        "minibatch_trace_variance": batch8_trace_variance,
        "minibatch_to_single_variance_ratio": variance_ratio,
        "theoretical_variance_ratio": 1.0 / batch_size,
        "simplex_sum_error_after_md_step": simplex_sum_error,
        "minimum_coordinate_after_md_step": min_coordinate_after_step,
    }
    (OUT / "person2_validation.json").write_text(json.dumps(result, indent=2))

    # Plot the exact theoretical scaling and the empirical batch-8 check.
    m_values = np.array([1, 2, 4, 8, 16, 32], dtype=int)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(m_values, 1.0 / m_values, marker="o", label="Theory: 1/m")
    ax.scatter([8], [variance_ratio], marker="D", s=65, label="Empirical batch-8 check")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(m_values, labels=[str(v) for v in m_values])
    ax.set_xlabel("Minibatch size m")
    ax.set_ylabel("Trace covariance / single-sample trace covariance")
    ax.set_title("Minibatching reduces conditional variance by 1/m")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "minibatch_variance_scaling.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return result


if __name__ == "__main__":
    print(json.dumps(run_validation(), indent=2))
