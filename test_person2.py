"""Unit tests for Person 2's stochastic mirror-descent components."""
import numpy as np
import pytest

from person2_algorithms import (
    exact_gradient,
    sampled_column_gradient,
    minibatch_column_gradient,
    entropic_mirror_step,
    stochastic_entropic_mirror_descent,
    full_entropic_mirror_descent,
)


@pytest.fixture
def problem():
    A = np.array(
        [[4.0, 0.7, 0.2], [0.7, 3.0, 0.4], [0.2, 0.4, 2.0]],
        dtype=np.float64,
    )
    b = np.array([0.4, -0.1, 0.25], dtype=np.float64)
    x = np.array([0.2, 0.3, 0.5], dtype=np.float64)
    return A, b, x


def test_single_column_oracle_has_exact_weighted_expectation(problem):
    A, b, x = problem
    exact = exact_gradient(A, b, x)
    # E[A[:, I] - b | x] = sum_i x_i (A[:,i] - b).
    weighted = (A - b[:, None]) @ x
    np.testing.assert_allclose(weighted, exact, rtol=1e-13, atol=1e-13)


def test_sampled_oracle_monte_carlo_mean(problem):
    A, b, x = problem
    exact = exact_gradient(A, b, x)
    rng = np.random.default_rng(1234)
    samples = np.vstack([sampled_column_gradient(A, b, x, rng)[0] for _ in range(80_000)])
    np.testing.assert_allclose(samples.mean(axis=0), exact, rtol=0.0, atol=0.035)


def test_minibatch_is_average_of_sampled_columns(problem):
    A, b, x = problem
    rng = np.random.default_rng(22)
    g, ids = minibatch_column_gradient(A, b, x, rng, batch_size=8)
    expected = np.mean([A[:, i] - b for i in ids], axis=0)
    np.testing.assert_allclose(g, expected, rtol=1e-13, atol=1e-13)
    assert len(ids) == 8


def test_entropic_step_preserves_simplex_and_positive_support(problem):
    _, _, x = problem
    g = np.array([1.0, -0.5, 0.2])
    updated = entropic_mirror_step(x, g, eta=0.4)
    assert np.all(updated > 0)
    assert np.isclose(updated.sum(), 1.0, atol=1e-14)


def test_stochastic_md_returns_simplex_average_and_correct_read_count(problem):
    A, b, x = problem
    result = stochastic_entropic_mirror_descent(
        A, b, x, eta=0.01, n_steps=100, batch_size=8, seed=7
    )
    assert result.column_reads == 800
    assert result.history.shape == (101, 3)
    assert np.all(result.history > 0)
    assert np.allclose(result.history.sum(axis=1), 1.0, atol=1e-13)
    assert np.all(result.averaged_iterate > 0)
    assert np.isclose(result.averaged_iterate.sum(), 1.0, atol=1e-13)


def test_bad_minibatch_size_raises(problem):
    A, b, x = problem
    with pytest.raises(ValueError):
        minibatch_column_gradient(A, b, x, np.random.default_rng(0), batch_size=0)


def test_nonsymmetric_matrix_is_rejected(problem):
    A, b, x = problem
    A_bad = A.copy()
    A_bad[0, 1] += 0.1
    with pytest.raises(ValueError, match="symmetric"):
        exact_gradient(A_bad, b, x)


def test_full_gradient_md_counts_all_columns_and_preserves_simplex(problem):
    A, b, x = problem
    result = full_entropic_mirror_descent(A, b, x, eta=0.01, n_steps=100)
    assert result.column_reads == 100 * A.shape[1]
    assert result.history.shape == (101, A.shape[0])
    assert np.all(result.history > 0)
    assert np.allclose(result.history.sum(axis=1), 1.0, atol=1e-13)
    assert np.isclose(result.averaged_iterate.sum(), 1.0, atol=1e-13)
