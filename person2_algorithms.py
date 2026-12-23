"""Person 2 implementation: sampled-column stochastic entropic mirror descent.

The oracle samples columns of A conditionally on the current simplex iterate x:
    I | x ~ Categorical(x),   g(x, I) = A[:, I] - b.
For a minibatch, independent indices are drawn with replacement and the
corresponding column gradients are averaged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def _as_float_array(value: npt.ArrayLike, name: str) -> Array:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def validate_simplex(x: npt.ArrayLike, *, tol: float = 1e-10, strict: bool = True) -> Array:
    """Return x as float64 after checking simplex membership.

    strict=True requires a strictly positive iterate, as used by entropy MD.
    """
    arr = _as_float_array(x, "x")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("x must be a non-empty one-dimensional vector")
    if strict:
        if np.any(arr <= 0.0):
            raise ValueError("entropy mirror descent requires x_i > 0")
    elif np.any(arr < -tol):
        raise ValueError("x must be nonnegative")
    if not np.isclose(float(arr.sum()), 1.0, atol=tol, rtol=0.0):
        raise ValueError("x must sum to one")
    return arr


def _validate_problem(A: npt.ArrayLike, b: npt.ArrayLike, x: npt.ArrayLike) -> tuple[Array, Array, Array]:
    mat = _as_float_array(A, "A")
    vec = _as_float_array(b, "b")
    prob = validate_simplex(x)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("A must be a square matrix")
    if not np.allclose(mat, mat.T, rtol=1e-12, atol=1e-12):
        raise ValueError("A must be symmetric for grad f(x) = A @ x - b")
    if vec.ndim != 1 or vec.shape[0] != mat.shape[0]:
        raise ValueError("b must have the same dimension as A")
    if prob.shape[0] != mat.shape[1]:
        raise ValueError("x must have the same dimension as A")
    return mat, vec, prob


def exact_gradient(A: npt.ArrayLike, b: npt.ArrayLike, x: npt.ArrayLike) -> Array:
    """Compute the exact quadratic gradient A @ x - b."""
    mat, vec, prob = _validate_problem(A, b, x)
    return mat @ prob - vec


def sampled_column_gradient(
    A: npt.ArrayLike,
    b: npt.ArrayLike,
    x: npt.ArrayLike,
    rng: np.random.Generator,
) -> tuple[Array, int]:
    """Draw one column I ~ Categorical(x) and return A[:, I] - b and I."""
    mat, vec, prob = _validate_problem(A, b, x)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    index = int(rng.choice(prob.size, p=prob))
    return mat[:, index] - vec, index


def minibatch_column_gradient(
    A: npt.ArrayLike,
    b: npt.ArrayLike,
    x: npt.ArrayLike,
    rng: np.random.Generator,
    batch_size: int = 8,
) -> tuple[Array, npt.NDArray[np.int64]]:
    """Average batch_size iid sampled-column gradients (with replacement).

    Conditional on x, every sampled index has distribution Categorical(x).
    Sampling with replacement makes the covariance exactly Sigma(x)/batch_size.
    """
    mat, vec, prob = _validate_problem(A, b, x)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    indices = rng.choice(prob.size, size=batch_size, replace=True, p=prob)
    gradients = mat[:, indices] - vec[:, None]
    return gradients.mean(axis=1), np.asarray(indices, dtype=np.int64)


def entropic_mirror_step(x: npt.ArrayLike, gradient: npt.ArrayLike, eta: float) -> Array:
    """Apply one numerically stable exponentiated-gradient / entropy-MD step."""
    prob = validate_simplex(x)
    grad = _as_float_array(gradient, "gradient")
    if grad.ndim != 1 or grad.shape != prob.shape:
        raise ValueError("gradient must have the same shape as x")
    if not np.isfinite(eta) or eta <= 0.0:
        raise ValueError("eta must be finite and positive")

    # log x_{k+1} is proportional to log x_k - eta*g. Subtracting the maximum
    # before exponentiation is the standard log-sum-exp stabilization.
    log_weights = np.log(prob) - eta * grad
    log_weights -= np.max(log_weights)
    weights = np.exp(log_weights)
    next_x = weights / weights.sum()
    # Guard against accumulated floating-point drift without changing the
    # mathematical update; all entries remain positive in float64 here.
    next_x /= next_x.sum()
    return next_x


@dataclass(frozen=True)
class StochasticMDResult:
    final_iterate: Array
    averaged_iterate: Array
    history: Array
    column_reads: int


def stochastic_entropic_mirror_descent(
    A: npt.ArrayLike,
    b: npt.ArrayLike,
    x0: npt.ArrayLike,
    *,
    eta: float,
    n_steps: int,
    batch_size: int = 1,
    seed: Optional[int] = None,
) -> StochasticMDResult:
    """Run single-column (batch_size=1) or minibatch stochastic entropy MD.

    The returned averaged_iterate is the arithmetic average of x_1,...,x_N,
    matching the averaged-iterate convention used in stochastic MD analysis.
    """
    mat, vec, x = _validate_problem(A, b, x0)
    if not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not np.isfinite(eta) or eta <= 0.0:
        raise ValueError("eta must be finite and positive")

    rng = np.random.default_rng(seed)
    history = np.empty((n_steps + 1, x.size), dtype=np.float64)
    history[0] = x
    average = np.zeros_like(x)

    for k in range(1, n_steps + 1):
        # A, b, and the simplex iterate have already been validated above.
        # Avoid calling the public oracle helpers here: they validate the full
        # matrix on every call, which would turn a one-column oracle into an
        # O(d^2) matrix scan and invalidate the column-read cost model.
        if batch_size == 1:
            index = int(rng.choice(x.size, p=x))
            gradient = mat[:, index] - vec
        else:
            indices = rng.choice(x.size, size=batch_size, replace=True, p=x)
            gradient = mat[:, indices].mean(axis=1) - vec
        x = entropic_mirror_step(x, gradient, eta)
        history[k] = x
        average += (x - average) / k

    return StochasticMDResult(
        final_iterate=x,
        averaged_iterate=average,
        history=history,
        column_reads=n_steps * batch_size,
    )



def full_entropic_mirror_descent(
    A: npt.ArrayLike,
    b: npt.ArrayLike,
    x0: npt.ArrayLike,
    *,
    eta: float,
    n_steps: int,
) -> StochasticMDResult:
    """Run deterministic entropic mirror descent using the exact gradient.

    Each exact product A @ x uses all d columns, so column_reads = n_steps * d.
    The result type is shared with the stochastic implementation so both
    variants expose the same final/averaged iterates, history, and read count.
    """
    mat, vec, x = _validate_problem(A, b, x0)
    if not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer")
    if not np.isfinite(eta) or eta <= 0.0:
        raise ValueError("eta must be finite and positive")

    history = np.empty((n_steps + 1, x.size), dtype=np.float64)
    history[0] = x
    average = np.zeros_like(x)

    for k in range(1, n_steps + 1):
        # The input matrix was validated once above; do not rescan it here.
        gradient = mat @ x - vec
        x = entropic_mirror_step(x, gradient, eta)
        history[k] = x
        average += (x - average) / k

    return StochasticMDResult(
        final_iterate=x,
        averaged_iterate=average,
        history=history,
        column_reads=n_steps * mat.shape[1],
    )
