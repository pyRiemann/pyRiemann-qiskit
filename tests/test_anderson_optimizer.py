import numpy as np
import pytest

from pyriemann_qiskit.optimization.anderson_optimizer import (
    AndersonAccelerationOptimizer,
)


def quadratic(x):
    return np.sum(x**2)


def test_convergence():
    """Optimizer converges on a simple quadratic."""
    opt = AndersonAccelerationOptimizer(maxiter=30, m=5)
    result = opt.minimize(quadratic, x0=np.array([1.0, 2.0, 3.0]))
    assert result.fun < 1e-6


def test_trajectory_length():
    """trajectory_ has one entry per iteration plus the initial point."""
    opt = AndersonAccelerationOptimizer(maxiter=30, m=5, tol=0.0)
    opt.minimize(quadratic, x0=np.array([1.0, 2.0, 3.0]))
    # initial point + 30 iterations = 31
    assert len(opt.trajectory_) == 31


def test_loss_history_length():
    """loss_history_ matches trajectory_ length."""
    opt = AndersonAccelerationOptimizer(maxiter=30, m=5, tol=0.0)
    opt.minimize(quadratic, x0=np.array([1.0, 2.0, 3.0]))
    assert len(opt.loss_history_) == len(opt.trajectory_)


def test_trajectory_first_entry_is_x0():
    """First trajectory entry equals x0."""
    x0 = np.array([1.0, 2.0, 3.0])
    opt = AndersonAccelerationOptimizer(maxiter=10, m=5)
    opt.minimize(quadratic, x0=x0)
    np.testing.assert_array_equal(opt.trajectory_[0], x0)


def test_result_fields():
    """Result object has expected fields."""
    opt = AndersonAccelerationOptimizer(maxiter=10, m=5)
    result = opt.minimize(quadratic, x0=np.array([1.0, 0.5]))
    assert hasattr(result, "x")
    assert hasattr(result, "fun")
    assert hasattr(result, "nfev")
    assert hasattr(result, "nit")
    assert result.nfev > 0
    assert result.nit > 0


def test_nfev_count():
    """nfev equals 1 (initial) + maxiter * (2n + 1) at most."""
    n = 3
    maxiter = 5
    opt = AndersonAccelerationOptimizer(maxiter=maxiter, m=5, tol=0.0)
    result = opt.minimize(quadratic, x0=np.ones(n))
    # Each iteration: 2n grad evals + 1 update eval
    assert result.nfev == 1 + maxiter * (2 * n + 1)


def test_with_periodic_bounds():
    """Optimizer runs without error when periodic bounds are provided."""
    bounds = [(0, 2 * np.pi)] * 2
    opt = AndersonAccelerationOptimizer(maxiter=20, m=5)
    result = opt.minimize(quadratic, x0=np.array([0.5, 1.0]), bounds=bounds)
    assert result.fun >= 0
    # Result stays within bounds
    assert np.all(result.x >= 0)
    assert np.all(result.x <= 2 * np.pi)


@pytest.mark.parametrize("bound", [(-100, 100), (None, 100), (None, None)])
def test_inactive_bounds_do_not_change_trajectory(bound):
    """Non-periodic bounds that are never reached have no effect."""
    target = np.array([1.2, 2.0, 0.7])
    scale = np.array([1.0, 4.0, 0.3])

    def fun(x):
        return np.sum(scale * (x - target) ** 2)

    x0 = np.array([3.0, 0.1, 2.9])
    unbounded = AndersonAccelerationOptimizer(maxiter=10)
    unbounded.minimize(fun, x0=x0)
    bounded = AndersonAccelerationOptimizer(maxiter=10)
    result = bounded.minimize(fun, x0=x0, bounds=[bound] * 3)

    np.testing.assert_allclose(bounded.trajectory_, unbounded.trajectory_)
    np.testing.assert_allclose(result.x, target, atol=1e-5)


def test_periodic_wraparound():
    """Crossing a periodic bound gives the same angles, modulo 2*pi."""

    def fun(x):
        return np.sum(1 - np.cos(x + 0.3))

    x0 = np.array([0.4, 0.2])
    unbounded = AndersonAccelerationOptimizer(maxiter=10)
    unbounded.minimize(fun, x0=x0)
    bounded = AndersonAccelerationOptimizer(maxiter=10)
    result = bounded.minimize(fun, x0=x0, bounds=[(0, 2 * np.pi)] * 2)

    # The minimum (-0.3) is on the other side of the lower bound.
    np.testing.assert_allclose(result.x, 2 * np.pi - 0.3, atol=1e-4)
    np.testing.assert_allclose(
        np.exp(1j * np.array(bounded.trajectory_)),
        np.exp(1j * np.array(unbounded.trajectory_)),
        atol=1e-6,
    )


def test_settings():
    """settings property returns correct values."""
    opt = AndersonAccelerationOptimizer(maxiter=50, m=7, alpha=0.5, tol=1e-4)
    s = opt.settings
    assert s["maxiter"] == 50
    assert s["m"] == 7
    assert s["alpha"] == 0.5
    assert s["tol"] == 1e-4
