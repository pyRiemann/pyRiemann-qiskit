import numpy as np
import pytest

from pyriemann_qiskit.utils.quantum_provider import (
    SymbFidelityStatevectorKernel,
)


@pytest.mark.parametrize("n_samples", [3, 5])
def test_symbolic_kernel_parallel_evaluates_every_row(n_samples):
    """Parallel evaluation must include rows when n_jobs exceeds or does not
    divide the number of input samples.
    """
    kernel = SymbFidelityStatevectorKernel.__new__(
        SymbFidelityStatevectorKernel
    )
    kernel.n_jobs = 4
    kernel.function = lambda x, y: np.array([x + y])

    x_vec = np.arange(n_samples, dtype=np.float64)
    y_vec = np.array([10.0, 20.0])

    result = kernel.evaluate(x_vec, y_vec)
    expected = (x_vec[:, np.newaxis] + y_vec[np.newaxis, :]) ** 2

    np.testing.assert_allclose(result, expected)


def test_symbolic_kernel_parallel_handles_empty_input():
    """An empty input should return an empty kernel matrix."""
    kernel = SymbFidelityStatevectorKernel.__new__(
        SymbFidelityStatevectorKernel
    )
    kernel.n_jobs = 4
    kernel.function = lambda x, y: np.array([x + y])

    result = kernel.evaluate(np.array([], dtype=np.float64))

    assert result.shape == (0, 0)
