import numpy as np

from pyriemann_qiskit.utils.quantum_provider import (
    SymbFidelityStatevectorKernel,
)


def test_symbolic_kernel_symmetric_evaluation_includes_diagonal():
    """A symmetric fidelity kernel must evaluate its diagonal entries."""
    kernel = SymbFidelityStatevectorKernel.__new__(
        SymbFidelityStatevectorKernel
    )
    kernel.n_jobs = 1
    kernel.function = lambda x, y: np.array(
        [1.0 if x == y else 0.5]
    )

    samples = np.array([1.0, 2.0, 3.0])
    result = kernel.evaluate(samples)

    np.testing.assert_allclose(np.diag(result), np.ones(len(samples)))
    np.testing.assert_allclose(result, result.T)
