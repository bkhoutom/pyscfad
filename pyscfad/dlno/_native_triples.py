"""Deterministic triples on the RCCSD SciPy BLAS/OpenMP runtime.

Each native entry confines BLAS to one worker while C++ owns the OpenMP team.
The context restores the thread counts and preserves the dynamic policy.
"""
import numpy as np
from threadpoolctl import threadpool_limits

from pyscfad.cc._native_kernels import _ccsd_kernels as cpp


# Native counters reported as maxima over the Laplace grid. The extension
# calls the OpenMP team size sampling_threads even in deterministic mode.
PEAK_FIELDS = (
    'resident_tensor_bytes', 'reverse_buffer_bytes', 'deterministic_workspace_bytes',
    'numerator_cache_peak_bytes', 'rank_four_packing_bytes', 'sampling_threads',
    'setup_threads', 'occupied_block_batch_size', 'workspace_budget_bytes',
)


def _required():
    if cpp is None or not hasattr(cpp, 'triples_mrcc_point'):
        raise ImportError('rebuild pyscfad/cc/cpp for deterministic CCSD(T)')
    return cpp


def __getattr__(name):
    if name.startswith('TRIPLES_'):
        return getattr(_required(), name)
    raise AttributeError(name)


def require_deterministic():
    """Check for the full symmetric, streamed triples kernel."""
    kernel = _required()
    capabilities = ('TRIPLES_DIAGONAL_VIRTUAL_DRESSING', 'TRIPLES_MRCC_PARTITION',
                    'TRIPLES_DETERMINISTIC_BLOCKS', 'TRIPLES_QUADRATURE_STREAMING',
                    'TRIPLES_GROUPED_ADJOINT')
    if any(not getattr(kernel, name, False) for name in capabilities):
        raise RuntimeError('Rebuild pyscfad/cc/cpp for deterministic triples')


def require_workspace():
    if not getattr(_required(), 'TRIPLES_CONFIGURABLE_WORKSPACE', False):
        raise RuntimeError('Rebuild pyscfad/cc/cpp for configurable triples workspace')


def legacy_diagnostics(npoints, kernel_seconds):
    """Preserve historical fragment record fields for deterministic results."""
    return dict(
        mrcc_partition=True, mrcc_spin_expression=2024,
        standard_error=0., samples=0, pilot_samples=0, target_met=True,
        adaptive=False, target_standard_error=0., sampling_seconds=kernel_seconds,
        point_weighted_variances=np.zeros(npoints),
    )


class SymmetricDressing:
    """Prepare dressed tensors and propagate the response one point at a time."""

    def __init__(self, inputs):
        with threadpool_limits(1, user_api='blas'):
            self._engine = _required().StableTriplesDressing(
                inputs, full_external=True, mrcc_partition=True)

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def prepare(self, *args, **kwargs):
        with threadpool_limits(1, user_api='blas'):
            return self._engine.prepare(*args, **kwargs)

    def pullback(self, *args, **kwargs):
        with threadpool_limits(1, user_api='blas'):
            return self._engine.pullback(*args, **kwargs)


def triples_point(*args, **kwargs):
    """Contract a single weighted Laplace point and optional input derivatives."""
    with threadpool_limits(1, user_api='blas'):
        return _required().triples_mrcc_point(*args, **kwargs)
