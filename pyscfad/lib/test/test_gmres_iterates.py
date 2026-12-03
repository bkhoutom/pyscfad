"""Inner checkpoints preserve restarted GMRES and its operator workload."""
import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator, gmres as scipy_gmres

from pyscfad._src.scipy.sparse.linalg import gmres
from pyscfad.lib import _solver_memory


@pytest.mark.parametrize('complex_values', [False, True])
@pytest.mark.parametrize('preconditioned', [False, True])
def test_inner_iterates_match_scipy_without_extra_operator_calls(complex_values, preconditioned):
    rng = np.random.default_rng(18)
    matrix = np.diag(np.linspace(1., 4., 9)) + .08*rng.normal(size=(9, 9))
    rhs = rng.normal(size=9)
    if complex_values:
        matrix = matrix + .05j*rng.normal(size=matrix.shape)
        rhs = rhs + 1j*rng.normal(size=rhs.shape)
    precond = np.diag(1 / np.diag(matrix)) if preconditioned else None
    x0 = .1 * rhs
    expected_calls, actual_calls = [], []

    def operator(calls):
        def apply(x):
            calls.append(x.copy())
            return matrix @ x
        return LinearOperator(matrix.shape, matvec=apply, dtype=matrix.dtype)

    expected, info = scipy_gmres(operator(expected_calls), rhs, x0=x0,
        rtol=1e-10, atol=1e-12, restart=6, maxiter=100, M=precond)
    assert info == 0
    snapshots, blocks, reservations = [], [], []

    def save(x):
        snapshots.append(x.copy())
        reservations.append(_solver_memory.active_plans()[-1])

    actual, info = gmres(operator(actual_calls).matvec, rhs, x0=x0,
        tol=1e-10, atol=1e-12, restart=6, maxiter=100, M=precond,
        callback=lambda x: blocks.append(x.copy()), callback_type='x', iterate_callback=save)
    assert info == 0
    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=2e-14)
    np.testing.assert_allclose(actual_calls, expected_calls, atol=2e-14, rtol=2e-14)
    assert len(snapshots) > len(blocks)
    assert len(actual_calls) == 1 + len(snapshots) + len(blocks)
    assert all(plan['restart'] == 6 for plan in reservations)
    assert all(plan['working_vectors'] == 10 + int(preconditioned) for plan in reservations)
    assert not _solver_memory.active_plans()

    # The first block's kth snapshot must be its kth Krylov minimizer, not
    # the unchanged block-start vector or the scalar residual norm.
    for k, snapshot in enumerate(snapshots[:6], 1):
        expected_k, _ = scipy_gmres(matrix, rhs, x0=x0, rtol=1e-10, atol=1e-12,
                                   restart=k, maxiter=1, M=precond)
        np.testing.assert_allclose(snapshot, expected_k, atol=2e-14, rtol=2e-14)


@pytest.mark.parametrize('case', ['zero-rhs', 'exact-guess', 'identity', 'singular'])
def test_inner_checkpoints_handle_trivial_and_breakdown_cases(case):
    rhs = np.zeros(3) if case == 'zero-rhs' else np.arange(1., 4.)
    matrix = np.zeros((3, 3)) if case == 'singular' else np.eye(3)
    x0 = rhs.copy() if case == 'exact-guess' else None
    saved = []
    options = dict(tol=1e-12, atol=1e-14, restart=3, maxiter=2, x0=x0,
                   iterate_callback=lambda x: saved.append(x.copy()))
    if case == 'singular':
        with pytest.raises(RuntimeError, match='failed to converge'):
            gmres(matrix, rhs, **options)
        assert len(saved) == 1
        assert np.isfinite(saved[0]).all()
    else:
        actual, info = gmres(matrix, rhs, **options)
        np.testing.assert_allclose(actual, rhs, atol=1e-14)
        assert info == 0
        assert len(saved) == (1 if case == 'identity' else 0)


def test_callback_failure_unwinds_workspace_reservation():
    def interrupt(x):
        assert _solver_memory.active_plans()
        raise RuntimeError('interrupt inner step')
    with pytest.raises(RuntimeError, match='interrupt inner step'):
        gmres(np.diag([1., 2., 3.]), np.ones(3), atol=1e-12, iterate_callback=interrupt)
    assert not _solver_memory.active_plans()
