"""Deterministic triples energy and response against full-tensor equations."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyscfad import lib
from pyscfad.dlno.mrcc_triples import run_mrcc
from pyscfad.dlno.smooth_triples import make_solver
from pyscfad.dlno.test._triples_reference import fixture, reference


@pytest.mark.parametrize('selected', [1, 2, 3])
@pytest.mark.parametrize('spectrum', ['dense', 'diagonal', 'degenerate'])
def test_energy_and_all_nine_bars(selected, spectrum):
    inputs = list(fixture(selected=selected, degenerate=spectrum == 'degenerate'))
    if spectrum == 'diagonal':
        inputs[6] = np.diag([-.8, -1.2, -.4])
        inputs[7] = np.diag([1.1, .3, 1.6, .7])
    inputs = tuple(map(jnp.asarray, inputs))
    nodes, weights = np.array([0., .37]), np.array([.2, .8])

    def energy(values):
        return sum(w * reference(values, t) for t, w in zip(nodes, weights))

    expected, expected_bars = jax.value_and_grad(energy)(inputs)
    (actual, diagnostics), bars = run_mrcc(
        inputs, nodes, weights, with_grad=True, max_memory=2000.)
    forward, _ = run_mrcc(inputs, nodes, weights, with_grad=False, max_memory=2000.)
    np.testing.assert_allclose([actual, forward[0]], expected, rtol=3e-11, atol=3e-13)
    assert len(bars) == len(expected_bars) == 9
    for i, (got, want) in enumerate(zip(bars, expected_bars)):
        np.testing.assert_allclose(got, want, rtol=3e-10, atol=3e-12, err_msg=f'input {i}')
    assert diagnostics['connected_build_blocks'] == len(nodes) * selected * 6
    assert diagnostics['connected_gemm_calls'] == 12 * diagnostics['connected_build_blocks']
    assert diagnostics['occupied_block_batch_size'] <= 32


def test_solver_custom_vjp_with_packed_ovvv():
    inputs = tuple(map(jnp.asarray, fixture(selected=2)))
    grid = np.array([.37]), np.array([1.]), {}
    solver = make_solver({'mode': 'deterministic'}, grid, with_grad=True)

    def energy(values):
        t1, t2, gv, go, gg, fov, foo, fvv, u = values
        eris = SimpleNamespace(ovvv=lib.pack_tril(gv.reshape(12, 4, 4)).reshape(3, 4, -1),
                               ovoo=go, ovov=gg, fock=jnp.block([[foo, fov], [fov.T, fvv]]))
        return solver(SimpleNamespace(max_memory=2000.), eris, u.T, t1=t1, t2=t2)[0]

    def packed_reference(values):
        values = list(values)
        packed = lib.pack_tril(values[2].reshape(12, 4, 4))
        values[2] = lib.unpack_tril(packed).reshape(3, 4, 4, 4)
        return reference(values, .37)

    actual, bars = jax.value_and_grad(energy)(inputs)
    expected, expected_bars = jax.value_and_grad(packed_reference)(inputs)
    np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-13)
    for got, want in zip(bars, expected_bars):
        np.testing.assert_allclose(got, want, rtol=3e-10, atol=3e-12)


def test_diagonal_degenerate_fock_off_diagonal_response():
    inputs = list(fixture(selected=2))
    inputs[6] = np.diag([-.8, -.8, -.4])
    inputs[7] = np.diag([.3, .3, 1.1, 1.6])
    nodes, weights = np.array([.37]), np.array([1.])
    (_, diagnostics), bars = run_mrcc(inputs, nodes, weights, with_grad=True, max_memory=2000.)
    assert diagnostics['diagonal_occupied_points'] == diagnostics['diagonal_virtual_points'] == 1

    def energy(values):
        return run_mrcc(values, nodes, weights, with_grad=False, max_memory=2000.)[0][0]

    for k in (6, 7):
        direction = np.zeros_like(inputs[k])
        direction[0, 1] = direction[1, 0] = 1.
        h = 1e-5
        plus, minus = list(inputs), list(inputs)
        plus[k] = inputs[k] + h * direction
        minus[k] = inputs[k] - h * direction
        finite = (energy(plus) - energy(minus)) / (2 * h)
        np.testing.assert_allclose(np.sum(bars[k] * direction), finite, rtol=2e-7, atol=2e-10)


def rotate(values, q):
    axes = ((0,), (0, 1), (0,), (0, 2, 3), (0, 2),
            (0,), (0, 1), (), (0,))
    out = []
    for value, indices in zip(values, axes):
        for axis in indices:
            value = jnp.moveaxis(jnp.tensordot(q.T, value, axes=(1, axis)), 0, axis)
        out.append(value)
    return tuple(out)


@pytest.mark.parametrize('node', [0., .37])
@pytest.mark.parametrize('with_grad', [False, True])
def test_occupied_frame_rotation_preserves_energy_and_derivatives(node, with_grad):
    q = jnp.asarray(np.linalg.qr(np.random.default_rng(788).normal(size=(3, 3)))[0])
    old = list(map(jnp.asarray, fixture(selected=2)))
    old[8] = q[:, :2]
    old = tuple(old)
    transformed, transpose = jax.vjp(lambda values: rotate(values, q), old)
    assert float(jnp.max(jnp.abs(transformed[8]-jnp.eye(3)[:, :2]))) < 2e-15
    expected, expected_bars = jax.value_and_grad(reference)(old, node)
    (energy, diagnostics), bars = run_mrcc(
        transformed, np.array([node]), np.array([1.]), with_grad=with_grad, max_memory=2000.)
    assert diagnostics['selected_occupied_frame']
    np.testing.assert_allclose(energy, expected, rtol=3e-11, atol=3e-13)
    if with_grad:
        actual, = transpose(tuple(map(jnp.asarray, bars)))
        for i, (got, want) in enumerate(zip(actual, expected_bars)):
            np.testing.assert_allclose(got, want, rtol=3e-10, atol=3e-12,
                                       err_msg=f'input {i}')
    else:
        assert bars is None


@pytest.mark.parametrize('degenerate', [False, True])
def test_semicanonical_occupied_dense_projection_full_response(degenerate):
    from pyscfad.dlno import _native_triples as native
    old = tuple(map(jnp.asarray, fixture(selected=2, degenerate=degenerate)))
    q = jnp.asarray(np.linalg.eigh(old[6])[1])
    transformed, transpose = jax.vjp(lambda values: rotate(values, q), old)
    engine = native.StableTriplesDressing(tuple(map(np.asarray, transformed)), full_external=True)
    assert engine.occupied_diagonal_at(.37)
    assert not engine.selected_occupied_frame
    expected, expected_bars = jax.value_and_grad(reference)(old, .37)
    (energy, _), bars = run_mrcc(
        transformed, np.array([.37]), np.array([1.]), with_grad=True, max_memory=2000.)
    actual, = transpose(tuple(map(jnp.asarray, bars)))
    np.testing.assert_allclose(energy, expected, rtol=3e-11, atol=3e-13)
    for got, want in zip(actual, expected_bars):
        np.testing.assert_allclose(got, want, rtol=3e-10, atol=3e-12)
