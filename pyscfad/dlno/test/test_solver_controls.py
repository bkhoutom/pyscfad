# Copyright 2026 The PySCFAD Authors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Deterministic solver dispatch, quadrature ownership and replay safety."""

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize('options', [
    {'mode': 'stochastic'},
    {'production_samples': 10},
    {'energy_tolerance': 1e-4},
    {'pilot_samples': 10},
])
def test_scalar_rejects_sampling_before_preparation(options):
    from pyscfad.dlno._solver_inputs import normalize_mp2_controls

    with pytest.raises(ValueError, match='deterministic|unsupported'):
        normalize_mp2_controls(options, defer_grid=True)


@pytest.mark.parametrize('kind', ['D', 'W', 'V'])
def test_matrix_providers_reject_sampling(kind):
    from pyscfad.dlno._solver_inputs import normalize_matrix_controls

    for options in ({'mode': 'stochastic'}, {'matrix_tolerance': 1e-4},
                    {'pair_pilot_samples': 20}, {'energy_tolerance': 1e-5}):
        with pytest.raises(ValueError, match='deterministic|unsupported'):
            normalize_matrix_controls(options, kind)


def test_triples_accept_only_deterministic_partition():
    from pyscfad.dlno._solver_inputs import normalize_triples_controls

    assert normalize_triples_controls(None, ccsd_t=False) is None
    assert normalize_triples_controls(None, ccsd_t=True) == {
        'mode': 'deterministic', 'partition': 'mrcc'}
    options = {'workspace_gib': 0.5}
    assert normalize_triples_controls(options, ccsd_t=True)['workspace_gib'] == 0.5
    for invalid in ({'mode': 'stochastic'}, {'partition': 'asymmetric'},
                    {'nsamples': 2}, {'workspace_gib': np.nan}):
        with pytest.raises(ValueError):
            normalize_triples_controls(invalid, ccsd_t=True)


def test_saved_quadrature_wins_over_fixed_preflight_grid():
    from pyscfad.dlno._solver_inputs import normalize_matrix_controls, normalize_mp2_controls

    saved = SimpleNamespace(mp2_grid=(np.array([0., 1.]), np.array([0.6, 0.4])))
    preflight = normalize_mp2_controls({'threads': 2}, defer_grid=True)
    options = normalize_mp2_controls(preflight, static=saved)
    matrix = normalize_matrix_controls(options)
    matrix['laplace_roots'][0] = 8.
    np.testing.assert_array_equal(options['laplace_roots'], [0., 1.])
    np.testing.assert_array_equal(saved.mp2_grid[0], [0., 1.])
    np.testing.assert_array_equal(matrix['laplace_weights'], [0.6, 0.4])
    assert matrix['threads'] == 2
    assert matrix['target_batch_size'] is None
    assert 'laplace_weights' not in normalize_matrix_controls({}, 'V')


def test_matrix_memory_tracks_batch_limit_and_empty_space():
    from pyscfad.dlno._solver_inputs import estimate_matrix_memory

    whole = estimate_matrix_memory(4, 2, 3, 2, {})
    split = estimate_matrix_memory(4, 2, 3, 2, {'target_batch_size': 1})
    assert whole['total_bytes'] - split['total_bytes'] == 2 * 8 * 2 * 3 * 3
    empty = estimate_matrix_memory(0, 2, 3, 2, {})
    assert empty['total_bytes'] == empty['output_buffers']


def test_empty_domain_preserves_array_layout_and_replay_validation():
    from pyscfad.dlno import lis_densities
    from pyscfad.dlno._solver_inputs import host_inputs

    factors = np.empty((4, 6), order='F').reshape(4, 2, 3)
    arrays = {'foo': -np.eye(2), 'fvv': np.eye(3), 'B': factors}
    assert host_inputs(arrays, native_factors=True)['B'] is factors
    arrays['B'] = np.empty((0, 2, 3))
    metadata = {'fragment_id': 4, 'target_indices': (0, 1)}
    opts = {'global_seed': 7, 'threads': 1}
    result = lis_densities.solve_matrices(arrays, metadata, opts)
    assert result['energy'] == 0.
    assert result['diagnostics']['energy_standard_error'] == 0.
    seeds = dict(energy_bar=1., occupied_bar=np.eye(2), virtual_bar=np.eye(3))
    bars = lis_densities.pullback_matrices(arrays, result, **seeds)
    for name, array in arrays.items():
        np.testing.assert_array_equal(bars[name], np.zeros_like(array))
    arrays['foo'][0, 0] -= 0.1
    with pytest.raises(ValueError, match='fingerprint'):
        lis_densities.pullback_matrices(arrays, result, **seeds)


def test_stale_sequential_workspace_fails_before_native_dispatch():
    from pyscfad.dlno import lis_densities

    forward = {'diagnostics': {'native_version': 'incompatible'}}
    with pytest.raises(ValueError, match='version'):
        lis_densities.finish_sequential_virtual(forward, np.eye(1))


@pytest.mark.parametrize('kind', ['D', 'W'])
def test_single_excitation_scalar_and_matrix_replay(kind):
    from pyscfad.dlno import _native_mp2, domain_mp2, lis_densities

    if not _native_mp2.available():
        pytest.skip('requires deterministic MP2/D/W kernels')
    # At a zero quadrature root, E = -weight * B**4 regardless of the gap.
    arrays = dict(foo=-np.eye(1), fvv=np.eye(1), B=np.array([[[0.5]]]))
    metadata = dict(fragment_id=4, target_indices=(0,))
    options = dict(threads=1, laplace_roots=[0.], laplace_weights=[0.25])
    scalar = domain_mp2.solve(arrays, metadata, options)
    matrix = lis_densities.solve_matrices(arrays, metadata, options, matrix_kind=kind)
    bars = lis_densities.pullback_matrices(arrays, matrix, energy_bar=1.,
                                     occupied_bar=np.zeros((1, 1)),
                                     virtual_bar=np.zeros((1, 1)))
    assert scalar['energy'] == matrix['energy'] == -1 / 64
    assert scalar['metadata']['effective_seed'] == matrix['metadata']['effective_seeds'][0]
    for name, value in arrays.items():
        expected = np.full_like(value, -1 / 8 if name == 'B' else 0.)
        np.testing.assert_array_equal(scalar['cotangents'][name], expected)
        np.testing.assert_array_equal(bars[name], expected)


@pytest.mark.parametrize('kind', ['D', 'W', 'V'])
def test_density_replay_is_independent_of_error_estimates(kind):
    """The deterministic pullback needs the density and replay, even without statistics."""
    from pyscfad.dlno import _native_mp2, lis_densities

    if kind != 'V' and not _native_mp2.available():
        pytest.skip('requires deterministic MP2/D/W kernels')
    inputs = dict(foo=-np.eye(1), fvv=np.eye(1), B=np.array([[[.5]]]))
    metadata = dict(fragment_id=0, target_indices=(0,))
    controls = {} if kind == 'V' else dict(laplace_roots=[0.], laplace_weights=[.25])
    forward = lis_densities.solve_matrices(inputs, metadata, controls, matrix_kind=kind)
    info = forward['diagnostics']
    for name in ('occupied', 'virtual'):
        np.testing.assert_array_equal(info.pop(name + '_standard_error'), np.zeros((1, 1)))
        assert info.pop(name + '_frobenius_se') == 0.
    if kind != 'V':
        assert info.pop('energy_standard_error') == 0.
    # For V the occupied Gram is B**4. D/W use E = -B**4/4.
    bars = lis_densities.pullback_matrices(
        inputs, forward, energy_bar=0. if kind == 'V' else 1.,
        occupied_bar=np.eye(1) if kind == 'V' else np.zeros((1, 1)),
        virtual_bar=np.zeros((1, 1)))
    np.testing.assert_allclose(bars['B'], .5 if kind == 'V' else -.125)


@pytest.mark.parametrize('key', ['laplace_roots', 'laplace_weights'])
def test_mp2_rejects_complex_grid_before_scf(key):
    from pyscfad.dlno._solver_inputs import normalize_mp2_controls

    controls = dict(laplace_roots=[0.], laplace_weights=[.25])
    controls[key] = np.array([1. + .1j])
    with pytest.raises(ValueError, match=key):
        normalize_mp2_controls(controls, defer_grid=True)


def test_preflight_validates_a_supplied_selection_before_deferring_grid():
    from pyscfad.dlno._solver_inputs import normalize_mp2_controls

    saved = SimpleNamespace(mp2_grid=(np.array([-1.]), np.array([.25])))
    with pytest.raises(ValueError, match='nonnegative'):
        normalize_mp2_controls({}, static=saved, defer_grid=True)
