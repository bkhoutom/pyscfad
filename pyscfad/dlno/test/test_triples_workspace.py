"""Check the native triples workspace budget and the memory headroom limit."""
from types import SimpleNamespace

import numpy as np
import pytest

from pyscfad.dlno import _solver_inputs, ccsd_t, _native_triples as native
from pyscfad.dlno.test._triples_reference import fixture
from pyscfad.dlno.ccsd_t import make_solver
from pyscfad import lib


@pytest.mark.parametrize('value', [0.5, 16, 64])
def test_deterministic_workspace_control(value):
    supplied = {'workspace_gib': value}
    actual = _solver_inputs.normalize_triples_controls(supplied, ccsd_t=True)
    defaults = _solver_inputs.normalize_triples_controls(None, ccsd_t=True)
    assert actual == dict(defaults, workspace_gib=float(value))
    assert supplied == {'workspace_gib': value}


@pytest.mark.parametrize('value', [0, -1, np.nan, np.inf, True, None, 'bad'])
def test_invalid_workspace_is_rejected(value):
    with pytest.raises(ValueError, match='workspace_gib.*finite and positive'):
        _solver_inputs.normalize_triples_controls({'workspace_gib': value}, ccsd_t=True)
    with pytest.raises(ValueError, match='workspace_gib.*finite and positive'):
        ccsd_t.run_triples(fixture(selected=2), np.array([.37]), np.array([1.]),
                           with_grad=False, max_memory=2000., workspace_gib=value)


@pytest.mark.parametrize('with_grad', [False, True])
def test_native_workspace_above_16_gib_preserves_energy_and_bars(with_grad):
    engine = native.SymmetricDressing(fixture(selected=2))
    prepared = engine.prepare(.37)
    default = native.triples_point(prepared, with_grad=with_grad)
    larger = native.triples_point(prepared, with_grad=with_grad,
                                  workspace_limit_bytes=68719476736)
    no, nv = prepared[0].shape
    ns = prepared[8].shape[0]
    # Only projected GV needs swapped pairs. T2O keeps both pair orders.
    elements = ns * nv**3 + 2 * no * (no + ns) * nv**2
    assert default['rank_four_packing_bytes'] == 8 * (1 + int(with_grad)) * elements
    assert default['workspace_budget_bytes'] == 17179869184
    assert larger['workspace_budget_bytes'] == 68719476736
    np.testing.assert_allclose(larger['energy'], default['energy'], rtol=3e-12, atol=3e-13)
    if with_grad:
        for actual, expected in zip(larger['cotangents'], default['cotangents']):
            np.testing.assert_allclose(actual, expected, rtol=3e-10, atol=3e-12)


@pytest.mark.parametrize('with_grad', [False, True])
def test_workspace_cap_and_headroom_reach_native_without_changing_result(monkeypatch, with_grad):
    monkeypatch.setattr(ccsd_t, 'current_memory', lambda: (0., 0.))
    inputs = fixture(selected=2)
    common = dict(with_grad=with_grad, max_memory=137438.953472)
    baseline, expected_bars = ccsd_t.run_triples(inputs, np.array([.37]),
                                                 np.array([1.]), **common)
    assert baseline[1]['workspace_budget_bytes'] == 17179869184
    for cap, total_mb, expected_budget in [(64., 137438.953472, 68719476736),
                                           (64., 10., 10000000),
                                           (1e-6, 2000., 1073)]:
        (actual, diagnostics), bars = ccsd_t.run_triples(
            inputs, np.array([.37]), np.array([1.]), with_grad=with_grad,
            max_memory=total_mb, workspace_gib=cap)
        assert diagnostics['workspace_budget_bytes'] == expected_budget
        np.testing.assert_allclose(actual, baseline[0], rtol=3e-12, atol=3e-13)
        if with_grad:
            for got, want in zip(bars, expected_bars):
                np.testing.assert_allclose(got, want, rtol=3e-10, atol=3e-12)
        else:
            assert bars is None


def test_old_native_module_requires_rebuild(monkeypatch):
    monkeypatch.delattr(native.cpp, 'TRIPLES_CONFIGURABLE_WORKSPACE', raising=False)
    with pytest.raises(RuntimeError, match='Rebuild.*workspace'):
        ccsd_t.run_triples(fixture(selected=2), np.array([.37]), np.array([1.]),
                           with_grad=False, max_memory=2000., workspace_gib=64.)


def test_missing_deterministic_kernel_feature_requires_rebuild(monkeypatch):
    monkeypatch.delattr(native.cpp, 'TRIPLES_GROUPED_ADJOINT')
    grid = np.array([.37]), np.array([1.]), {}
    with pytest.raises(RuntimeError, match='Rebuild.*deterministic triples'):
        make_solver(None, grid, with_grad=True)


def test_solver_forwards_workspace_control(monkeypatch):
    monkeypatch.setattr(ccsd_t, 'current_memory', lambda: (0., 0.))
    t1, t2, gv, go, gg, fov, foo, fvv, u = fixture(selected=2)
    options = _solver_inputs.normalize_triples_controls({'workspace_gib': 64.}, ccsd_t=True)
    solver = make_solver(options, (np.array([.37]), np.array([1.]), {}), with_grad=False)
    eris = SimpleNamespace(ovvv=lib.pack_tril(gv.reshape(12, 4, 4)).reshape(3, 4, -1),
                           ovoo=go, ovov=gg, fock=np.block([[foo, fov], [fov.T, fvv]]))
    energy, diagnostics = solver(SimpleNamespace(max_memory=137438.953472), eris, u.T,
                                 t1=t1, t2=t2)
    assert np.isfinite(energy)
    assert diagnostics['workspace_budget_bytes'] == 68719476736
    # Keep the historical diagnostic fields in fragment records.
    assert diagnostics['standard_error'] == diagnostics['target_standard_error'] == 0.
    assert diagnostics['samples'] == diagnostics['pilot_samples'] == 0
    assert diagnostics['target_met'] and not diagnostics['adaptive']
    assert diagnostics['sampling_seconds'] == diagnostics['production_seconds']
    assert diagnostics['sampling_threads'] == diagnostics['setup_threads']
    np.testing.assert_array_equal(diagnostics['point_weighted_variances'], np.zeros(1))


def test_multiple_batches_and_minimum_workspace_preserve_prepared_bars(monkeypatch):
    monkeypatch.setattr(ccsd_t, 'current_memory', lambda: (0., 0.))
    monkeypatch.delenv('PYSCFAD_TRIPLES_NUMERATOR_CACHE_MB', raising=False)
    rng = np.random.default_rng(584)
    no, nv = 9, 2
    shapes = [(no, nv), (no, no, nv, nv), (no, nv, nv, nv),
              (no, nv, no, no), (no, nv, no, nv), (no, nv)]
    inputs = tuple(rng.normal(scale=.1, size=shape) for shape in shapes)
    inputs += (np.diag(-np.linspace(.3, 1.2, no)), np.diag([.2, 1.]), np.eye(no)[:, :3])
    engine = native.SymmetricDressing(inputs)
    prepared = engine.prepare(.37)

    def point(budget):
        return native.triples_point(prepared, -.2, with_grad=True,
                                    workspace_limit_bytes=budget, block_batch_size=128)

    minimum, full = point(0), point(2**28)
    assert minimum['occupied_block_batch_size'] == 1
    assert full['occupied_block_batch_size'] == 128
    assert full['occupied_block_batches'] == 2
    assert full['connected_build_blocks'] == 135
    assert full['numerator_cache_peak_bytes'] == 128 * 2 * nv**3 * 8
    np.testing.assert_allclose(minimum['energy'], full['energy'], rtol=3e-12, atol=3e-13)
    for got, want in zip(minimum['cotangents'], full['cotangents']):
        np.testing.assert_allclose(got, want, rtol=3e-10, atol=3e-12)

    # The public runner also has a partial final batch for 135 occupied blocks.
    expected_bars = engine.pullback(.37, full['cotangents'])
    for with_grad in (False, True):
        (energy, diagnostics), bars = ccsd_t.run_triples(
            inputs, np.array([.37]), np.array([-.2]), with_grad=with_grad, max_memory=2000.)
        assert diagnostics['occupied_block_batch_size'] == 32
        np.testing.assert_allclose(energy, full['energy'], rtol=3e-12, atol=3e-13)
        if with_grad:
            for got, want in zip(bars, expected_bars):
                np.testing.assert_allclose(got, want, rtol=3e-10, atol=3e-12)
        else:
            assert bars is None
