"""Numerical Hessian accuracy, gradient-adapter, and restart contracts."""
from types import SimpleNamespace

import numpy as np
import pytest

from pyscfad import gto
from pyscfad.dlno_stc import ccsd


def module():
    from pyscfad.dlno_stc import numerical_hessian
    return numerical_hessian


def polynomial():
    coords = np.array([[.2, -.3, .4], [.7, .1, -.2]])
    matrix = np.arange(36, dtype=float).reshape(6, 6) / 37
    matrix = matrix + matrix.T + np.eye(6)

    def gradient(x):
        flat = x.ravel()
        return (matrix @ flat + .7 * flat**3).reshape(x.shape)

    expected = matrix + np.diag(2.1 * coords.ravel()**2)
    return coords, gradient, expected


def test_richardson_cancels_central_difference_error_and_preserves_input():
    coords, gradient, expected = polynomial()
    original = coords.copy()
    calls = []

    def evaluate(x):
        calls.append(x.copy())
        return gradient(x)

    result = module().finite_difference(evaluate, coords, step=.1)
    np.testing.assert_allclose(result.hessian_coarse - expected, .007*np.eye(6), atol=1e-13)
    np.testing.assert_allclose(result.hessian_fine - expected, .00175*np.eye(6), atol=1e-13)
    np.testing.assert_allclose(result.raw_hessian, expected, atol=1e-13)
    np.testing.assert_allclose(result.hessian, expected, atol=1e-13)
    np.testing.assert_array_equal(coords, original)
    assert len(calls) == 24
    assert all(np.count_nonzero(x - coords) == 1 for x in calls)
    assert result.antisymmetry_max < 1e-13
    assert result.extrapolation_correction_max == pytest.approx(.00175)


def test_unsymmetrized_columns_and_optional_single_step():
    coords = np.zeros((1, 3))
    matrix = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])
    gradient = lambda x: (matrix @ x.ravel()).reshape(x.shape)
    result = module().finite_difference(gradient, coords, richardson=False)
    np.testing.assert_allclose(result.raw_hessian, matrix)
    np.testing.assert_allclose(result.hessian, (matrix + matrix.T) / 2)
    assert result.antisymmetry_max == pytest.approx(4.)
    assert result.hessian_fine is None
    assert result.extrapolation_correction_max == 0.
    raw = module().finite_difference(gradient, coords, symmetrize=False)
    np.testing.assert_allclose(raw.hessian, matrix)


@pytest.mark.parametrize('step', [0, -.01, np.inf, np.nan])
def test_invalid_step_does_not_evaluate_gradient(step):
    def forbidden(coords):
        pytest.fail('invalid step reached gradient')
    with pytest.raises(ValueError, match='step'):
        module().finite_difference(forbidden, np.zeros((1, 3)), step=step)


@pytest.mark.parametrize('coords', [np.zeros(3), np.zeros((0, 3)), [[np.nan, 0, 0]]])
def test_invalid_coordinates(coords):
    with pytest.raises(ValueError, match='coord'):
        module().finite_difference(lambda x: x, coords)


@pytest.mark.parametrize('bad', [np.zeros(3), np.full((1, 3), np.nan)])
def test_bad_gradient_stops_assembly(bad):
    with pytest.raises(ValueError, match='gradient'):
        module().finite_difference(lambda x: bad, np.zeros((1, 3)))


def test_step_below_coordinate_resolution_is_rejected():
    with pytest.raises(ValueError, match='step|displace'):
        module().finite_difference(lambda x: x, np.ones((1, 3)), step=1e-20)


@pytest.fixture
def adapter(monkeypatch):
    mol = gto.Mole(atom='H 0 0 0; H 0 0 1.4', unit='Bohr', basis='sto-3g', verbose=0)
    mol.build(trace_exp=False, trace_ctr_coeff=False)
    selected = ccsd.CCSDSelections(None, ())
    counts = dict(scf=0, selection=0, gradients=0, stop_after=None)

    def build_mf(current):
        counts['scf'] += 1
        return SimpleNamespace(mol=current, converged=True)

    def build_static(mf):
        counts['selection'] += 1
        return selected

    def materialize(mf, plan, **options):
        assert plan is selected
        assert options['mp2_aux_svd_tol'] is None
        return plan

    def evaluate(current, builder, static, **options):
        assert callable(builder)
        assert isinstance(static, ccsd.CCSDSelections)
        assert options['include_hf'] is True and options['ccsd_t'] is True
        assert options['cc_solver'] == 'deterministic'
        assert options['mp2_aux_svd_tol'] is None and options['lis_aux_svd_tol'] is None
        if counts['stop_after'] is not None and counts['gradients'] == counts['stop_after']:
            raise RuntimeError('interrupted gradient')
        counts['gradients'] += 1
        coords = np.asarray(current.atom_coords())
        return float(np.sum(coords**2)), SimpleNamespace(coords=2*coords)

    monkeypatch.setattr(ccsd, 'materialize_static_selections', materialize, raising=False)
    monkeypatch.setattr(ccsd, 'value_and_grad', evaluate)
    return mol, build_mf, build_static, counts


def test_dlno_adapter_prepares_one_reference_and_includes_total_gradient(adapter):
    mol, build_mf, build_static, counts = adapter
    coords = np.asarray(mol.atom_coords()).copy()
    result = module().kernel(mol, build_mf, build_static=build_static)
    np.testing.assert_allclose(result.hessian, 2*np.eye(6), atol=1e-12)
    assert counts['scf'] == counts['selection'] == 1
    assert counts['gradients'] == 24
    np.testing.assert_array_equal(mol.atom_coords(), coords)


def test_interrupted_hessian_resumes_without_reselecting_or_repeating_gradients(adapter, tmp_path):
    mol, build_mf, build_static, counts = adapter
    options = dict(build_static=build_static, checkpoint_dir=tmp_path,
                   checkpoint_metadata={'scf_tol': 1e-12, 'selection_cutoff': 1e-5})
    counts['stop_after'] = 3
    with pytest.raises(RuntimeError, match='interrupted'):
        module().kernel(mol, build_mf, **options)
    counts['stop_after'] = None
    seen = []
    result = module().kernel(mol, build_mf, resume=True,
        callback=lambda key, energy, gradient, cached: seen.append(cached), **options)
    np.testing.assert_allclose(result.hessian, 2*np.eye(6), atol=1e-12)
    assert counts['scf'] == counts['selection'] == 1
    assert counts['gradients'] == 24
    assert len(seen) == 24 and sum(seen) == 3
    again = module().kernel(mol, build_mf, resume=True, **options)
    np.testing.assert_array_equal(again.hessian, result.hessian)
    assert counts['gradients'] == 24


@pytest.mark.parametrize('change', ['step', 'geometry', 'nuclear_model', 'callback_settings',
                                   'solver', 'cc_tolerance'])
def test_resume_rejects_changed_scientific_inputs(adapter, tmp_path, monkeypatch, change):
    mol, build_mf, build_static, counts = adapter
    options = dict(build_static=build_static, checkpoint_dir=tmp_path,
                   checkpoint_metadata={'scf_tol': 1e-12})
    module().kernel(mol, build_mf, **options)
    if change == 'step':
        options['step'] = .01
    elif change == 'geometry':
        coords = np.asarray(mol.atom_coords()).copy()
        coords[1, 2] += .01
        mol = mol.set_geom_(coords, unit='Bohr', inplace=False)
    elif change == 'callback_settings':
        options['checkpoint_metadata'] = {'scf_tol': 1e-8}
    elif change == 'nuclear_model':
        mol.set_nuc_mod(0, 2.)
    elif change == 'cc_tolerance':
        from pyscfad.lno.ccsd import RCCSD
        monkeypatch.setattr(RCCSD, 'conv_tol', 1e-4)
    else:
        options['vvvv_direct'] = True
    from pyscfad.dlno_stc._restart import RestartMismatchError
    with pytest.raises(RestartMismatchError):
        module().kernel(mol, build_mf, resume=True, **options)
    assert counts['gradients'] == 24


@pytest.mark.parametrize('options,match', [
    ({'matrix_controls': {'mode': 'stochastic'}}, 'deterministic'),
    ({'baseline_controls': {'mode': 'stochastic'}}, 'deterministic'),
    ({'triples_controls': {'mode': 'stochastic'}}, 'deterministic'),
    ({'cc_solver': 'stc'}, 'deterministic'),
    ({'include_hf': False}, 'include_hf'),
    ({'mp2_aux_svd_tol': 1e-3}, 'compression'),
    ({'lis_aux_svd_tol': 1e-3}, 'compression'),
    ({'mp2_grid': ([1.], [1.])}, 'mp2_grid'),
])
def test_unsupported_adapter_options_fail_before_scf(adapter, options, match):
    mol, build_mf, build_static, counts = adapter
    with pytest.raises(ValueError, match=match):
        module().kernel(mol, build_mf, build_static=build_static, **options)
    assert counts['scf'] == counts['gradients'] == 0


def test_checkpoint_requires_explicit_callback_configuration(adapter, tmp_path):
    mol, build_mf, build_static, counts = adapter
    with pytest.raises(ValueError, match='checkpoint_metadata'):
        module().kernel(mol, build_mf, build_static=build_static, checkpoint_dir=tmp_path)
    assert counts['scf'] == 0


def test_hessian_requires_the_checked_cc_response_path(adapter):
    from pyscfad import config_update
    mol, build_mf, build_static, counts = adapter
    with config_update('pyscfad_dfccsd_custom_response', False):
        with pytest.raises(ValueError, match='dfccsd_custom_response'):
            module().kernel(mol, build_mf, build_static=build_static)
    assert counts['scf'] == 0


def test_selection_callback_inherits_correlation_fitting_basis(adapter):
    mol, build_mf, select, counts = adapter
    from pyscfad.dlno_stc._df_basis import selection_auxbasis

    def build_static(mf):
        assert selection_auxbasis(mf, None) == 'weigend'
        return select(mf)

    result = module().kernel(mol, build_mf, build_static=build_static,
                             correlation_auxbasis='weigend')
    np.testing.assert_allclose(result.hessian, 2*np.eye(6), atol=1e-12)


def test_unconverged_displaced_scf_is_not_checkpointed(adapter, monkeypatch, tmp_path):
    mol, build, select, counts = adapter
    reference = np.asarray(mol.atom_coords()).copy()

    def build_mf(current):
        mf = build(current)
        mf.converged = np.array_equal(current.atom_coords(), reference)
        return mf

    def gradient(current, builder, static, **options):
        builder(current)
        pytest.fail('unconverged displaced SCF was accepted')

    monkeypatch.setattr(ccsd, 'value_and_grad', gradient)
    with pytest.raises(RuntimeError, match='SCF did not converge'):
        module().kernel(mol, build_mf, build_static=select, checkpoint_dir=tmp_path,
                        checkpoint_metadata={'scf_tol': 1e-12})
    assert not (tmp_path / 'records' / 'gradients').exists()


def test_resume_accepts_equivalent_basis_storage_layout(adapter, tmp_path):
    """PySCF can place the same basis arrays at different environment offsets."""
    from pyscf.gto.mole import PTR_EXP, PTR_COEFF
    mol, build_mf, select, counts = adapter
    options = dict(build_static=select, checkpoint_dir=tmp_path,
                   checkpoint_metadata={'scf_tol': 1e-12})
    expected = module().kernel(mol, build_mf, **options)
    rebuilt = mol.copy()
    offset = len(rebuilt._env)
    rebuilt._env = np.concatenate((rebuilt._env, rebuilt._env))
    rebuilt._bas = rebuilt._bas.copy()
    rebuilt._bas[:, PTR_EXP] += offset
    rebuilt._bas[:, PTR_COEFF] += offset
    np.testing.assert_allclose(rebuilt.to_pyscf().intor('int1e_ovlp'),
                               mol.to_pyscf().intor('int1e_ovlp'))
    resumed = module().kernel(rebuilt, build_mf, resume=True, **options)
    np.testing.assert_array_equal(resumed.hessian, expected.hessian)
    assert counts['gradients'] == 24
