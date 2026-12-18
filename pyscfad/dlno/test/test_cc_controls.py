"""Deterministic CC controls, component accounting and restart contracts."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyscfad.dlno import _native_mp2, ccsd, numerical_hessian
from pyscfad.dlno._ccsd_checkpoint import restore_progress, save_progress
from pyscfad.dlno._checkpoint import RestartManager
from pyscfad.dlno._solver_inputs import host_inputs
from pyscfad.dlno.domain_orbitals import BoysEDFrame


@pytest.mark.parametrize('options', [
    {'cc_solver': 'stc'},
    {'ccsd_t': True, 'triples_controls': {'mode': 'stochastic', 'nsamples': 20}},
])
def test_unsupported_solvers_fail_before_reference(options):
    with pytest.raises(ValueError, match='deterministic'):
        ccsd.kernel(None, **options)
    with pytest.raises(ValueError, match='deterministic'):
        ccsd.value_and_grad(None, None, **options)


def test_default_cc_solver_and_lis_compression():
    assert ccsd._cc_solver_options('deterministic') == {}
    assert ccsd._cc_solver_options('deterministic', 1e-4) == {'lis_aux_svd_tol': 1e-4}
    with pytest.raises(ValueError):
        ccsd._cc_solver_options('deterministic', -1.)


@pytest.mark.parametrize('stage', ['baseline_controls', 'matrix_controls'])
def test_sampling_rejected_in_selection(stage):
    settings = dict(baseline_controls=None, matrix_controls=None)
    settings[stage] = {'mode': 'stochastic'}
    with pytest.raises(ValueError):
        ccsd._normalize_controls(**settings)


def test_restart_restores_projected_correction_and_host_gradients(tmp_path):
    fragment = ccsd.FragmentComponents(
        0, e_mp2_lis=-.1, e_ccsd=-.15, e_triples=-.01,
        matrix_energy_diagnostic=-.12, triples_method='deterministic')
    progress = dict(energy=-.2, baseline_energy=-.14, weak_energy=-.02,
                    mf_bar=np.eye(2), common_bar=np.ones(3))
    options = dict(method='dlno-ccsd', scientific_payload={'ccsd_t': True})
    writer = RestartManager(tmp_path, **options)
    try:
        save_progress(writer, progress, [fragment], 1, True, with_grad=True)
    finally:
        writer.close()

    state = dict(mf_bar=np.zeros((2, 2)), common_bar=np.zeros(3))
    reader = RestartManager(tmp_path, resume=True, **options)
    try:
        index, done, records = restore_progress(reader, state, with_grad=True)
    finally:
        reader.close()
    assert (index, done, records) == (1, True, [fragment])
    for key, value in progress.items():
        np.testing.assert_array_equal(state[key], value)
    components = ccsd.CCSDComponents(
        state['baseline_energy'], state['weak_energy'], tuple(records), 'W', 0.)
    assert components.e_corr == pytest.approx(state['energy'])
    assert components.e_ccsd_t == fragment.e_triples
    assert components.triples_standard_error == 0.


def test_hessian_requires_deterministic_total_energy():
    options = numerical_hessian._options({})
    assert options['ccsd_t'] and options['include_hf']
    assert options['cc_solver'] == 'deterministic'
    assert options['mp2_aux_svd_tol'] is options['lis_aux_svd_tol'] is None
    with pytest.raises(ValueError, match='deterministic'):
        numerical_hessian._options({'cc_solver': 'stc'})


@pytest.mark.skipif(not _native_mp2.available(), reason='requires native W matrices')
def test_two_fragment_response_uses_one_preparation_pullback(monkeypatch):
    """Differentiate native W and two model fragment corrections together."""
    factors = jnp.arange(24).reshape(4, 2, 3) / 100.
    group = SimpleNamespace(representative_index=0)
    static = SimpleNamespace(mp2_static=SimpleNamespace(), fragments=(True, True))
    pullbacks = []

    def inputs(mf, common):
        co, cv = jnp.atleast_2d(1. + mf, .7 + common)
        blocks = dict(foo=-jnp.diag(jnp.array([1., .8])),
                      fvv=jnp.diag(jnp.array([.1, .3, .5])),
                      B=factors * (1. + .05 * mf + .03 * common))
        return blocks, (co, cv)

    def prepare(state, *args, **kwargs):
        (blocks, coeff), reverse = jax.vjp(inputs, state['mf'], state['common'])
        frame = BoysEDFrame(*coeff, np.array([0]), np.array([0]), 0, (0,))

        def pullback(bars):
            pullbacks.append(True)
            return reverse(bars)

        return blocks, host_inputs(blocks), pullback, frame

    def correction(mf, common, static, index, matrices, group, *, frame, **options):
        assert options['vvvv_direct']
        mp2 = (index + 1) * jnp.sum(matrices['occupied']**2)
        cc = (1. + mf) * jnp.sum(matrices['virtual']**2)
        triples = .01 * common * jnp.sum(frame.occupied_coeff * frame.virtual_coeff)
        return (mp2, cc, triples), {}

    monkeypatch.setattr(ccsd.domain_mp2, '_prepare', prepare)
    monkeypatch.setattr(ccsd, '_group_cc_fragments', lambda *_: ((0, (0,)), (1, (1,))))
    monkeypatch.setattr(ccsd, '_solve_fragment', correction)

    def run(x, with_grad=False):
        state = dict(mf=jnp.asarray(x), common=jnp.asarray(-x / 2), energy=0.,
                     mf_bar=0., common_bar=0.)
        rows = ccsd._run_group(state, static, group, {}, {'threads': 1},
                               with_grad=with_grad, verbose_imp=0, ccsd_t=True,
                               vvvv_direct=True)
        assert [row.fragment_index for row in rows] == [0, 1]
        return state

    x, step = .2, 1e-5
    state = run(x, with_grad=True)
    expected = (run(x + step)['energy'] - run(x - step)['energy']) / (2 * step)
    assert len(pullbacks) == 1
    np.testing.assert_allclose(state['mf_bar'] - .5 * state['common_bar'],
                               expected, atol=2e-9, rtol=2e-7)


def test_deterministic_total_needs_only_energy_components():
    """Energy accounting and the compatibility error field need no sampling state."""
    reference = SimpleNamespace(e_tot=-2., verbose=0)
    state = dict(mf=reference, energy=-.25, baseline_energy=-.125, weak_energy=0.)
    static = SimpleNamespace(lis_static=SimpleNamespace(matrix_kind='D'))
    fragment = ccsd.FragmentComponents(
        0, e_mp2_lis=-.125, e_ccsd=-.25, e_triples=0., matrix_energy_diagnostic=-.125)
    total, parts = ccsd._finish(state, static, [fragment], with_grad=False,
                                include_hf=True, return_components=True)
    assert total == -2.25
    assert parts.e_corr == -.25
    assert parts.baseline_standard_error == parts.triples_standard_error == 0.
