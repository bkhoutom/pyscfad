"""Shared SCF checkpoints use the caller's storage and error types."""
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from pyscfad.dlno import _ccsd_checkpoint, _checkpoint
from pyscfad.scf._iteration_checkpoint import NativeSCFCheckpoint
from pyscfad.tools import _response_checkpoint as response
from pyscfad.tools.linear_solver import jax_gmres


@pytest.fixture
def manager(tmp_path):
    store = _checkpoint.RestartManager(tmp_path, method='dlno-test', scientific_payload={})
    try:
        yield store
    finally:
        store.close()


def test_bad_density_uses_active_checkpoint_error(manager):
    scf = NativeSCFCheckpoint()
    scf.mol = SimpleNamespace(nao=2)
    scf._scf_stage_checkpoint = manager
    manager.save_record('scf-fine-iterate', scalars=dict(schema=1, density=np.eye(1)))
    with pytest.raises(_checkpoint.RestartCorruptionError):
        scf._saved_density('scf-fine-iterate', 'single-stage')


def test_bad_lambda_uses_active_checkpoint_error(manager):
    checkpoint = response.LambdaCheckpoint(manager, jax_gmres)
    manager.save_record('scf-lambda-iterate', scalars={'schema': 1, 'lambda': np.ones(1)})
    with pytest.raises(_checkpoint.RestartCorruptionError):
        checkpoint.prepare(lambda x: x, np.ones(2), {})


def test_force_cache_validates_derivative_inputs(manager):
    inputs = np.arange(3.0)
    with response.scope(manager):
        first, hit = response.contraction('one', inputs, lambda: inputs**2)
        assert not hit
        saved, hit = response.contraction('one', inputs.copy(), lambda: None)
        assert hit
        np.testing.assert_array_equal(saved, first)
        changed, hit = response.contraction('one', inputs + 1, lambda: (inputs + 1)**2)
        assert not hit
        np.testing.assert_array_equal(changed, [1., 4., 9.])


def test_deterministic_progress_ignores_legacy_variance(tmp_path):
    options = dict(method='dlno-ccsd', scientific_payload={})
    energies = dict(energy=-.3, baseline_energy=-.2, weak_energy=-.01)
    with closing(_checkpoint.RestartManager(tmp_path, **options)) as writer:
        writer.save_record('cc-progress', scalars=dict(
            energies, next_group=2, weak_done=True, fragments=[], variance=.25))

    with closing(_checkpoint.RestartManager(tmp_path, resume=True, **options)) as reader:
        state = {}
        progress = _ccsd_checkpoint.restore_progress(reader, state, with_grad=False)
        assert progress == (2, True, [])
        assert state == energies
        _ccsd_checkpoint.save_progress(reader, state, [], 3, True, with_grad=False)
        assert reader.load_record('cc-progress').scalars['variance'] == 0.


def test_canonical_reference_uses_absolute_energy_and_exact_occupation_tolerances():
    saved = dict(mo_energy=np.array([-1., .5]), mo_occ=np.array([2., 0.]),
                 e_tot=-500.)
    mf = SimpleNamespace(**saved)
    mf.e_tot += 5e-9
    errors = _ccsd_checkpoint._canonical_errors(mf, saved)
    assert errors['e_tot'] == pytest.approx(5e-9, abs=1e-13)
    mf.e_tot += 1e-7
    with pytest.raises(_checkpoint.RestartMismatchError, match='e_tot'):
        _ccsd_checkpoint._canonical_errors(mf, saved)
    mf.e_tot = saved['e_tot']
    mf.mo_occ = np.array([2., 1e-12])
    with pytest.raises(_checkpoint.RestartMismatchError, match='mo_occ'):
        _ccsd_checkpoint._canonical_errors(mf, saved)
