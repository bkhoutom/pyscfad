"""Shared SCF checkpoints use the caller's storage and error types."""
import numpy as np
import pytest

from pyscfad.dlno import _checkpoint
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
    from types import SimpleNamespace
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
