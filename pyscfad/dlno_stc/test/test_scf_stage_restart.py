"""Authenticate the preparation checkpoint before resuming final-grid SCF."""
import numpy as np
import pytest

from pyscf import gto, scf
from pyscfad.dlno_stc import _ccsd_restart_reference as reference
from pyscfad.dlno_stc import _restart as storage
from pyscfad.sgx import sgx_fit


def make_reference(*, geometry='O 0 0 0; H .1 -.75 .57; H 0 .8 .61',
                   basis='sto-3g', grid=1, screening='per_pair', grid_sequence=True, backend='sgx'):
    mol = gto.M(atom=geometry, basis=basis, verbose=0)
    mf = (sgx_fit(scf.RHF(mol), grid_level=grid, screening=screening, grid_sequence=grid_sequence)
          if backend == 'sgx' else scf.RHF(mol).density_fit())
    mf.conv_tol, mf.conv_tol_grad = 1e-9, 1e-6
    return mf


@pytest.mark.parametrize('change', ['geometry', 'basis', 'grid', 'screening', 'tolerance', 'factor', 'sequence'])
def test_coarse_scf_resume_rejects_changed_inputs(tmp_path, change):
    with reference.scf_stage_checkpoint(tmp_path, make_reference()):
        pass
    options = dict(
        geometry={'geometry': 'O 0 0 0; H .1 -.75 .58; H 0 .8 .61'},
        basis={'basis': '6-31g'}, grid={'grid': 2}, screening={'screening': 'static'},
        sequence={'grid_sequence': False},
    ).get(change, {})
    changed = make_reference(**options)
    if change == 'tolerance':
        changed.conv_tol *= .1
    if change == 'factor':
        changed._sgx_coarse_conv_factor *= 2
    with pytest.raises(storage.RestartMismatchError):
        with reference.scf_stage_checkpoint(tmp_path, changed, resume=True):
            pytest.fail('accepted incompatible coarse SCF preparation')


def test_unconverged_coarse_scf_is_not_saved(tmp_path):
    mf = make_reference()
    mf.max_cycle = 1
    with reference.scf_stage_checkpoint(tmp_path, mf):
        with pytest.raises(RuntimeError, match='coarse-grid SCF did not converge'):
            mf.kernel()
    assert not (tmp_path / '.scf-stages/records/scf-coarse-converged/state.h5').exists()


def test_single_grid_needs_no_coarse_checkpoint(tmp_path):
    mf = make_reference(grid=0)
    with reference.scf_stage_checkpoint(tmp_path, mf):
        mf.kernel()
        assert mf._scf_stage_checkpoint.load_record('scf-coarse-converged') is None
        assert mf._scf_stage_checkpoint.load_record('scf-fine-iterate') is not None


@pytest.mark.parametrize('options', [
    {}, {'grid_sequence': False}, {'grid': 0}, {'backend': 'df'}],
    ids=['two-stage', 'no-sequence', 'grid-zero', 'df'])
def test_fine_density_survives_interrupted_replacement(tmp_path, monkeypatch, options):
    class Interrupted(RuntimeError):
        pass

    def stop_after_iteration(envs):
        if options or envs['mf'].with_df.grids_level_f == 1:
            raise Interrupted('completed fine iteration')

    first = make_reference(**options)
    original_class = first.__class__
    first.callback = stop_after_iteration
    first_post = first.post_kernel
    with reference.scf_stage_checkpoint(tmp_path, first):
        with pytest.raises(Interrupted, match='completed fine iteration'):
            first.kernel()
        record = first._scf_stage_checkpoint.load_record('scf-fine-iterate')
        density = np.array(record.scalars['density'], copy=True)
    assert first.callback is stop_after_iteration
    assert first.post_kernel == first_post
    assert first.__class__ is original_class
    assert '_scf_stage_checkpoint' not in first.__dict__
    fine_path = tmp_path / '.scf-stages/records/scf-fine-iterate/state.h5'
    original_bytes = fine_path.read_bytes()

    def check_resumed_density(envs):
        if not options:
            assert envs['mf'].with_df.grids_level_f == 1, 'repeated coarse SCF'
        np.testing.assert_array_equal(envs['dm'], density)

    def interrupt_write(temporary, destination):
        if destination == fine_path:
            raise Interrupted('fine checkpoint replacement')

    second = make_reference(**options)
    second.pre_kernel = check_resumed_density
    monkeypatch.setattr(storage, '_POST_SAVE_TEST_HOOK', interrupt_write)
    with reference.scf_stage_checkpoint(tmp_path, second, resume=True):
        with pytest.raises(Interrupted, match='fine checkpoint replacement'):
            second.kernel()
    assert fine_path.read_bytes() == original_bytes

    monkeypatch.setattr(storage, '_POST_SAVE_TEST_HOOK', None)
    third = make_reference(**options)
    third.pre_kernel = check_resumed_density
    final_density = []
    third.post_kernel = lambda envs: final_density.append(np.array(envs['dm'], copy=True))
    with reference.scf_stage_checkpoint(tmp_path, third, resume=True):
        third.kernel()
        record = third._scf_stage_checkpoint.load_record('scf-fine-iterate')
    assert third.converged
    if options:
        assert not (tmp_path / '.scf-stages/records/scf-coarse-converged/state.h5').exists()
    assert record.scalars['final']
    np.testing.assert_array_equal(record.scalars['density'], final_density[0])
    np.testing.assert_allclose(record.scalars['density'], third.make_rdm1(), atol=1e-14, rtol=0)


@pytest.mark.parametrize('bad_density', ['shape', 'asymmetric', 'nonfinite'])
def test_invalid_fine_density_is_rejected_before_scf(tmp_path, bad_density):
    mf = make_reference()
    density = np.eye(mf.mol.nao)
    if bad_density == 'shape':
        density = density[:-1]
    elif bad_density == 'asymmetric':
        density[0, 1] = .1
    else:
        density[0, 0] = np.nan
    with reference.scf_stage_checkpoint(tmp_path, mf):
        mf._scf_stage_checkpoint.save_record('scf-fine-iterate',
            scalars=dict(schema=1, density=density))
    resumed = make_reference()
    with reference.scf_stage_checkpoint(tmp_path, resumed, resume=True):
        with pytest.raises(storage.RestartCorruptionError, match='invalid saved fine SCF density'):
            resumed.kernel()
