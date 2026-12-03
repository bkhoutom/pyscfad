"""Benchmark output reuse must not mix different density selections."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from pyscfad.dlno_stc import BoysDomainThresholds


@pytest.mark.parametrize('saved, requested', [(None, 'D'), ('W', 'D'), ('D', 'W')])
def test_benchmark_rejects_output_from_other_density_before_scf(tmp_path, saved, requested):
    if not hasattr(os, 'sched_getaffinity'):
        pytest.skip('benchmark requires Linux CPU affinity')
    cpu = min(os.sched_getaffinity(0))
    settings = dict(domain_thresholds=asdict(BoysDomainThresholds()),
                    scf_jk='df', lis_eigenspace='domain', lis_space='domain',
                    triples_variance_allocation='occupied_count', smooth_frame_mode='full',
                    cc_conv_tol=1e-7, cc_conv_tol_normt=1e-5,
                    scf_jk_workspace_memory_mb=4000., lno_thresh_occ=1e-4,
                    lno_thresh_vir=1e-5, triples_mode='smooth', full_domain=True,
                    cpu_affinity=[cpu], threads=1)
    if saved is not None:
        settings['matrix_kind'] = saved
    path = tmp_path / 'settings.json'
    original = json.dumps(settings)
    path.write_text(original)
    repo = Path(__file__).resolve().parents[3]
    result = subprocess.run([
        sys.executable, str(repo / 'examples/dlno_stc/benchmark_lno_w_triples.py'),
        '--threads', '1', '--scf-jk', 'df', '--xyz-file', str(tmp_path / 'unused.xyz'),
        '--basis', 'sto-3g', '--frozen', '4', '--boys-grouping', 'system',
        '--output-dir', str(tmp_path), '--matrix-kind', requested,
    ], cwd=repo, env=dict(os.environ, PYSCFAD_BENCHMARK_CPU_LIST=str(cpu)),
        capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert 'matrix_kind differs' in result.stderr
    assert path.read_text() == original


@pytest.mark.parametrize('backend,resume_fine', [
    ('df', False), ('df-ooc', False), ('sgx', False), ('sgx', True),
    ('sgx-single', True), ('sgx-zero', True), ('df', True), ('df-ooc', True)])
def test_fresh_benchmark_reuses_native_scf_with_orbital_response(
        tmp_path, monkeypatch, backend, resume_fine):
    """Exercise the actual fresh builder and compare against its former warm solve."""
    import importlib.util
    import jax
    import jax.numpy as jnp
    import numpy as np
    from contextlib import nullcontext
    from pyscf import scf as native_scf
    from pyscfad import config_update, scf
    from pyscfad.dlno_stc import ccsd, driver
    from pyscfad.dlno_stc import _ccsd_restart_reference as reference
    from pyscfad.dlno_stc import _restart as storage
    from pyscfad.lno.ccsd import RCCSD
    from pyscfad.tools.linear_solver import eager_gmres

    native_rhf = native_scf.RHF
    is_sgx = backend.startswith('sgx')
    grid_level = 0 if backend == 'sgx-zero' else 1
    grid_sequence = backend != 'sgx-single'
    two_stage = is_sgx and grid_sequence and grid_level > 0
    finished_references = []
    coarse_runs = []
    fine_starts = []
    resume_density = []
    interruption = {'stage': 'coarse' if resume_fine else None}

    class Interrupted(RuntimeError):
        pass

    def tracked_reference(*args, **kwargs):
        mf = native_rhf(*args, **kwargs)
        native_fock, native_post = mf.get_fock, mf.post_kernel

        def require_existing_potential(h1e=None, s1e=None, vhf=None, *args, **kwargs):
            assert vhf is not None, 'reference rebuilt J/K instead of retaining its final Fock'
            return native_fock(h1e, s1e, vhf, *args, **kwargs)

        def record_finished_reference(envs):
            native_post(envs)
            finished_references.append({name: np.array(envs[name], copy=True)
                                        for name in ('fock', 'e_tot', 'mo_energy')})

        def check_grid(envs):
            if two_stage and envs['mf'].with_df.grids_level_f == 0:
                assert not coarse_runs, 'resume repeated the completed coarse SCF'
                coarse_runs.append(True)
            else:
                fine_starts.append(np.array(envs['dm'], copy=True))
                if resume_density:
                    np.testing.assert_array_equal(envs['dm'], resume_density[-1])

        def interrupt_fine(envs):
            if (interruption['stage'] == 'fine'
                    and (not two_stage or envs['mf'].with_df.grids_level_f == grid_level)):
                raise Interrupted('fine SCF iteration')

        mf.get_fock = require_existing_potential
        mf.post_kernel = record_finished_reference
        mf.pre_kernel = check_grid
        mf.callback = interrupt_fine
        return mf

    monkeypatch.setattr(native_scf, 'RHF', tracked_reference)

    examples = Path(__file__).resolve().parents[3] / 'examples/dlno_stc'
    monkeypatch.syspath_prepend(str(examples))
    for name in ('PYSCFAD_DLNO_RESOURCE_PROFILE', 'PYSCFAD_LNO_SHARED_LOCAL_DF_CACHE_MODE'):
        monkeypatch.setenv(name, os.environ.get(name, ''))
    for name in ('conv_tol', 'conv_tol_normt', 'max_cycle'):
        monkeypatch.setattr(RCCSD, name, getattr(RCCSD, name))
    spec = importlib.util.spec_from_file_location('fresh_benchmark_test',
                                                 examples / 'benchmark_lno_w_triples.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'configure_cpu_workload', lambda threads: [0])
    xyz = tmp_path / 'water.xyz'
    xyz.write_text('3\nwater\nO 0 0 0\nH .1 -.75 .57\nH 0 .8 .61\n')
    output, checkpoint = tmp_path / 'output', tmp_path / 'checkpoint'
    monkeypatch.setattr(sys, 'argv', ['benchmark', '--threads', '1', '--basis', 'sto-3g',
        '--xyz-file', str(xyz), '--frozen', '1', '--boys-grouping', 'atom', '--verbose', '0',
        '--output-dir', str(output), '--checkpoint-dir', str(checkpoint),
        '--scf-jk', 'dfj-sgx' if is_sgx else 'df',
        '--sgx-grid-level', str(grid_level), '--df-storage', 'outcore' if backend == 'df-ooc' else 'incore'])
    if not grid_sequence:
        monkeypatch.setattr(sys, 'argv', sys.argv + ['--no-sgx-grid-sequence'])

    class ReachedFragments(Exception):
        pass

    def objective(mf, data):
        overlap, fock = data
        seed = jnp.asarray(np.random.default_rng(13).normal(size=fock.shape))
        # Orbital-dependent terms expose lost response that HF energy alone hides.
        # Squared coefficients make the comparison independent of orbital signs.
        return (mf.e_tot + .002*jnp.sum(mf.mo_coeff**2 * seed)
                + .003*jnp.sum(mf.mo_energy**2) + .004*jnp.sum(fock*seed)
                + .001*jnp.sum(overlap*seed))

    def evaluate(mol, build):
        mf, pull = driver._initialize_scf(mol, build, combine_df=True, share_scf_data=True)
        value, bars = jax.value_and_grad(objective, argnums=(0, 1))(mf, pull.scf_data)
        with driver._global_df_response({'mf': mf}):
            grad, = pull(*bars)
            jax.block_until_ready(grad)
        return mf, value, grad.coords

    def check_before_fragments(mol, build, **kwargs):
        def forbidden(*args, **kwargs):
            raise AssertionError('fresh benchmark repeated SCF or forward Fock construction')

        with monkeypatch.context() as guard:
            from pyscf.scf import hf as native_hf
            guard.setattr(native_hf, 'kernel', forbidden)
            guard.setattr(scf.hf, 'kernel', forbidden)
            guard.setattr(scf.hf, '_scf', forbidden)
            guard.setattr(scf.hf.SCF, 'get_fock', forbidden)
            guard.setattr(scf.hf.RHF, 'get_veff', forbidden)
            coarse_calls = []
            if is_sgx:
                from pyscfad.sgx import _grid_sequence
                coarse_lambda = _grid_sequence.converge_coarse_lambda

                def tracked_coarse_lambda(*args, **kwargs):
                    coarse_calls.append(True)
                    return coarse_lambda(*args, **kwargs)

                guard.setattr(_grid_sequence, 'converge_coarse_lambda', tracked_coarse_lambda)
            actual, value, gradient = evaluate(mol, build)
            if two_stage:
                assert coarse_calls, 'reference reuse lost the coarse-grid lambda warm start'
            else:
                assert not coarse_calls, 'single-stage run entered coarse lambda'
        saved = reference.load_scf_reference(checkpoint, mol)
        np.testing.assert_array_equal(actual.mo_energy, saved['canonical']['mo_energy'])
        np.testing.assert_array_equal(saved['fock'], finished_references[-1]['fock'])
        for name in ('e_tot', 'mo_energy'):
            np.testing.assert_array_equal(getattr(actual, name), finished_references[-1][name])

        def warm(current):
            mf = scf.RHF(current).density_fit()
            if is_sgx:
                from pyscfad.sgx import sgx_fit
                mf = sgx_fit(mf, grid_level=grid_level, grid_sequence=grid_sequence)
                mf._sgx_backend.skip_coarse_scf = True
            elif backend == 'df-ooc':
                mf.with_df.incore = False
                mf.with_df.attach_outcore_cderi(str(output / 'scf_cderi.h5'))
            mf.conv_tol, mf.conv_tol_grad, mf.chkfile = 1e-9, 1e-6, None
            with eager_gmres() if backend == 'df-ooc' else nullcontext():
                mf.kernel(dm0=np.asarray(actual.make_rdm1()))
            return mf

        _, expected, expected_grad = evaluate(mol, warm)
        np.testing.assert_allclose(value, expected, atol=2e-8, rtol=0)
        np.testing.assert_allclose(gradient, expected_grad, atol=2e-7, rtol=0)
        assert not kwargs['resume']
        raise ReachedFragments

    monkeypatch.setattr(ccsd, 'value_and_grad', check_before_fragments)
    with (config_update('pyscfad_moleintor_opt', True),
          config_update('pyscfad_scf_df_precond', False)):
        coarse_file = checkpoint / '.scf-stages/records/scf-coarse-converged/state.h5'
        if resume_fine and two_stage:
            def stop_after_coarse(stage, key, path):
                if stage == 'scf-coarse-converged':
                    raise Interrupted('coarse checkpoint committed')

            monkeypatch.setattr(storage, '_CHECKPOINT_EVENT_HOOK', stop_after_coarse)
            with pytest.raises(Interrupted, match='coarse checkpoint'):
                module.main()
            original_bytes = coarse_file.read_bytes()
            assert not (checkpoint / '.scf-reference.h5').exists()
            monkeypatch.setattr(storage, '_CHECKPOINT_EVENT_HOOK', None)
            monkeypatch.setattr(sys, 'argv', sys.argv + ['--resume'])
        if resume_fine:
            interruption['stage'] = 'fine'
            with pytest.raises(Interrupted, match='fine SCF iteration'):
                module.main()
            if two_stage:
                assert coarse_file.read_bytes() == original_bytes
            else:
                assert not coarse_file.exists()
                monkeypatch.setattr(sys, 'argv', sys.argv + ['--resume'])
            fine_file = checkpoint / '.scf-stages/records/scf-fine-iterate/state.h5'
            handle, payload, reader = storage._read_hdf5(fine_file)
            try:
                saved_fine = storage._decode_value(payload['scalars'], reader)
            finally:
                handle.close()
            assert saved_fine['cycle'] == 1
            assert not saved_fine['final']
            # Ensure the next run uses the new fine density, not the earlier
            # coarse seed that happened to start this iteration.
            assert not np.allclose(saved_fine['density'], fine_starts[-1], atol=1e-9, rtol=0)
            resume_density.append(saved_fine['density'])
            interruption['stage'] = None
        with pytest.raises(ReachedFragments):
            module.main()
        if resume_fine and two_stage:
            assert len(coarse_runs) == 1
            assert coarse_file.read_bytes() == original_bytes
