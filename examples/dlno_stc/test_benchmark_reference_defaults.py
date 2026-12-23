"""Fresh benchmark runs attach derivatives without a second SCF solve."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from pyscfad import config, config_update, scf
from pyscfad.dlno_stc import ccsd, driver
from pyscfad.lno.ccsd import RCCSD


@pytest.mark.parametrize('checkpoint', [False, True])
def test_fresh_cli_reuses_reference_with_default_scf_config(tmp_path, monkeypatch, checkpoint):
    examples = Path(__file__).resolve().parent
    monkeypatch.delenv('LNO_BENCHMARK_SOURCE_ROOT', raising=False)
    monkeypatch.syspath_prepend(str(examples))
    spec = importlib.util.spec_from_file_location('fresh_reference_benchmark', examples/'benchmark_lno_w_triples.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'configure_cpu_workload', lambda threads: [0])
    monkeypatch.setattr(module, 'check_worker_affinity', lambda cpus: dict(runtime_threads=1))
    for name in ('conv_tol', 'conv_tol_normt', 'max_cycle'):
        monkeypatch.setattr(RCCSD, name, getattr(RCCSD, name))
    xyz = tmp_path/'water.xyz'
    xyz.write_text('3\nwater\nO 0 0 0\nH .1 -.75 .57\nH 0 .8 .61\n')
    argv = ['benchmark', '--threads','1','--basis','sto-3g','--xyz-file',str(xyz),
            '--frozen','1','--boys-grouping','atom','--output-dir',str(tmp_path/'output'),
            '--scf-jk','df']
    if checkpoint:
        argv += ['--checkpoint-dir',str(tmp_path/'checkpoint')]
    monkeypatch.setattr(sys, 'argv', argv)

    def forbidden(*args, **kwargs):
        raise AssertionError('fresh benchmark repeated SCF in the differentiable stage')

    class ReachedCorrelation(Exception):
        pass

    def stop_after_response_setup(mol, build, **kwargs):
        assert config.scf_implicit_diff and not config.scf_first_order_custom
        mf, pull = driver._initialize_scf(mol, build, share_scf_data=True)
        assert mf.converged and np.isfinite(mf.e_tot)
        assert pull.scf_data is not None
        if checkpoint:
            assert (tmp_path/'checkpoint/.scf-reference.h5').is_file()
            assert (tmp_path/'checkpoint/.scf-stages/records/scf-fine-iterate/state.h5').is_file()
        raise ReachedCorrelation

    monkeypatch.setattr(scf.hf, 'kernel', forbidden)
    monkeypatch.setattr(scf.hf, '_scf', forbidden)
    monkeypatch.setattr(ccsd, 'value_and_grad', stop_after_response_setup)
    with (config_update('pyscfad_scf_implicit_diff', False),
          config_update('pyscfad_scf_first_order_custom', True),
          config_update('pyscfad_moleintor_opt', False),
          config_update('pyscfad_scf_df_precond', False)):
        with pytest.raises(ReachedCorrelation):
            module.main()
