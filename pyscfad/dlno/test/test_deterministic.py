"""A standalone deterministic calculation must work without the STC package."""
import os
from pathlib import Path
import subprocess
import sys


def test_without_stochastic_providers(tmp_path):
    # A fresh interpreter is required even when other tests have already loaded STC.
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    run = subprocess.run([sys.executable, '-m', 'pyscfad.dlno.test.test_deterministic',
                          str(tmp_path)], env=env, capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stdout + run.stderr


def _check_calculation(directory):
    import numpy as np
    from pyscfad import config_update, dlno, gto, scf
    from pyscfad.dlno import ccsd
    from pyscfad.dlno._checkpoint import RestartMismatchError
    from pyscfad.cc._convergence import strict_convergence

    mol = gto.Mole(atom='H 0 0 0; H 0 0 .75; H 0 0 6; H 0 0 6.75',
                   basis='sto-3g', max_memory=4000, verbose=0)
    mol.build(trace_exp=False, trace_ctr_coeff=False)

    def build_mf(current):
        mf = scf.RHF(current).density_fit()
        mf.conv_tol, mf.conv_tol_grad, mf.chkfile = 1e-12, 1e-10, None
        mf.kernel()
        assert mf.converged
        return mf

    def check_result(forward, energy, gradient, reference, outer, inner):
        # Pre-extraction H4 totals and the two independent z derivatives.
        expected = np.zeros((4, 3))
        expected[:, 2] = [-outer, inner, -inner, outer]
        np.testing.assert_allclose(energy, forward, rtol=0, atol=2e-9)
        np.testing.assert_allclose(energy, reference, rtol=0, atol=1e-8)
        np.testing.assert_allclose(gradient.coords, expected, rtol=0, atol=1e-8)

    with config_update('pyscfad_scf_implicit_diff', True), strict_convergence():
        mf = build_mf(mol)
        domains = dlno.build_domain_selections(mf, frozen=0)
        assert not np.all(domains.strong_mask)
        energy = mf.e_tot + dlno.kernel(mf, frozen=0, controls={})
        mp2, grad = dlno.value_and_grad(mol, build_mf, frozen=0, controls={}, include_hf=True)
        check_result(energy, mp2, grad, -2.259073219614, .024068477582, .024068337861)

        orbital = dlno.build_domain_selections(mf, frozen=0, full_domain=True)
        cases = [
            ('D', domains, -2.274287171160, .013037267271, .013037011521),
            ('V', domains, -2.274287231604, .013037232108, .013036945192),
            ('W', domains, -2.274287171157, .013037267271, .013037011522),
            ('W', orbital, -2.274287169016, .013037393591, .013037156016),
        ]
        for matrix, selection, total, outer, inner in cases:
            plan = ccsd.build_static_selections(
                mf, selection, thresh_occ=1e-4, thresh_vir=1e-5, matrix_kind=matrix,
                baseline_kind='global' if matrix == 'V' else 'domain',
                sequential_virtual=matrix != 'V' and selection is domains)
            triples = matrix == 'W' and selection is domains
            if triples:
                plan = ccsd.materialize_static_selections(mf, plan)
            options = dict(ccsd_t=triples, include_hf=True)
            forward = ccsd.kernel(mf, plan, **options)
            if triples:
                options['checkpoint_dir'] = directory
            e, g = ccsd.value_and_grad(mol, build_mf, plan, **options)
            check_result(forward, e, g, total, outer, inner)
            if triples:
                e2, g2 = ccsd.value_and_grad(mol, build_mf, plan, resume=True, **options)
                np.testing.assert_allclose(e, e2, rtol=0, atol=2e-9)
                np.testing.assert_allclose(g.coords, g2.coords, rtol=0, atol=1e-9)
                ccsd.load_static_selections(
                    directory, mol, domain_options={'preset': 'Normal'},
                    selection_options={'triples_laplace_points': 4, 'lno_thresh_occ': 1e-4,
                                       'lno_thresh_vir': 1e-5})
                with np.testing.assert_raises(RestartMismatchError):
                    ccsd.load_static_selections(directory, mol, domain_options={'preset': 'Tight'})
                with np.testing.assert_raises(RestartMismatchError):
                    ccsd.load_static_selections(directory, mol, selection_options={'lno_thresh_occ': 0})
                with np.testing.assert_raises(RestartMismatchError):
                    ccsd.load_static_selections(directory, mol,
                                                selection_options={'triples_laplace_points': 5})

        def select(reference):
            domains = dlno.build_domain_selections(reference, frozen=0)
            plan = ccsd.build_static_selections(reference, domains)
            return ccsd.materialize_static_selections(reference, plan)

        # The callback must receive the run cutoff again when rebuilding a
        # fixed selection for restart, even if the caller omits it on resume.
        options = dict(build_static=select, checkpoint_dir=directory / 'callback')
        e, g = ccsd.value_and_grad(mol, build_mf, mp2_aux_svd_tol=None, **options)
        e2, g2 = ccsd.value_and_grad(mol, build_mf, resume=True, **options)
        np.testing.assert_allclose(e, e2, rtol=0, atol=2e-9)
        np.testing.assert_allclose(g.coords, g2.coords, rtol=0, atol=1e-9)


if __name__ == '__main__':
    class RejectStochastic:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split('.')[0] in ('stc_cc', 'stc_cc_jax') or any(
                    name in fullname.split('.') for name in ('dlno_stc', '_stc_mp2')):
                raise AssertionError(f'Unexpected dependency on {fullname}')

    sys.meta_path.insert(0, RejectStochastic())
    _check_calculation(Path(sys.argv[1]))
    assert 'pyscfad.dlno_stc' not in sys.modules
