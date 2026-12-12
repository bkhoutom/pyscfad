"""Convergence checks for DF-CCSD amplitudes and their analytic response."""

import copy

import jax
import numpy as np
import pytest

from pyscfad import config_update, gto, scf
from pyscfad.cc import dfccsd
from pyscfad.cc._convergence import strict_convergence


@pytest.fixture(scope='module')
def reference():
    mol = gto.Mole(atom='H 0 0 0; H 0 0 1.4; H 0 0 3.4; H 0 0 4.8',
                   basis='sto-3g', unit='Bohr', verbose=0)
    mol.build(trace_exp=False, trace_ctr_coeff=False)
    mf = scf.RHF(mol).density_fit()
    mf.conv_tol = 1e-13
    mf.kernel()
    return mf


def make_cc(reference):
    cc = dfccsd.RCCSD(reference)
    cc.native_cpu = True
    cc.incore_complete = True
    cc.conv_tol, cc.conv_tol_normt = 1e-12, 1e-10
    return cc, cc.ao2mo()


@pytest.mark.parametrize('native,custom_response', [(False, True), (True, True), (False, False)],
                         ids=['jax', 'native', 'legacy'])
def test_strict_forward_rejects_unconverged_amplitudes(reference, native, custom_response):
    with (config_update('pyscfad_dfccsd_native', native),
          config_update('pyscfad_dfccsd_custom_response', custom_response)):
        cc, eris = make_cc(reference)
        cc.max_cycle = 1
        with strict_convergence(), pytest.raises(RuntimeError, match='CCSD amplitudes did not converge'):
            cc.kernel(eris=eris)
        assert np.isfinite(cc.kernel(eris=eris)[0])
        assert not cc.converged


@pytest.mark.parametrize('native,compiled', [(False, False), (True, False), (True, True)],
                         ids=['jax', 'native', 'native-callback'])
def test_strict_response_rejects_unconverged_lambda(reference, native, compiled):
    with config_update('pyscfad_dfccsd_native', native):
        cc, eris = make_cc(reference)
        with strict_convergence():
            cc.kernel(eris=eris)
        assert cc.converged

        def energy(fock):
            current = copy.copy(eris)
            current.fock = fock
            _, correlation, t1, _ = dfccsd._dfccsd_kernel_custom(cc, current, cc.t1, cc.t2)
            return correlation + 0.1 * t1.sum()

        eager_response = jax.value_and_grad(energy)
        with strict_convergence():
            value, gradient = eager_response(eris.fock)
        assert np.isfinite(value)
        assert np.isfinite(gradient).all()

        # Restarting amplitudes from the converged solution permits a one-cycle
        # forward solve. The independently sourced lambda still needs more cycles.
        cc.conv_tol, cc.conv_tol_normt = 1e-8, 1e-6
        cc.max_cycle = 1
        response = jax.jit(eager_response) if compiled else eager_response
        with strict_convergence(), pytest.raises(RuntimeError, match='CCSD lambda response did not converge'):
            jax.block_until_ready(response(eris.fock))
