"""Capture reference labels before replaying sequential DLNO-CCSD(T)."""

import numpy as np
import pytest

from pyscfad import dlno_stc, gto, scf
from pyscfad.dlno_stc import ccsd
from pyscfad.dlno_stc.test.test_backend import native


@pytest.fixture(scope='module')
def reference():
    native()
    mol = gto.Mole(atom='O 0 0 0; H .1 -.75 .57; H 0 .8 .61', basis='sto-3g',
                   verbose=0, max_memory=3000)
    mol.build(trace_exp=False, trace_ctr_coeff=False)
    mf = scf.RHF(mol).density_fit(auxbasis='weigend')
    mf.conv_tol = 1e-12
    mf.kernel()
    return mf


@pytest.mark.parametrize('matrix_kind,merge_identical,ed_tolerance',
                         [('D', True, None), ('W', False, 1e-3)])
def test_materialize_reference_selections_for_replay(
        reference, matrix_kind, merge_identical, ed_tolerance, monkeypatch):
    domains = dlno_stc.build_domain_selections(
        reference, frozen=1, full_domain=True, boys_grouping='atom_singleton')
    lazy = ccsd.build_static_selections(
        reference, domains, thresh_occ=1e-3, thresh_vir=1e-4,
        matrix_kind=matrix_kind, sequential_virtual=True, triples_laplace_points=3)
    options = dict(merge_identical=merge_identical, mp2_aux_svd_tol=ed_tolerance)
    reference_energy, components = ccsd.kernel(
        reference, lazy, ccsd_t=True, return_components=True, **options)

    def forbid_cc_solve(*args, **kwargs):
        pytest.fail('Materializing selections must not solve CCSD or (T)')

    with monkeypatch.context() as capture:
        capture.setattr(ccsd, '_solve_fragment', forbid_cc_solve)
        materialized = ccsd.materialize_static_selections(reference, lazy, **options)

    assert domains.ed_selection_pending
    assert not materialized.mp2_static.ed_selection_pending
    assert all(fragment.strong_virtual is not None for fragment in materialized.mp2_static.fragments)
    assert materialized.selection_options is None
    assert len(materialized.fragments) == 4
    assert all(fragment is not None for fragment in materialized.fragments)
    assert all(len(frames) == 2 for frames in materialized.lis_static.smooth_frames)
    assert all(len(grid[0]) == 3 for grid in materialized.lis_static.triples_grid)
    for grid, expected in zip(materialized.mp2_grid, lazy.mp2_grid):
        np.testing.assert_array_equal(grid, expected)
    np.testing.assert_allclose(materialized.mp2_fragment_energies,
                               [fragment.matrix_energy_diagnostic for fragment in components.fragments],
                               rtol=0, atol=2e-12)
    assert ccsd.materialize_static_selections(reference, materialized, **options) is materialized

    def forbid_selection(*args, **kwargs):
        pytest.fail('Replaying reference selections must not select LIS ranks')

    monkeypatch.setattr(ccsd, '_select_fragment_lis', forbid_selection)
    np.testing.assert_allclose(ccsd.kernel(reference, materialized, ccsd_t=True, **options),
                               reference_energy, rtol=0, atol=2e-10)
