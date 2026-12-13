"""Keep only reliable, nearly tied Boys assignments during optimization."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto

from pyscfad import gto as ad_gto, scf
from pyscfad.dlno_stc import _selection


def _frame(delta, shift=0.):
    mol = gto.M(atom=[("He", (shift, 0, 0)), ("He", (shift + 3., 0, 0))],
                unit="Bohr", basis="sto-3g", verbose=0)
    s, u = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp"))
    angle = np.pi / 4 + delta
    c, t = np.cos(angle), np.sin(angle)
    coeff = (u / np.sqrt(s)) @ u.T @ np.array([[c, -t], [t, c]])
    return mol, coeff


def _groups(mol, coeff, reference=None):
    records = (np.array([1]), np.array([0]))
    groups = _selection._boys_atom_groups(mol, coeff, records, atom_reference=reference)
    return tuple(tuple(group) for group in groups)


@pytest.fixture
def reference():
    mol, coeff = _frame(-1e-6)
    return SimpleNamespace(target_reference_coords=mol.atom_coords(),
                           target_reference_coeff=coeff,
                           frag_lolist=(np.array([1]), np.array([0])),
                           physical_groups=((1,), (0,)), boys_grouping="atom",
                           fragments=(None, None))


def test_tied_orbitals_follow_original_atom_across_sign_and_permutation(reference):
    mol, current = _frame(1e-6, shift=.001)
    current = current[:, ::-1] * [-1, 1]
    before = current.copy()
    assert _groups(mol, current) == ((1,), (0,))
    assert _groups(mol, current, reference) == ((0,), (1,))
    np.testing.assert_array_equal(current, before)


@pytest.mark.parametrize("delta,shift", [(1e-3, 0.), (1e-6, 4.)])
def test_clear_population_or_poor_overlap_keeps_current_winner(reference, delta, shift):
    mol, current = _frame(delta, shift)
    assert _groups(mol, current, reference) == _groups(mol, current) == ((0,), (1,))


def test_mismatched_reference_is_rejected(reference):
    mol, current = _frame(1e-6)
    reference.target_reference_coeff = reference.target_reference_coeff[:, :1]
    with pytest.raises(ValueError, match="reference"):
        _groups(mol, current, reference)


def test_empty_first_fragment_does_not_shift_reference_atom_numbers(reference):
    mol = gto.M(atom="He -3 0 0; He 0 0 0; He 3 0 0", unit="Bohr",
                basis="sto-3g", verbose=0)
    s, u = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp"))
    left, right = ((u / np.sqrt(s)) @ u.T)[:, 1:].T
    c, t = np.cos(np.pi / 4 - 1e-6), np.sin(np.pi / 4 - 1e-6)
    reference.target_reference_coords = mol.atom_coords()
    reference.target_reference_coeff = np.column_stack((c*left + t*right, c*right - t*left))
    current = np.column_stack((t*left + c*right, t*right - c*left))
    assert _groups(mol, current) == ((0,), (1,))
    assert _groups(mol, current, reference) == ((1,), (0,))


def test_ethane_central_bond_uses_first_geometry_in_public_builder():
    # Move the two methyl H planes together along the C-C axis, reversing
    # the tiny asymmetry without changing the chemical identity of any LO.
    def ethane(dx):
        atoms = [("C", (-.77, 0, 0)), ("C", (.77, 0, 0))]
        for side in (-1, 1):
            for angle in np.arange(3) * (2*np.pi / 3):
                atoms.append(("H", (side*1.133 + dx, side*1.027*np.cos(angle),
                                    side*1.027*np.sin(angle))))
        mol = ad_gto.Mole(atom=atoms, basis="sto-3g", verbose=0)
        mol.build(trace_exp=False, trace_ctr_coeff=False)
        mf = scf.RHF(mol).density_fit()
        mf.conv_tol = 1e-12
        mf.kernel()
        assert mf.converged
        return mf

    options = dict(frozen=2, boys_grouping="atom_singleton", pair_energy_model="all",
                   lo_kwargs=dict(init_guess="atomic", conv_tol=1e-11))
    first = _selection.build_domain_selections(ethane(-1e-5), **options)
    mf = ethane(1e-5)
    raw = _selection.build_domain_selections(mf, **options)
    stable = _selection.build_domain_selections(
        mf, atom_reference=first, target_coeff=raw.target_reference_coeff, **options)
    # Three C-H orbitals remain on each carbon. Only the C-C orbital changes.
    assert sorted(map(len, first.physical_groups)) == [3, 4]
    assert tuple(map(len, raw.physical_groups)) != tuple(map(len, first.physical_groups))
    assert tuple(map(len, stable.physical_groups)) == tuple(map(len, first.physical_groups))
    np.testing.assert_array_equal(stable.target_reference_coeff, raw.target_reference_coeff)
