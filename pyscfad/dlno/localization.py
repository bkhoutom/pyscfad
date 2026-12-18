"""Boys localization, assignment of orbitals to atoms and reference alignment."""
from collections.abc import Mapping
from copy import deepcopy

import jax
import numpy
import scipy.linalg as scipy_linalg
from pyscfad import numpy as np
from pyscfad.lno import tools
from pyscfad.lo.boys import boys

from ._selection import (
    _grouping_indices, _host_array, _physical_groups, _validate_boys_target_groups,
)

_ATOM_POPULATION_TIE = 1e-5
_ATOM_MATCH_OVERLAP = 0.99


def _resolve_boys_options(lo_kwargs):
    if lo_kwargs is None:
        return {}
    if not isinstance(lo_kwargs, Mapping):
        raise TypeError("lo_kwargs must be a mapping or None")
    allowed = {"init_guess", "conv_tol", "conv_tol_grad", "max_cycle", "symmetry", "gmres_options",
               "max_saddle_escapes", "method", "lambda_"}
    unknown = set(lo_kwargs) - allowed
    if unknown:
        raise ValueError(f"unsupported boys localization options: {sorted(unknown)}")
    method = lo_kwargs.get('method', 'boys')
    if method not in ('boys', 'lambda_boys'):
        raise ValueError('localization method must be boys or lambda_boys')
    if 'lambda_' in lo_kwargs:
        if method != 'lambda_boys':
            raise ValueError('lambda_ requires method=lambda_boys')
        from pyscfad.lo.lambda_boys import _weight
        _weight(lo_kwargs['lambda_'])
    return deepcopy(dict(sorted(lo_kwargs.items())))


def _build_boys_targets(mol, occupied, lo_kwargs, *, fock=None):
    options = _resolve_boys_options(lo_kwargs)
    if options.pop('method', 'boys') == 'lambda_boys':
        from pyscfad.lo.lambda_boys import lambda_boys
        if fock is None:
            raise ValueError('lambda-Boys requires the current AO Fock')
        return lambda_boys(mol, occupied, fock, **options)
    return boys(mol, occupied, **options)


def _reference_atom_columns(mol, targets, atom_groups, reference):
    """Resolve near-ties against the first geometry, without rotating any LOs."""
    from pyscf import gto
    from scipy.optimize import linear_sum_assignment

    coeff = numpy.asarray(reference.target_reference_coeff)
    coords = numpy.asarray(reference.target_reference_coords)
    if (reference.boys_grouping not in ("atom", "atom_singleton")
            or coeff.shape != targets.shape or coords.shape != (mol.natm, 3)):
        raise ValueError("atom_reference requires matching atom-grouped Boys selections")

    pop = tools.lo_fragment_populations(mol, targets, atom_groups)
    owner = pop.argmax(axis=1)
    best = pop.max(axis=1)
    # Avoid a cross-geometry AO integral when no assignment can change.
    if numpy.any(((best[:, None] - pop) < _ATOM_POPULATION_TIE).sum(axis=1) > 1):
        current = mol.to_pyscf() if hasattr(mol, "to_pyscf") else mol
        initial = current.set_geom_(coords, unit="Bohr", inplace=False)
        cross = gto.intor_cross("int1e_ovlp", initial, current)
        overlap = numpy.abs(coeff.T @ cross @ targets)
        old, new = linear_sum_assignment(-overlap)

        # Saved groups index target records, which can be in a different order
        # from the Boys columns. Empty atom groups were omitted on disk.
        if len(reference.physical_groups) == len(atom_groups):
            previous = numpy.empty_like(owner)
            for atom, records in enumerate(_physical_groups(reference)):
                for record in records:
                    previous[reference.frag_lolist[record]] = atom
        else:
            initial_groups = tools.autofrag(initial, H2heavy=True)
            previous = tools.lo_fragment_populations(initial, coeff, initial_groups).argmax(axis=1)
        gap = best[new] - pop[new, previous[old]]
        keep = (overlap[old, new] > _ATOM_MATCH_OVERLAP) & (gap < _ATOM_POPULATION_TIE)
        owner[new[keep]] = previous[old[keep]]
    return [numpy.flatnonzero(owner == i) for i in range(len(atom_groups))]


def _boys_atom_groups(mol, targets, singleton_groups, *, atom_reference=None):
    """Assign active Boys columns by Löwdin population, returning record indices."""
    nocc = numpy.shape(targets)[1]
    singletons = _validate_boys_target_groups(singleton_groups, nocc)
    atom_groups = tools.autofrag(mol, H2heavy=True)
    if atom_reference is None:
        column_groups = tools.map_lo_to_frag(mol, targets, atom_groups, verbose=0)
    else:
        column_groups = _reference_atom_columns(mol, targets, atom_groups, atom_reference)
    columns = tuple(_grouping_indices(group, nocc, "Boys atom-group indices")
                    for group in column_groups if len(group))
    if sorted(column for group in columns for column in group) != list(range(nocc)):
        raise ValueError("Boys atom groups require a disjoint complete partition")
    column_to_record = {int(group[0]): record
                        for record, group in enumerate(singletons)}
    return tuple(numpy.asarray([column_to_record[column] for column in group],
                               dtype=numpy.int32) for group in columns)


@jax.custom_jvp
def _polar_rotation(matrix):
    """Orthogonal polar factor of a real, nonsingular square overlap.

    Its derivative uses sums of singular values. Differentiating the SVD
    vectors separately is undefined at the repeated singular values (all
    equal to one) encountered when replaying the reference geometry.
    """
    left, _, right = np.linalg.svd(matrix, full_matrices=False)
    return left @ right


@_polar_rotation.defjvp
def _polar_rotation_jvp(primals, tangents):
    matrix, = primals
    tangent, = tangents
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    rotated = left.T @ tangent @ right.T
    angular = (rotated - rotated.T) / (singular[:, None] + singular[None, :])
    return left @ right, left @ angular @ right


def _rebuild_boys_targets(mf, occupied, static, *, _stationary=False,
                          _require_stationary=False, fock=None):
    """Replay a saved Boys branch with the existing implicit-response wrapper.

    Differentiate the reference alignment, including the moving AO overlap.
    This removes arbitrary rotations of the canonical occupied input before
    the localization response, even when that response has gauge null modes.
    Only the saved reference and permutation/sign choices are concrete.
    """
    from pyscfad.gto import mole as ad_mole
    from .timings import response
    from scipy.optimize import linear_sum_assignment

    reference = static.target_reference_coeff
    if reference is None:
        raise ValueError("Boys static selections require a reference orbital frame")
    reference = numpy.asarray(reference)
    if reference.shape != occupied.shape:
        raise ValueError("Boys reference and current active occupied spaces differ")
    reference_mol = jax.tree_util.tree_map(jax.lax.stop_gradient, mf.mol).set_geom_(
        numpy.asarray(static.target_reference_coords), unit="Bohr", inplace=False
    )
    cross_overlap = ad_mole.intor_cross("int1e_ovlp", mf.mol, reference_mol)
    projection = occupied.T @ cross_overlap @ reference
    singular = scipy_linalg.svdvals(_host_array(jax.lax.stop_gradient(projection)))
    if singular.min() < 0.5:
        raise ValueError("Boys reference no longer spans the current occupied space; rebuild selections")
    options = dict(static.lo_kwargs or {})
    lambda_mode = options.get('method') == 'lambda_boys'
    if lambda_mode and fock is None:
        from .domain_orbitals import build_scf_data
        fock = build_scf_data(mf)[1]
    # Rebase the optimizer at the reference-aligned occupied frame. Solving
    # for the small remaining rotation avoids nearly singular exponential
    # coordinates for a large canonical-to-local rotation. The polar factor
    # must respond too: C Q(C.T S_cross C_ref) is invariant under C -> C R.
    # A stopped Q leaves an occupied-occupied cotangent that the SCF response
    # can amplify by inverse near-degenerate orbital-energy gaps.
    options["init_guess"] = numpy.eye(occupied.shape[1])
    # Selection already spent its saddle-escape budget. Replay must refine
    # that stationary branch, not start another search for a lower minimum
    # and invalidate the saved orbital labels/domains. The implicit Boys
    # response, stationarity test and orbital-match guard remain active.
    options["max_saddle_escapes"] = 0
    parent = 'dlno.domain.common_pullback'
    def localize(mol, coeff):
        if _stationary:
            from pyscfad.lo.boys import _boys_at_stationary_frame, BoysStationarityError
            try:
                if lambda_mode:
                    from pyscfad.lo.lambda_boys import at_stationary_frame
                    return at_stationary_frame(mol, coeff, fock, **{
                        key: options[key] for key in
                        ('lambda_', 'conv_tol', 'conv_tol_grad', 'symmetry', 'gmres_options') if key in options})
                return _boys_at_stationary_frame(mol, coeff, **{
                    key: options[key] for key in
                    ('conv_tol', 'conv_tol_grad', 'symmetry', 'gmres_options') if key in options})
            except BoysStationarityError:
                if _require_stationary:
                    raise
                # Only an uncertified root falls back to refinement. Keep
                # response-solver and gauge failures visible to the caller.
                pass
        return (_build_boys_targets(mol, coeff, options, fock=fock) if lambda_mode else
                _build_boys_targets(mol, coeff, options))

    localized = response(parent + '.boys_response_total', localize,
                         mf.mol, occupied @ _polar_rotation(projection))
    current_localized = _host_array(jax.lax.stop_gradient(localized))
    overlaps = reference.T @ _host_array(jax.lax.stop_gradient(cross_overlap)).T @ current_localized
    magnitude = numpy.abs(overlaps)
    rows, permutation = linear_sum_assignment(-magnitude)
    matched = magnitude[rows, permutation]
    alternatives = magnitude.copy()
    alternatives[rows, permutation] = -numpy.inf
    if (numpy.any(matched < 0.5)
            or numpy.any(matched - alternatives.max(axis=1) < 1e-6)):
        raise ValueError("ambiguous Boys orbital match; rebuild selections at this geometry")
    signs = numpy.where(overlaps[rows, permutation] < 0.0, -1.0, 1.0)
    return localized[:, permutation] * signs[None, :]
