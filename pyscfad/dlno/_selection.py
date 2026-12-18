"""Boys localization, pair screening and extended-domain selection.

BP hierarchy and PAO rank bookkeeping are copied from dlno/domain.py and
dlno/_selection.py. Only concrete labels live here; no occupied weights do.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
import numbers

import jax
import numpy
import scipy.linalg as scipy_linalg
from pyscf.mp.mp2 import _mo_splitter
from pyscf.dft.rks import KohnShamDFT
from pyscfad.mp import dfmp2
from pyscfad.lib._compilation_cache import configure_compilation_cache
from pyscfad.lib._threading import blas_threads, dense_blas_scope
from pyscfad.lno import tools
from pyscfad.lo.boys import boys
from pyscfad.scf.hf import RHF
from pyscfad.tools import resource_profile

_PAO_ORTH_THRESHOLD = 1e-6
_ATOM_POPULATION_TIE = 1e-5
_ATOM_MATCH_OVERLAP = 0.99


@dataclass(frozen=True)
class BoysDomainThresholds:
    """Boys BP/PAO, local ED rank, and pair-screen cutoffs.

    ``pao_norm`` is the strict lower cutoff on a parent PAO's squared S norm.
    ED completeness uses squared individual projected norms with the fixed
    1e-4 margin: ``max(0, ed_pao - 1e-4)``. ``ed_pao_rank`` is the final
    normalized local Gram cutoff, independent of occupied ``metric_rank``.
    """

    bp_occ: float = 0.985
    bp_primary: float = 0.999
    bp_ed: float = 0.9998
    bp_pao: float = 0.98
    pao_norm: float = 1e-4
    domain_pao: float = 1e-4
    ed_pao: float = 0.995
    metric_rank: float = 1e-10
    pair_energy: float = 5e-6
    near_pair_distance: float = 3.5
    multipole_order: int = 4
    ed_pao_rank: float = 1e-6

    def __post_init__(self):
        values = (self.bp_occ, self.bp_primary, self.bp_ed, self.bp_pao,
                  self.pao_norm, self.domain_pao, self.ed_pao, self.ed_pao_rank, self.metric_rank,
                  self.pair_energy, self.near_pair_distance)
        if not numpy.isfinite(values).all():
            raise ValueError("Boys thresholds must be finite")
        if not 0 <= self.bp_occ <= self.bp_primary <= self.bp_ed <= 1:
            raise ValueError("occupied BP thresholds require 0 <= bp_occ <= bp_primary <= bp_ed <= 1")
        if not 0 <= self.bp_pao <= 1 or not 0 <= self.ed_pao <= 1:
            raise ValueError("BP/ED PAO completeness cutoffs must lie between zero and one")
        if min(self.pao_norm, self.domain_pao, self.metric_rank,
               self.pair_energy, self.near_pair_distance) < 0:
            raise ValueError("domain and pair cutoffs must be non-negative")
        if self.multipole_order not in (2, 3, 4):
            raise ValueError("multipole_order must be 2, 3, or 4")
        if self.ed_pao_rank <= 0:
            raise ValueError("ED PAO rank cutoff must be positive")


@dataclass(frozen=True)
class FixedPAOSubspaceSelection:
    parent_columns: numpy.ndarray
    support_ao_indices: numpy.ndarray
    canonical_keep: numpy.ndarray
    overlap_keep: numpy.ndarray
    completeness_keep: numpy.ndarray
    metric_keep: numpy.ndarray


@dataclass(frozen=True)
class EDLocalPAOSelection:
    """Individual parent PAOs and the retained local Gram eigenvalue indices.

    ``completeness_keep`` indexes ``parent_columns``. ``metric_keep`` indexes
    the Gram spectrum after ED projection and individual normalization.
    Occupied removal is deferred to the LIS. No global canonical or support
    eigenspace is selected.
    """

    parent_columns: numpy.ndarray
    support_ao_indices: numpy.ndarray
    completeness_keep: numpy.ndarray
    metric_keep: numpy.ndarray


@dataclass(frozen=True)
class FragmentDomainSelection:
    fragment_index: int
    iao_indices: numpy.ndarray
    fragment_atoms: numpy.ndarray | None
    strong_fragments: numpy.ndarray
    extended_atoms: numpy.ndarray
    extended_ao_indices: numpy.ndarray
    pao_center_atoms: numpy.ndarray
    strong_occ_metric_keep: numpy.ndarray
    strong_virtual: EDLocalPAOSelection | FixedPAOSubspaceSelection | None
    primary_atoms: numpy.ndarray
    primary_ao_indices: numpy.ndarray
    primary_bp_atoms: numpy.ndarray
    weak_occ_norm_keep: numpy.ndarray
    weak_occ_span_metric_keep: numpy.ndarray
    weak_virtual: FixedPAOSubspaceSelection | None
    target_index: int
    virtual_anchor_columns: tuple[int, ...] | None = None

    @property
    def has_weak_screen(self):
        return self.weak_virtual is not None


@dataclass(frozen=True)
class DomainSelections:
    frozen: object
    thresholds: BoysDomainThresholds
    active_occ_indices: numpy.ndarray
    active_vir_indices: numpy.ndarray
    pao_projected_out_indices: numpy.ndarray
    pao_parent_ao_indices: numpy.ndarray
    ao2pao_map: numpy.ndarray
    frag_lolist: tuple[numpy.ndarray, ...]
    frag_atmlist: tuple[numpy.ndarray | None, ...]
    strong_mask: numpy.ndarray  # directed target-to-domain membership after grouping
    fragments: tuple[FragmentDomainSelection, ...]
    lo_type: str = "boys"
    lo_kwargs: dict | None = None
    target_reference_coeff: object = None
    target_reference_coords: object = None
    compact_bp_domain: tuple[numpy.ndarray, ...] = ()
    primary_bp_domain: tuple[numpy.ndarray, ...] = ()
    tight_bp_domain: tuple[numpy.ndarray, ...] = ()
    pao_bp_domain: tuple[numpy.ndarray, ...] = ()
    primary_domain: tuple[numpy.ndarray, ...] = ()
    pair_energy_model: str = "multipole"
    pair_energy: object = None
    weak_pair_energy: object = None
    forced_strong_mask: object = None
    boys_grouping: str = "singleton"
    physical_groups: tuple[tuple[int, ...], ...] = ()  # domain-building partition; see _cc_groups
    correlation_basis_identity: str | None = None
    domain_convention: str = "individual-partners-pair4-pcd-aux-pao-norm2-v3"
    ed_selection_pending: bool = False
    ao_atom_slices: object = None
    mp2_grid: tuple | None = None
    mp2_grid_diagnostics: dict | None = None
    domain_link: bool = False

    def __post_init__(self):
        # Synthetic new selections retain the historical singleton default.
        # Pickle loading bypasses this hook; CC selections validate their schema.
        if not self.physical_groups and self.boys_grouping == "singleton":
            object.__setattr__(self, "physical_groups",
                               tuple((i,) for i in range(len(self.fragments))))


def _normalize_boys_grouping(grouping):
    """Use one name for the full-system partition, including old checkpoints."""
    if grouping == 'molecule':
        return 'system'
    if grouping not in ('singleton', 'atom', 'atom_singleton', 'system'):
        raise ValueError("boys_grouping must be 'singleton', 'atom', 'atom_singleton' or 'system'")
    return grouping


def _physical_groups(static):
    """Return the saved physical partition in orbital-record coordinates."""
    if isinstance(static, DomainSelections) and not {'boys_grouping', 'physical_groups'} <= vars(static).keys():
        raise ValueError("incompatible domain selections; rebuild domains to save physical fragment grouping")
    if isinstance(static, DomainSelections) and vars(static).get('domain_convention') != 'individual-partners-pair4-pcd-aux-pao-norm2-v3':
        raise ValueError("incompatible domain convention; rebuild domain selections")
    groups = getattr(static, "physical_groups", ())
    mode = _normalize_boys_grouping(getattr(static, "boys_grouping", "singleton"))
    if not groups and mode == "singleton":
        groups = tuple((i,) for i in range(len(static.fragments)))
    normalized = tuple(_grouping_indices(group, len(static.fragments),
                                         "physical fragment membership") for group in groups)
    if (any(not group for group in normalized)
            or sorted(i for group in normalized for i in group) != list(range(len(static.fragments)))
            or (mode == "singleton" and any(len(group) != 1 for group in normalized))):
        raise ValueError("physical fragment membership must partition orbital records exactly once")
    if mode == "system" and normalized != (tuple(range(len(static.fragments))),):
        raise ValueError("system physical fragment membership must contain every orbital record in one complete group")
    return normalized


def _cc_groups(static):
    """CC/LIS targets, independently of the saved domain-building partition."""
    groups = _physical_groups(static)
    if getattr(static, 'boys_grouping', None) == 'atom_singleton':
        return tuple((i,) for i in range(len(static.fragments)))
    return groups


@dataclass(frozen=True)
class DomainGroup:
    """One saved preparation and its distinct local selected-target slots."""

    fragment_indices: tuple[int, ...]
    representative_index: int
    target_indices: tuple[int, ...]


def _grouping_indices(values, upper, label):
    """Check concrete integer bounds before any narrowing conversion."""
    values = numpy.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError(f"invalid {label}: expected one-dimensional integer indices")
    indices = tuple(int(value) for value in values)
    if (len(set(indices)) != len(indices)
            or any(value < 0 or (upper is not None and value >= upper)
                   for value in indices)):
        raise ValueError(f"invalid {label}: duplicate or out-of-range indices")
    return indices


def _grouping_target_slot(value, nocc, label):
    if (not isinstance(value, numbers.Integral)
            or isinstance(value, (bool, numpy.bool_)) or not 0 <= value < nocc):
        raise ValueError(f"invalid {label}: local target slot is out of range")
    return int(value)


def _validate_virtual_anchor_columns(columns, parent, nvir):
    """Validate saved PAO-column labels before replaying a virtual frame."""
    try:
        columns = tuple(columns)
    except TypeError as err:
        raise ValueError("virtual anchor columns must be a sequence") from err
    allowed = set(int(index) for index in parent)
    if (len(columns) != nvir
            or any(not isinstance(index, numbers.Integral)
                   or isinstance(index, (bool, numpy.bool_))
                   or int(index) not in allowed for index in columns)):
        raise ValueError(
            "virtual anchor columns must be distinct selected PAO parents "
            "with one column per retained virtual orbital"
        )
    normalized = tuple(int(index) for index in columns)
    if len(set(normalized)) != nvir:
        raise ValueError(
            "virtual anchor columns must be distinct selected PAO parents "
            "with one column per retained virtual orbital"
        )
    return normalized


def _select_virtual_anchor_columns(coeff, overlap21, pao_coeff, parent):
    """Choose pivots from an already retained reference virtual subspace.

    The reference coefficients are metric orthonormal. Contracting directly
    with the global parents gives the same cross metric as projecting every
    parent onto the ED, without another frame build or local linear solve.
    """
    parent = numpy.asarray(parent)
    nvir = coeff.shape[1]
    if not nvir:
        return ()
    cross = coeff.T.conj() @ overlap21 @ pao_coeff[:, parent]
    _, triangular, pivots = scipy_linalg.qr(
        cross, pivoting=True, mode="economic", check_finite=True,
    )
    diagonal = numpy.abs(numpy.diag(triangular))
    if diagonal.size < nvir or numpy.min(diagonal[:nvir]) < 1e-10:
        raise RuntimeError("selected PAO parent anchors lost rank")
    return tuple(int(parent[index]) for index in pivots[:nvir])


def _strong_preparation_key(static, fragment, index, labels):
    """Use exactly the saved strong replay frame; exclude weak/target fields.

    The Boys frame projects all ordered partners, applies metric Cholesky,
    and replays the retained PAO subspace in its saved parent-anchor gauge.
    None of those continuous operations uses the central singleton target.
    ``pao_center_atoms`` determines the local auxiliary support in DF.
    Reference orbitals, frozen spaces and DF setup are shared by ``static``.
    """
    partners = _grouping_indices(fragment.strong_fragments, len(labels),
                                 f"Boys domain {index} ordered strong partners")
    slot = _grouping_target_slot(fragment.target_index, len(partners),
                                 f"Boys domain {index}")
    candidates = tuple(labels[partner] for partner in partners)
    if partners[slot] != index or candidates[slot] != labels[index]:
        raise ValueError(f"Boys domain {index} must retain its unique local target label")
    keep = _grouping_indices(fragment.strong_occ_metric_keep, len(partners),
                             f"Boys domain {index} occupied rank")
    if keep != tuple(range(len(partners))):
        raise RuntimeError(f"Boys domain {index} loses occupied target/partner labels; rebuild domains with tighter support")
    nao = len(static.ao2pao_map)
    natm = (None if static.target_reference_coords is None
            else numpy.shape(static.target_reference_coords)[0])
    supports = (
        _grouping_indices(fragment.extended_atoms, natm, "extended atoms"),
        _grouping_indices(fragment.extended_ao_indices, nao, "extended AO support"),
        _grouping_indices(fragment.pao_center_atoms, natm, "PAO center atoms"),
    )
    selection = fragment.strong_virtual
    if selection is None and getattr(static, 'ed_selection_pending', False):
        if fragment.virtual_anchor_columns is not None:
            raise ValueError('pending ED selection cannot contain virtual anchors')
        return ('pending', partners, candidates, keep, supports), candidates, slot
    if not isinstance(selection, (EDLocalPAOSelection, FixedPAOSubspaceSelection)):
        raise ValueError(f"Boys domain {index} must retain its strong PAO selection")
    parent = _grouping_indices(selection.parent_columns,
                               len(static.pao_parent_ao_indices), "PAO parents")
    support = _grouping_indices(selection.support_ao_indices, nao, "PAO AO support")
    if isinstance(selection, EDLocalPAOSelection):
        if support != supports[1]:
            raise ValueError(f"Boys domain {index} local PAO support must match ED AO support")
        completeness = _grouping_indices(selection.completeness_keep, len(parent), "completeness PAO keep")
        virtual_key = ('local-ed-pao', parent, support, completeness)
    else:
        canonical = _grouping_indices(selection.canonical_keep, len(parent), "canonical PAO keep")
        overlap = _grouping_indices(selection.overlap_keep, len(canonical), "overlap PAO keep")
        completeness = _grouping_indices(selection.completeness_keep, len(overlap), "completeness PAO keep")
        virtual_key = ('canonical-pao', parent, support, canonical, overlap, completeness)
    metric = _grouping_indices(selection.metric_keep, len(completeness), "metric PAO keep")
    if fragment.virtual_anchor_columns is None:
        raise ValueError(f"Boys domain {index} requires saved virtual anchors before grouping")
    anchors = _validate_virtual_anchor_columns(
        fragment.virtual_anchor_columns, parent, len(metric),
    )
    return (partners, candidates, keep, supports,
            virtual_key + (metric,), anchors), candidates, slot


def build_domain_groups(static, *, merge_identical=True) -> tuple[DomainGroup, ...]:
    """Group only identical ordered strong preparations, in first-seen order.

    Original singleton selections and weak-pair topology remain unchanged.
    Target slots are resolved in each representative's candidate-label map;
    equality of supports alone never permits a different replay frame.
    """
    if not isinstance(static, DomainSelections) or static.lo_type != "boys":
        raise TypeError("static must be DLNO Boys DomainSelections")
    if vars(static).get('domain_convention') != 'individual-partners-pair4-pcd-aux-pao-norm2-v3':
        raise ValueError("incompatible domain convention; rebuild domain selections")
    singletons = _validate_boys_target_groups(static.frag_lolist, len(static.active_occ_indices))
    if len(static.fragments) != len(singletons):
        raise ValueError("Boys targets require a complete singleton partition")
    labels = tuple(int(indices[0]) for indices in singletons)
    # A dict preserves first occurrence; its values hold original positions.
    members, candidate_maps = {}, {}
    for index, fragment in enumerate(static.fragments):
        key, candidates, _ = _strong_preparation_key(static, fragment, index, labels)
        if not merge_identical:
            key = (index, key)
        members.setdefault(key, []).append(index)
        candidate_maps.setdefault(key, candidates)
    groups = []
    for key, indices in members.items():
        positions = {label: slot for slot, label in enumerate(candidate_maps[key])}
        targets = tuple(positions[labels[index]] for index in indices)
        if len(set(targets)) != len(targets):
            raise ValueError("grouped Boys targets must map to distinct occupied slots")
        groups.append(DomainGroup(tuple(indices), indices[0], targets))
    return tuple(groups)


def _host_array(value, dtype=None):
    array = numpy.asarray(jax.device_get(value))
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    return array


def _hermitian_numpy(matrix):
    matrix = numpy.asarray(matrix)
    return 0.5 * (matrix + matrix.T.conj())


def _eigh_keep_numpy(matrix, threshold):
    eigenvalue, eigenvector = scipy_linalg.eigh(
        _hermitian_numpy(matrix), check_finite=False
    )
    keep = numpy.where(numpy.real(eigenvalue) > threshold)[0].astype(numpy.int32)
    return eigenvalue, eigenvector, keep


@blas_threads(1)
def _reference_metric_space(coeff, overlap, threshold):
    """Select a metric rank; singleton spaces need only scalar normalization."""
    coeff = numpy.asarray(coeff)
    if not coeff.shape[1]:
        return coeff, numpy.empty(0, dtype=numpy.int32)
    metric = coeff.T.conj() @ numpy.asarray(overlap) @ coeff
    if coeff.shape[1] == 1:
        norm2 = numpy.real(metric[0, 0])
        if not numpy.isfinite(norm2):
            raise RuntimeError('nonfinite primary-space selection spectrum')
        keep = numpy.flatnonzero(numpy.atleast_1d(norm2) > threshold).astype(numpy.int32)
        return (coeff / numpy.sqrt(norm2) if keep.size else coeff[:, :0]), keep
    eigenvalue, eigenvector, keep = _eigh_keep_numpy(metric, threshold)
    normalized = coeff @ (
        eigenvector[:, keep] / numpy.sqrt(numpy.real(eigenvalue[keep]))[None, :]
    )
    return normalized, keep


def _pao_columns_on_atoms(mol, atoms, ao2pao_map):
    atoms = numpy.asarray(atoms, dtype=numpy.int32).reshape(-1)
    aoslices = numpy.asarray(mol.aoslice_by_atom())[:, 2:]
    columns = []
    for atom in atoms:
        p0, p1 = map(int, aoslices[int(atom)])
        mapped = numpy.asarray(ao2pao_map[p0:p1], dtype=numpy.int32)
        columns.extend(mapped[mapped >= 0].tolist())
    return numpy.asarray(columns, dtype=numpy.int32)


def _compute_completeness_numpy(candidate, overlap, ao_indices):
    candidate = numpy.asarray(candidate)
    if candidate.shape[1] == 0:
        return numpy.zeros((0,), dtype=float)
    overlap = numpy.asarray(overlap)
    ao_indices = numpy.asarray(ao_indices, dtype=numpy.int32)
    values = overlap[ao_indices] @ candidate
    recovered = numpy.linalg.solve(
        overlap[numpy.ix_(ao_indices, ao_indices)], values
    )
    return numpy.real(numpy.sum(recovered.conj() * values, axis=0))


def _reference_pao_products(pao_coeff, overlap):
    """Form shared reference products once, before selecting local spaces."""
    pao = numpy.asarray(pao_coeff)
    overlap_pao = numpy.asarray(overlap) @ pao
    return pao.T.conj() @ overlap_pao, overlap_pao


@blas_threads(1)
def _reference_pao_preprojection(
    mol, pao_coeff, ao2pao_map, overlap, *, parent_atoms, support_atoms,
    representation_atoms, completeness_threshold, overlap_threshold,
    pao_products=None,
):
    """Select the PAO span using local blocks of shared reference products."""
    overlap = numpy.asarray(overlap)
    parent_columns = _pao_columns_on_atoms(mol, parent_atoms, ao2pao_map)
    support_ao = tools.ao_index_by_atom(
        mol, numpy.asarray(support_atoms, dtype=numpy.int32)
    ).astype(numpy.int32, copy=False)
    representation_ao = tools.ao_index_by_atom(
        mol, numpy.asarray(representation_atoms, dtype=numpy.int32)
    ).astype(numpy.int32, copy=False)
    if pao_products is None:
        gram_all, overlap_pao = _reference_pao_products(
            numpy.asarray(pao_coeff)[:, parent_columns], overlap)
        product_columns = numpy.arange(parent_columns.size)
    else:
        gram_all, overlap_pao = pao_products
        product_columns = parent_columns
    gram = gram_all[numpy.ix_(product_columns, product_columns)]
    gram_e, gram_v, canonical_keep = _eigh_keep_numpy(gram, _PAO_ORTH_THRESHOLD)
    empty = numpy.zeros((0,), dtype=numpy.int32)
    if not canonical_keep.size:
        return (parent_columns, support_ao, representation_ao, canonical_keep,
                empty, empty, numpy.zeros((representation_ao.size, 0), dtype=gram.dtype))
    # The small transform replaces a full-AO orthonormal coefficient matrix.
    transform = (gram_v[:, canonical_keep]
                 / numpy.sqrt(numpy.real(gram_e[canonical_keep]))[None, :])
    tmp = overlap_pao[numpy.ix_(support_ao, product_columns)] @ transform
    support_metric = overlap[numpy.ix_(support_ao, support_ao)]
    projected = numpy.linalg.solve(support_metric, tmp)
    projected_overlap = tmp.T.conj() @ projected
    _, overlap_v, overlap_keep = _eigh_keep_numpy(projected_overlap, overlap_threshold)
    transform = transform @ overlap_v[:, overlap_keep]
    if not overlap_keep.size:
        return (parent_columns, support_ao, representation_ao, canonical_keep,
                overlap_keep, empty, numpy.zeros((representation_ao.size, 0), dtype=gram.dtype))
    if numpy.array_equal(support_ao, representation_ao):
        # ED support and representation coincide. Rotate the projection that
        # was already solved above instead of solving the same metric again.
        rotation = overlap_v[:, overlap_keep]
        rhs = tmp @ rotation
        candidate = projected @ rotation
    else:
        rhs = overlap_pao[numpy.ix_(representation_ao, product_columns)] @ transform
        local_metric = overlap[numpy.ix_(representation_ao, representation_ao)]
        candidate = numpy.linalg.solve(local_metric, rhs)
    completeness = numpy.real(numpy.sum(candidate.conj() * rhs, axis=0))
    completeness_keep = numpy.where(completeness > completeness_threshold)[0].astype(numpy.int32)
    return (parent_columns, support_ao, representation_ao, canonical_keep,
            overlap_keep, completeness_keep, candidate[:, completeness_keep])


def _reference_pao_overlap_selection(
    mol, pao_coeff, ao2pao_map, overlap, *, parent_atoms, support_atoms,
    representation_atoms, completeness_threshold, overlap_threshold,
    occupied_for_projection, metric_threshold, preprojection_cache=None, pao_products=None,
):
    """Record fixed PAO labels, optionally sharing one reference's preprojection.

    The cache belongs to one selection invocation with fixed molecule, PAOs,
    overlap and AO map. Never carry it across references or geometry changes.
    Occupied projection and its metric rank are always evaluated per target.
    """
    key = (tuple(int(i) for i in parent_atoms),
           tuple(int(i) for i in support_atoms),
           tuple(int(i) for i in representation_atoms),
           float(completeness_threshold), float(overlap_threshold))
    prepared = None if preprojection_cache is None else preprojection_cache.get(key)
    if prepared is None:
        prepared = _reference_pao_preprojection(
            mol, pao_coeff, ao2pao_map, overlap, parent_atoms=parent_atoms,
            support_atoms=support_atoms, representation_atoms=representation_atoms,
            completeness_threshold=completeness_threshold,
            overlap_threshold=overlap_threshold, pao_products=pao_products,
        )
        if preprojection_cache is not None:
            preprojection_cache[key] = prepared
    (parent_columns, support_ao, representation_ao, canonical_keep,
     overlap_keep, completeness_keep, candidate_local) = prepared
    if candidate_local.shape[1]:
        s22 = numpy.asarray(overlap)[numpy.ix_(representation_ao, representation_ao)]
        candidate_local = _orthogonalize(
            occupied_for_projection, candidate_local, s22
        )
        candidate_local, metric_keep = _reference_metric_space(
            candidate_local, s22, metric_threshold
        )
    else:
        metric_keep = numpy.zeros((0,), dtype=numpy.int32)
    selection = FixedPAOSubspaceSelection(
        parent_columns=parent_columns,
        support_ao_indices=support_ao,
        canonical_keep=canonical_keep,
        overlap_keep=overlap_keep,
        completeness_keep=completeness_keep,
        metric_keep=metric_keep,
    )
    return selection, candidate_local


def _extract_active_indices(mf, frozen):
    pt = dfmp2.MP2(mf, frozen=frozen)
    masks = _mo_splitter(pt)
    active_occ = numpy.where(_host_array(masks[1], bool))[0].astype(numpy.int32)
    active_vir = numpy.where(_host_array(masks[2], bool))[0].astype(numpy.int32)
    projected_out = numpy.where(
        _host_array(masks[0], bool)
        | _host_array(masks[1], bool)
        | _host_array(masks[3], bool)
    )[0].astype(numpy.int32)
    return active_occ, active_vir, projected_out


class _BPCompleteness:
    """Grow an overlap Cholesky factor and its transformed orbital RHS.

    AO blocks are appended in atom-selection order. For S_DD = L L.T,
    completeness is ||solve(L, (S C)_D)||**2. Only the Schur complement
    of a newly appended block needs factoring. Non-positive-definite
    blocks retain the previous general-solve behavior.
    """

    def __init__(self, overlap, rhs):
        self.overlap, self.rhs = overlap, rhs
        self.indices = numpy.empty(0, dtype=int)
        self.factor = numpy.empty((0, 0), dtype=overlap.dtype)
        self.transformed = numpy.empty(0, dtype=rhs.dtype)
        self.general_solve = False

    def direct(self):
        if not self.indices.size:
            return 0.
        block = self.overlap[numpy.ix_(self.indices, self.indices)]
        rhs = self.rhs[self.indices]
        return numpy.dot(rhs, numpy.linalg.solve(block, rhs))

    def append(self, indices):
        indices = numpy.asarray(indices, dtype=int)
        old = self.indices
        self.indices = numpy.concatenate((old, indices))
        if self.general_solve:
            return self.direct()
        if not indices.size:
            return numpy.dot(self.transformed, self.transformed)
        diagonal = self.overlap[numpy.ix_(indices, indices)]
        rhs = self.rhs[indices]
        try:
            if old.size:
                cross = scipy_linalg.solve_triangular(
                    self.factor, self.overlap[numpy.ix_(old, indices)],
                    lower=True, check_finite=False)
                diagonal = diagonal - cross.T @ cross
                rhs = rhs - cross.T @ self.transformed
            block = scipy_linalg.cholesky(diagonal, lower=True, check_finite=False)
            transformed = scipy_linalg.solve_triangular(
                block, rhs, lower=True, check_finite=False)
        except numpy.linalg.LinAlgError:
            self.general_solve = True
            return self.direct()
        factor = numpy.zeros((len(self.indices), len(self.indices)), dtype=block.dtype)
        factor[:len(old), :len(old)] = self.factor
        if old.size:
            factor[len(old):, :len(old)] = cross.T
        factor[len(old):, len(old):] = block
        self.factor = factor
        self.transformed = numpy.concatenate((self.transformed, transformed))
        return numpy.dot(self.transformed, self.transformed)

    def at_threshold(self, value, threshold):
        # Avoid changing discrete labels solely through roundoff at a cutoff.
        if abs(value - threshold) <= 1e-10 * max(1., abs(threshold)):
            return self.direct()
        return value


def get_bp_domain(mol, mos, s1e=None, bp_thr=0.999,
                  q_thr=None, atmlst=None, *, atom_order="distance"):
    """BP domains based on partial Mulliken charges.

    Occupied domains grow by decreasing absolute atom population. PAO domains
    retain the default distance ordering about the largest-population atom.
    """
    if atom_order not in ("distance", "population"):
        raise ValueError("atom_order must be 'distance' or 'population'")
    if s1e is None:
        s1e = mol.intor_symmetric('int1e_ovlp')
    if q_thr is None:
        q_thr = min(0.05, 5*(1-bp_thr))
    if atmlst is None:
        atmlst = numpy.arange(mol.natm)
    atmlst = numpy.asarray(atmlst)

    mos = numpy.asarray(mos)
    if mos.ndim == 1:
        mos = mos.reshape(-1,1)
    assert mos.ndim == 2
    nao, nmo = mos.shape
    # TODO project MOs onto smaller basis
    assert nao == mol.nao

    aoslices = mol.aoslice_by_atom()[:,2:]
    bp_atmlst = []

    s1e = numpy.asarray(s1e)
    # Gross orbital populations for all orbitals at once. This matches the
    # per-orbital expression sum_v C_ui S_uv C_vi used below, but avoids
    # rebuilding an AO x AO outer product for every orbital.
    overlap_mos = s1e @ mos
    gop = mos * overlap_mos
    q_by_atom = numpy.abs(numpy.asarray([
        numpy.sum(gop[slice(*aoslices[a])], axis=0) for a in atmlst
    ]))
    sorted_atom_idx = (numpy.argsort(atom_distance(mol, atmlst), axis=1)
                       if atom_order == "distance" else None)

    for i in range(nmo):
        q = q_by_atom[:, i]

        _atms = atmlst[q > q_thr]
        completeness = _BPCompleteness(s1e, overlap_mos[:, i])
        av = completeness.append(tools.ao_index_by_atom(mol, _atms)) if _atms.size else 0.
        av = completeness.at_threshold(av, bp_thr)

        if av < bp_thr:
            population_order = numpy.argsort(-q)
            _sorted_atm_idx = (population_order if atom_order == "population"
                               else sorted_atom_idx[int(population_order[0])])

            # Include the center if the initial population seed was empty.
            for iatm in _sorted_atm_idx:
                a = atmlst[iatm]
                if a not in _atms:
                    _atms = numpy.append(_atms, a)
                    av = completeness.append(numpy.arange(*aoslices[a]))
                    av = completeness.at_threshold(av, bp_thr)
                    if av >= bp_thr:
                        break
        bp_atmlst.append(_atms)

    return tuple(numpy.asarray(atoms, dtype=numpy.int32) for atoms in bp_atmlst)


def _compute_av_numpy(mol, mo, s1e=None, atmlst=None):
    """NumPy BP value for non-differentiable domain topology selection."""
    if s1e is None:
        s1e = mol.intor_symmetric('int1e_ovlp')
    if atmlst is None:
        atmlst = numpy.arange(mol.natm)

    mo = numpy.asarray(mo)
    ao_idx = tools.ao_index_by_atom(mol, atmlst)
    s1e = numpy.asarray(s1e)
    v = s1e[ao_idx] @ mo
    a = numpy.linalg.solve(s1e[numpy.ix_(ao_idx, ao_idx)], v)
    return numpy.sum(a * v, axis=0)


def get_primary_domain(mol, lmo_bp_domain, pao_bp_domain, ao2pao_map=None):
    """Extend LMO BP domain by PAO BP domains.
    """
    if ao2pao_map is None:
        ao2pao_map = numpy.arange(mol.nao)

    nocc = len(lmo_bp_domain)
    aoslices = mol.aoslice_by_atom()[:,2:]
    pd_atmlst = []

    for i in range(nocc):
        _atms = numpy.empty((0,), dtype=numpy.int32)
        for a in lmo_bp_domain[i]:
            _tmp = ao2pao_map[slice(*aoslices[a])]
            pao_idx = _tmp[_tmp >= 0]
            _atms = numpy.union1d(_atms, _union_index_lists([pao_bp_domain[index] for index in pao_idx]))
        pd_atmlst.append(numpy.union1d(lmo_bp_domain[i], _atms))

    return tuple(numpy.asarray(atoms, dtype=numpy.int32) for atoms in pd_atmlst)


def atom_distance(mol, atmlst=None):
    """Atomic distance array
    """
    if atmlst is None:
        atmlst = numpy.arange(mol.natm)
    coords = numpy.asarray(mol.atom_coords())[numpy.asarray(atmlst)].reshape(-1,3)
    diff = coords[:,None,:] - coords[None,:,:]
    return numpy.linalg.norm(diff, axis=-1)


def _orthogonalize(occupied, candidate, overlap):
    return candidate - occupied @ (occupied.T.conj() @ overlap @ candidate)


def _union_index_lists(arrays):
    arrays = [numpy.asarray(array, dtype=numpy.int32).reshape(-1) for array in arrays]
    return numpy.unique(numpy.concatenate(arrays)).astype(numpy.int32) if arrays else numpy.zeros(0, dtype=numpy.int32)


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


def _validate_boys_target_groups(frag_lolist, nocc):
    message = "Boys targets require a disjoint complete singleton partition of occupied columns"
    if frag_lolist is None:
        return tuple(numpy.array([i], dtype=numpy.int32) for i in range(nocc))
    groups = []
    for indices in frag_lolist:
        values = numpy.asarray(indices)
        if values.ndim != 1 or values.size != 1 or values.dtype.kind not in "iu":
            raise ValueError(message)
        value = int(values[0])
        if not 0 <= value < nocc:
            raise ValueError(message)
        groups.append(numpy.array([value], dtype=numpy.int32))
    if len(groups) != nocc or sorted(int(g[0]) for g in groups) != list(range(nocc)):
        raise ValueError(message)
    return tuple(groups)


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


def _group_domain_mask(orbital_mask, groups):
    """Union individual partners over targets, without promoting partner groups.

    Rows are directed domain membership, not a symmetric pair classification.
    All target members share one row and include their own complete group.
    """
    orbital_mask = numpy.asarray(orbital_mask, dtype=bool)
    if orbital_mask.ndim != 2 or orbital_mask.shape[0] != orbital_mask.shape[1]:
        raise ValueError("Boys strong graph must be square")
    nfrag = orbital_mask.shape[0]
    groups = tuple(_grouping_indices(group, nfrag, "Boys physical-group indices")
                   for group in groups)
    if (any(not group for group in groups)
            or sorted(index for group in groups for index in group) != list(range(nfrag))):
        raise ValueError("Boys physical groups require a disjoint complete partition")
    orbital_mask = orbital_mask | orbital_mask.T
    effective = numpy.zeros_like(orbital_mask)
    for members in groups:
        partners = numpy.any(orbital_mask[list(members)], axis=0)
        partners[list(members)] = True
        effective[list(members)] = partners
    return effective


def _validate_reference(mf, frozen):
    if not isinstance(mf, RHF) or isinstance(mf, KohnShamDFT):
        raise NotImplementedError("Boys DLNO requires a restricted Hartree-Fock (RHF) reference")
    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves((mf.mol, mf.mo_coeff))):
        raise ValueError("build domain selections from concrete data before tracing")
    if not getattr(mf, "converged", False):
        raise ValueError("Boys domain construction requires converged DF-RHF")
    if getattr(mf, "with_df", None) is None:
        raise ValueError("Boys domain construction requires density-fitted RHF")
    coeff, occ, energy = map(_host_array, (mf.mo_coeff, mf.mo_occ, mf.mo_energy))
    if (coeff.ndim != 2 or occ.ndim != 1 or energy.ndim != 1
            or coeff.shape[1] != occ.size or energy.size != occ.size
            or not numpy.all((abs(occ) < 1e-12) | (abs(occ - 2) < 1e-12))
            or getattr(mf.mol, "spin", 0) != 0):
        raise NotImplementedError("Boys DLNO requires a restricted closed-shell reference")
    if any(numpy.iscomplexobj(value) for value in (coeff, occ, energy)):
        raise NotImplementedError("Boys DLNO requires real orbitals")
    if not all(numpy.isfinite(value).all() for value in (coeff, occ, energy, _host_array(mf.mol.atom_coords()))):
        raise ValueError("Boys reference inputs must be finite")
    if frozen is None:
        return
    if isinstance(frozen, numbers.Integral) and not isinstance(frozen, (bool, numpy.bool_)):
        if not 0 <= frozen <= numpy.count_nonzero(occ > 0):
            raise ValueError("frozen occupied count is out of range")
        return
    if not isinstance(frozen, (list, tuple, numpy.ndarray)):
        raise ValueError("frozen must be an occupied count or distinct MO indices")
    values = numpy.asarray(frozen)
    if (values.ndim != 1
            or any(not isinstance(value, numbers.Integral)
                   or isinstance(value, (bool, numpy.bool_)) for value in frozen)
            or len(set(values.tolist())) != values.size
            or numpy.any(values < 0) or numpy.any(values >= coeff.shape[1])):
        raise ValueError("frozen must be an occupied count or distinct MO indices")


@dense_blas_scope()
def build_domain_selections(
    mf, *, frozen, thresholds=None, lo_kwargs=None, target_coeff=None,
    frag_lolist=None, pair_energy_model="multipole",
    boys_grouping="singleton", correlation_auxbasis=None, full_domain=False,
    mp2_laplace_points=6, mp2_grid=None, domain_link=False, atom_reference=None,
):
    """Select the global pair graph and lightweight fragment domain plans.

    Fragment order is independent of global Boys column order. Thresholds,
    graph are chosen from concrete reference data. ED ranks and QR anchors
    are finalized from the current reference when each fragment is prepared.
    ``boys_grouping="atom"`` shares strong frames within Löwdin atom groups;
    weak screens and target records remain individual occupied orbitals.
    ``boys_grouping="atom_singleton"`` uses the same atom domains and MP2
    partition, with one W/LIS/CC correction per original occupied orbital.
    For these two modes, pass the first geometry's DomainSelections as
    ``atom_reference`` to break population ties (<1e-5) for orbitals matched
    by absolute overlap (>0.99). Use the same atoms, order and AO basis.
    ``boys_grouping="system"`` automatically uses full molecular domains
    and puts every active occupied target in one physical fragment.
    ``"molecule"`` is accepted as a compatibility alias for ``"system"``.
    ``full_domain=True`` expands every fragment's domains to the full system
    without changing its targets or physical grouping.
    ``domain_link=True`` tightens intra-component pair screening and shares
    virtual support for targets in linked compact Boughton–Pulay domains.
    Fit one global MP2/W quadrature from the full active canonical spectrum
    and save it for all domains. ``mp2_laplace_points`` defaults to six;
    ``mp2_grid=(roots, weights)`` saves an explicit override. Neither changes
    the independently fitted per-fragment triples grids.
    """
    from ._domain import DomainData, TargetOccupiedData, build_scf_data
    from ._pairs import (screen_pair_domains, _WeakScreenProducts, _finish_weak_screen_reference,
                         _multipole_orbital_data, _origin_zero_moments,
                         _fake_mol_with_traced_centers, pad_endpoint)
    from ._df_basis import basis_kwargs, basis_identity, selection_auxbasis

    correlation_auxbasis = selection_auxbasis(mf, correlation_auxbasis)
    from .controls import _integer_control
    mp2_laplace_points = _integer_control('mp2_laplace_points', mp2_laplace_points)

    thresholds = BoysDomainThresholds() if thresholds is None else thresholds
    if not isinstance(thresholds, BoysDomainThresholds):
        raise TypeError("thresholds must be BoysDomainThresholds")
    boys_grouping = _normalize_boys_grouping(boys_grouping)
    if atom_reference is not None and boys_grouping not in ("atom", "atom_singleton"):
        raise ValueError("atom_reference requires atom or atom_singleton grouping")
    if not isinstance(full_domain, (bool, numpy.bool_)):
        raise TypeError("full_domain must be a boolean")
    if not isinstance(domain_link, (bool, numpy.bool_)):
        raise TypeError("domain_link must be a boolean")
    full_domain = full_domain or boys_grouping == "system"
    _validate_reference(mf, frozen)
    options = _resolve_boys_options(lo_kwargs)
    model = str(pair_energy_model).lower().replace("_", "-")
    if model not in {"all", "all-strong", "exact", "multipole", "multipole-os", "os-multipole"}:
        raise ValueError(f"unknown pair_energy_model: {pair_energy_model}")
    configure_compilation_cache()
    mol = mf.mol
    response = getattr(mf, '_dlno_selection_response', None)
    scf_data = getattr(mf, '_dlno_scf_data', None)
    if response is not None:
        response.reset()
        # A callback may have changed its detached reference. Its inherited
        # S/F values then also belong to another calculation.
        if not response.matches_reference(mf):
            response = None
            scf_data = None
        elif target_coeff is not None:
            # Supplied frames need not be a stationary Boys solution.
            response = None
    overlap, fock = map(_host_array, build_scf_data(mf) if scf_data is None else scf_data)
    if numpy.iscomplexobj(overlap) or numpy.iscomplexobj(fock):
        raise NotImplementedError("Boys DLNO requires real overlap and Fock matrices")
    if not numpy.isfinite(overlap).all() or not numpy.isfinite(fock).all():
        raise ValueError("Boys overlap and Fock must be finite")
    active_occ, active_vir, projected_out = _extract_active_indices(mf, frozen)
    occupied, virtual = (_host_array(mf.mo_coeff)[:, indices] for indices in (active_occ, active_vir))
    if not active_occ.size or not active_vir.size:
        raise ValueError("Boys domains require active occupied and virtual spaces")
    from .laplace import select_mp2_grid
    spectrum = _host_array(mf.mo_energy)
    selected_grid, grid_diagnostics = select_mp2_grid(
        spectrum[active_occ], spectrum[active_vir], grid=mp2_grid, points=mp2_laplace_points)
    with resource_profile.section('dlno.domain.selection.boys', reused=target_coeff is not None):
        targets = _host_array((_build_boys_targets(mol, occupied, options, fock=fock)
                              if options.get('method') == 'lambda_boys' else
                              _build_boys_targets(mol, occupied, options))
                             if target_coeff is None else target_coeff)
    if numpy.iscomplexobj(targets):
        raise NotImplementedError("Boys targets must be real")
    if (targets.shape != occupied.shape or not numpy.isfinite(targets).all()
            or not numpy.allclose(targets.T @ overlap @ targets, numpy.eye(active_occ.size), atol=1e-8, rtol=1e-8)):
        raise ValueError("Boys target columns must be an orthonormal active occupied frame")
    rotation = occupied.T @ overlap @ targets
    residual = targets - occupied @ rotation
    if (not numpy.allclose(rotation.T @ rotation, numpy.eye(active_occ.size), atol=1e-8, rtol=1e-8)
            or numpy.max(abs(residual)) > 1e-8):
        raise ValueError("Boys targets must span the active occupied space")
    groups = _validate_boys_target_groups(frag_lolist, active_occ.size)
    common = products = None
    if response is not None:
        common, pao_parent, products = response.prepare_reference(
            active_occ=active_occ, active_vir=active_vir, projected_out=projected_out,
            groups=groups, reference_coeff=targets.copy(),
            reference_coords=_host_array(mol.atom_coords()).copy(),
            lo_kwargs=options, pao_norm=thresholds.pao_norm)
        targets, pao_coeff = map(_host_array, (common.iao_coeff, common.pao_coeff))
        products = jax.tree_util.tree_map(_host_array, products)
        pao_products = products.pao
        overlap_targets = numpy.empty_like(targets)
        for group, product in zip(groups, products.occupied):
            overlap_targets[:, group] = product
    else:
        out = _host_array(mf.mo_coeff)[:, projected_out]
        raw_pao = numpy.eye(mol.nao) - out @ (out.T @ overlap)
        norm2 = numpy.einsum("ui,uv,vi->i", raw_pao, overlap, raw_pao)
        pao_parent = numpy.where(norm2 > thresholds.pao_norm)[0].astype(numpy.int32)
        pao_coeff = raw_pao[:, pao_parent] / numpy.sqrt(norm2[pao_parent])
        pao_products = _reference_pao_products(pao_coeff, overlap)
        overlap_targets = overlap @ targets
        products = _WeakScreenProducts(pao_products, tuple(overlap_targets[:, group] for group in groups))
    with resource_profile.section('dlno.domain.selection.atom_support'):
        if boys_grouping == "system":
            physical_groups = (numpy.arange(len(groups), dtype=numpy.int32),)
        elif boys_grouping in ("atom", "atom_singleton"):
            physical_groups = _boys_atom_groups(mol, targets, groups, atom_reference=atom_reference)
        else:
            physical_groups = tuple(numpy.array([i], dtype=numpy.int32) for i in range(len(groups)))
        ao2pao = numpy.full(mol.nao, -1, dtype=numpy.int32)
        ao2pao[pao_parent] = numpy.arange(pao_parent.size)
        ordered = targets[:, [int(group[0]) for group in groups]]
        compact, primary_bp, tight = (get_bp_domain(mol, ordered, overlap, bp_thr=cutoff,
                                                   atom_order="population")
                                      for cutoff in (thresholds.bp_occ, thresholds.bp_primary, thresholds.bp_ed))
        pao_bp = get_bp_domain(mol, pao_coeff, overlap, bp_thr=thresholds.bp_pao)
        primary = get_primary_domain(mol, primary_bp, pao_bp, ao2pao)
        nfrag = len(groups)
        if full_domain:
            compact, primary_bp, tight, primary = [tuple(numpy.arange(mol.natm, dtype=numpy.int32) for _ in groups) for _ in range(4)]
            pao_bp = tuple(numpy.arange(mol.natm, dtype=numpy.int32) for _ in range(pao_parent.size))
        if boys_grouping in ("atom", "atom_singleton"):
            # Each orbital keeps its own weak target on the group's common support.
            # Compact lists stay individual for the existing near-distance forcing.
            primary_bp, primary = list(primary_bp), list(primary)
            for members in physical_groups:
                common_bp = _union_index_lists([primary_bp[i] for i in members])
                common_primary = _union_index_lists([primary[i] for i in members])
                for i in members:
                    primary_bp[i], primary[i] = common_bp, common_primary
            primary_bp, primary = tuple(primary_bp), tuple(primary)
    empty = numpy.zeros(0, dtype=numpy.int32)
    fragments = [None] * nfrag
    reuse_primary = (response is None and not full_domain
                     and thresholds.pair_energy > 0 and model not in ('all', 'all-strong'))
    prepare_primary_response = (response is not None and not full_domain
                               and thresholds.pair_energy > 0
                               and model not in ('all', 'all-strong'))
    primary_preparations = {} if prepare_primary_response else None
    reference_endpoints = dict.fromkeys(range(nfrag)) if reuse_primary else None
    # Visit equal supports together so only one set of raw AO moments and its
    # preprojections remain live. Fragment IDs and pair ordering stay unchanged.
    primary_supports = {}
    for i, atoms in enumerate(primary):
        primary_supports.setdefault(tuple(int(a) for a in atoms), []).append(i)
    primary_order = [i for indices in primary_supports.values() for i in indices]
    last_support = ao_moments = None
    pao_preprojections = {}
    with resource_profile.section('dlno.domain.selection.primary_spaces'):
        for i in primary_order:
            group = groups[i]
            support = tuple(int(a) for a in primary[i])
            if support != last_support:
                ao_moments = None
                pao_preprojections.clear()
                last_support = support
            if prepare_primary_response:
                from ._primary_response import prepare_primary
                ao, norm_keep, span_keep, weak_virtual, preparation = prepare_primary(
                    common, response.products_preparation, mol, ao2pao, thresholds,
                    i, primary_bp[i], primary[i], pao_preprojections)
                if preparation is not None:
                    primary_preparations[i] = preparation
                fragments[i] = FragmentDomainSelection(
                    i, group.copy(), None, empty, empty, empty, empty, empty, None,
                    primary[i], ao, primary_bp[i], norm_keep, span_keep, weak_virtual, -1)
                del preparation
                continue
            ao = tools.ao_index_by_atom(mol, primary[i]).astype(numpy.int32)
            s22 = overlap[numpy.ix_(ao, ao)]
            raw_occ = numpy.linalg.solve(s22, overlap_targets[numpy.ix_(ao, group)])
            norm2 = numpy.einsum("ui,uv,vi->i", raw_occ, s22, raw_occ)
            norm_keep = numpy.where(norm2 > thresholds.metric_rank)[0].astype(numpy.int32)
            span_keep = empty
            weak_virtual = None
            if norm_keep.size:
                normalized = raw_occ[:, norm_keep] / numpy.sqrt(norm2[norm_keep])
                occ_span, span_keep = _reference_metric_space(normalized, s22, thresholds.metric_rank)
                weak_virtual, weak_coeff = _reference_pao_overlap_selection(
                    mol, pao_coeff, ao2pao, overlap, parent_atoms=primary_bp[i], support_atoms=primary_bp[i],
                    representation_atoms=primary[i], completeness_threshold=thresholds.bp_pao,
                    overlap_threshold=thresholds.domain_pao, occupied_for_projection=occ_span, metric_threshold=thresholds.metric_rank,
                    preprojection_cache=pao_preprojections, pao_products=pao_products,
                )
                if not weak_coeff.shape[1]:
                    weak_virtual = None
                elif reuse_primary:
                    if ao_moments is None:
                        ao_moments = _origin_zero_moments(
                            _fake_mol_with_traced_centers(mol, support),
                            max(1, thresholds.multipole_order - 1))
                    screen = _finish_weak_screen_reference(
                        normalized, weak_coeff, fock[numpy.ix_(ao, ao)], i)
                    reference_endpoints[i] = pad_endpoint(_multipole_orbital_data(
                        mol, screen, support, thresholds.multipole_order, ao_moments=ao_moments))
                    del screen
                del weak_coeff
            fragments[i] = FragmentDomainSelection(i, group.copy(), None, empty, empty, empty, empty, empty,
                            None, primary[i], ao, primary_bp[i], norm_keep, span_keep, weak_virtual, -1)
    del pao_preprojections, ao_moments
    if common is None:
        common = DomainData(overlap, fock, occupied, virtual,
                            _host_array(mf.mo_energy)[active_occ], _host_array(mf.mo_energy)[active_vir], targets,
                            pao_coeff, tuple(TargetOccupiedData(targets[:, group]) for group in groups))
    static = DomainSelections(frozen, thresholds, active_occ, active_vir, projected_out, pao_parent,
                              ao2pao, groups, (None,) * nfrag, numpy.zeros((nfrag, nfrag), dtype=bool), tuple(fragments),
                              lo_kwargs=options, target_reference_coeff=targets.copy(), target_reference_coords=_host_array(mol.atom_coords()).copy(),
                              compact_bp_domain=compact, primary_bp_domain=primary_bp, tight_bp_domain=tight,
                              pao_bp_domain=pao_bp, primary_domain=primary, pair_energy_model=model,
                              boys_grouping=boys_grouping, domain_link=bool(domain_link),
                              mp2_grid=selected_grid, mp2_grid_diagnostics=grid_diagnostics,
                              physical_groups=tuple(tuple(int(i) for i in members)
                                                    for members in physical_groups),
                              correlation_basis_identity=(basis_identity(mf, correlation_auxbasis)
                                  if model == "exact" and correlation_auxbasis is not None else None))
    endpoints = None
    pair_response = None
    screening_mf = mf
    if response is not None:
        screening_mf = response.mf
        endpoints = {}
        pair_response = {}
    screen = screen_pair_domains(
        screening_mf, common, static, model=model, full_domain=full_domain,
        **basis_kwargs(correlation_auxbasis),
        **({'prepared_endpoints': endpoints,
            '_pair_response': pair_response,
            '_products_preparation': response.products_preparation,
            '_primary_preparations': primary_preparations}
           if response is not None else {'_products': products,
                                        '_reference_endpoints': reference_endpoints}))
    del reference_endpoints
    if primary_preparations is not None:
        primary_preparations.clear()
    strong = screen.domain_mask
    if response is not None:
        response.complete_weak(static, strong, endpoints, pair_response)
    fragments = list(static.fragments)
    for members in physical_groups:
        i = int(members[0])
        partners = numpy.flatnonzero(strong[i]).astype(numpy.int32)
        extra = [screen.linked_members[m] for m in members if m in screen.linked_members]
        sources = _union_index_lists([partners, *extra]) if extra else partners
        centers = _union_index_lists([compact[p] for p in sources])
        atoms = _union_index_lists([tight[p] for p in sources])
        ao = tools.ao_index_by_atom(mol, atoms).astype(numpy.int32)
        for member in members:
            member = int(member)
            slots = numpy.flatnonzero(partners == member)
            if slots.size != 1:
                raise RuntimeError(f"Boys domain {member} must include its target exactly once")
            fragments[member] = replace(
                fragments[member], strong_fragments=partners, extended_atoms=atoms,
                extended_ao_indices=ao, pao_center_atoms=centers,
                strong_occ_metric_keep=numpy.arange(len(partners), dtype=numpy.int32),
                strong_virtual=None, target_index=int(slots[0]), virtual_anchor_columns=None)
    static = replace(static, fragments=tuple(fragments), ed_selection_pending=True,
                     ao_atom_slices=mol.aoslice_by_atom()[:, 2:].copy(),
                     strong_mask=strong, pair_energy=screen.pair_energy,
                     weak_pair_energy=screen.weak_energy, forced_strong_mask=screen.forced)
    if response is not None:
        response.bind(static)
    else:
        from ._energy_preparation import remember
        remember(mf, static, common, verify_stationary=target_coeff is not None)
    return static


def physical_fragments_in_group(static, group):
    """Map physical IDs to target slots in their first member's preparation job.

    Preparation merging affects ownership only. Every physical member must
    have exactly the representative's ordered strong frame, even when the
    preparation jobs themselves are left unmerged.
    """
    domains = static.mp2_static if hasattr(static, 'mp2_static') else static
    if not isinstance(domains, DomainSelections):
        raise TypeError('physical grouping requires DLNO Boys DomainSelections')
    physical = _cc_groups(domains)
    owned = [(index, members) for index, members in enumerate(physical)
             if members[0] in group.fragment_indices]
    if not owned:
        return ()
    labels = tuple(int(columns[0]) for columns in domains.frag_lolist)
    representative = group.representative_index
    frame_key, _, _ = _strong_preparation_key(
        domains, domains.fragments[representative], representative, labels)
    partners = tuple(int(i) for i in domains.fragments[representative].strong_fragments)
    result = []
    for index, members in owned:
        targets = []
        for member in members:
            key, _, _ = _strong_preparation_key(domains, domains.fragments[member], member, labels)
            if key != frame_key or partners.count(member) != 1:
                raise ValueError(f'physical fragment {index} has incompatible preparation frames; rebuild domains')
            targets.append(partners.index(member))
        if len(set(targets)) != len(members):
            raise ValueError(f'physical fragment {index} must map each target exactly once')
        result.append((index, tuple(targets)))
    return tuple(result)
