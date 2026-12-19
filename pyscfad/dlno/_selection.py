"""Fixed Boys domain labels and grouping of equivalent orbital preparations.

These records identify the selected spaces in saved calculations. Domain
construction and continuous orbital reconstruction use the same labels.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import numbers
from typing import NamedTuple

import jax
import numpy

_PAO_ORTH_THRESHOLD = 1e-6
DEFAULT_BOYS_GROUPING = "atom_singleton"
DEFAULT_MP2_NAF_TOL = 1e-3


class _ThresholdPreset(NamedTuple):
    bpedo: float
    pair_energy: float
    lno_cutoffs: tuple[float, float]  # occupied, virtual


# Only these four cutoffs vary across presets.
_PRESETS = {
    "loose":  _ThresholdPreset(0.9999,  3e-5, (3e-5, 3e-6)),
    "normal": _ThresholdPreset(0.9999,  1e-5, (1e-5, 1e-6)),
    "tight":  _ThresholdPreset(0.99995, 3e-6, (3e-6, 3e-7)),
    "vtight": _ThresholdPreset(0.99999, 1e-6, (1e-6, 1e-7)),
}
_NORMAL = _PRESETS["normal"]


def _cutoff(name, value, old_name, old_value, default):
    """Resolve one keyword pair, keeping zero as an explicit cutoff."""
    if value is None:
        return default if old_value is None else old_value
    if old_value is not None and value != old_value:
        raise ValueError(f"conflicting cutoffs for {name} and {old_name}")
    return value


@dataclass(frozen=True)
class BoysDomainThresholds:
    """Boys BP/PAO, local ED rank, and pair-screen cutoffs.

    ``bpcompo``, ``bppdo`` and ``bpedo`` select compact, primary and extended
    occupied atom lists. ``bppdv`` sets the PAO atom-list and primary-space
    completeness. ``bpedv`` sets the extended-domain PAO completeness.
    Historical keywords and field order are retained for saved inputs.

    ``pao_norm`` is the strict lower cutoff on a parent PAO's squared S norm.
    ED completeness uses squared individual projected norms with the fixed
    1e-4 margin ``max(0, bpedv - 1e-4)``. ``ed_pao_rank`` is the final
    normalized local Gram cutoff, independent of occupied ``metric_rank``.
    """

    bp_occ: float = 0.985
    bp_primary: float = 0.999
    bp_ed: float = _NORMAL.bpedo
    bp_pao: float = 0.98
    pao_norm: float = 1e-4
    domain_pao: float = 1e-4
    ed_pao: float = 0.995
    metric_rank: float = 1e-10
    pair_energy: float = _NORMAL.pair_energy
    near_pair_distance: float = 3.5
    multipole_order: int = 4
    ed_pao_rank: float = 1e-6

    def __init__(self, bpcompo=None, bppdo=None, bpedo=None, bppdv=None,
                 pao_norm=pao_norm, domain_pao=domain_pao, bpedv=None,
                 metric_rank=metric_rank, pair_energy=pair_energy,
                 near_pair_distance=near_pair_distance, multipole_order=multipole_order,
                 ed_pao_rank=ed_pao_rank, *, bp_occ=None, bp_primary=None,
                 bp_ed=None, bp_pao=None, ed_pao=None):
        # Store each cutoff once under the name used in checkpoint digests.
        for name, value, field, legacy in (
            ('bpcompo', bpcompo, 'bp_occ', bp_occ),
            ('bppdo', bppdo, 'bp_primary', bp_primary),
            ('bpedo', bpedo, 'bp_ed', bp_ed),
            ('bppdv', bppdv, 'bp_pao', bp_pao),
            ('bpedv', bpedv, 'ed_pao', ed_pao),
        ):
            default = getattr(type(self), field)
            object.__setattr__(self, field, _cutoff(name, value, field, legacy, default))
        object.__setattr__(self, 'pao_norm', pao_norm)
        object.__setattr__(self, 'domain_pao', domain_pao)
        object.__setattr__(self, 'metric_rank', metric_rank)
        object.__setattr__(self, 'pair_energy', pair_energy)
        object.__setattr__(self, 'near_pair_distance', near_pair_distance)
        object.__setattr__(self, 'multipole_order', multipole_order)
        object.__setattr__(self, 'ed_pao_rank', ed_pao_rank)
        self._validate()

    @property
    def bpcompo(self):
        return self.bp_occ

    @property
    def bppdo(self):
        return self.bp_primary

    @property
    def bpedo(self):
        return self.bp_ed

    @property
    def bppdv(self):
        return self.bp_pao

    @property
    def bpedv(self):
        return self.ed_pao

    def _validate(self):
        values = (self.bpcompo, self.bppdo, self.bpedo, self.bppdv, self.bpedv,
                  self.pao_norm, self.domain_pao, self.ed_pao_rank, self.metric_rank,
                  self.pair_energy, self.near_pair_distance)
        if not numpy.isfinite(values).all():
            raise ValueError("Boys thresholds must be finite")
        if not 0 <= self.bpcompo <= self.bppdo <= self.bpedo <= 1:
            raise ValueError("occupied BP thresholds require 0 <= bpcompo <= bppdo <= bpedo <= 1")
        if not 0 <= self.bppdv <= 1 or not 0 <= self.bpedv <= 1:
            raise ValueError("BP/ED PAO completeness cutoffs must lie between zero and one")
        if min(self.pao_norm, self.domain_pao, self.metric_rank,
               self.pair_energy, self.near_pair_distance) < 0:
            raise ValueError("domain and pair cutoffs must be non-negative")
        if self.multipole_order not in (2, 3, 4):
            raise ValueError("multipole_order must be 2, 3, or 4")
        if self.ed_pao_rank <= 0:
            raise ValueError("ED PAO rank cutoff must be positive")


def _resolve_thresholds(preset, thresholds):
    """Resolve both selection stages before any orbital calculations."""
    if not isinstance(preset, str) or preset.lower() not in _PRESETS:
        raise ValueError("preset must be Loose, Normal, Tight or vTight")
    defaults = _PRESETS[preset.lower()]
    if isinstance(thresholds, BoysDomainThresholds):
        return thresholds, defaults.lno_cutoffs
    if thresholds is not None and not isinstance(thresholds, Mapping):
        raise TypeError("thresholds must be BoysDomainThresholds or a mapping")
    options = dict(thresholds or {})
    if options.get('bp_ed') is None and options.get('bpedo') is None:
        options['bpedo'] = defaults.bpedo
    options.setdefault('pair_energy', defaults.pair_energy)
    return BoysDomainThresholds(**options), defaults.lno_cutoffs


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
    def boys_indices(self):
        """Boys columns stored under the historical checkpoint field."""
        return self.iao_indices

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
    lno_cutoffs: tuple[float, float] = _NORMAL.lno_cutoffs

    def __post_init__(self):
        # Synthetic new selections retain the historical singleton default.
        # Pickle loading bypasses this hook; CC selections validate their schema.
        if not self.physical_groups and self.boys_grouping == "singleton":
            object.__setattr__(self, "physical_groups",
                               tuple((i,) for i in range(len(self.fragments))))


@dataclass(frozen=True)
class DomainGroup:
    """One saved preparation and its distinct local selected-target slots."""

    fragment_indices: tuple[int, ...]
    representative_index: int
    target_indices: tuple[int, ...]


def _host_array(value, dtype=None):
    array = numpy.asarray(jax.device_get(value))
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    return array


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
