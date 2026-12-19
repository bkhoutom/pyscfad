"""Build the occupied pair graph and the AO domains of Boys orbitals.

Each target record refers to one localized occupied orbital. The column index
is stored in ``frag_lolist[i][0]``, while pair matrices use the record index
``i``. A physical group can share a domain across several target records.

Selection fixes the discrete choices used by energies and gradients.
``SelectionResponse`` retains the derivatives of the continuous orbital data
for the current gradient call. Energy calls can reuse a numerical snapshot.
"""
from dataclasses import dataclass, replace
from functools import partial
import numbers
import os
from types import SimpleNamespace
from typing import NamedTuple
import weakref

import jax
import numpy
import scipy.linalg as scipy_linalg
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from pyscf.dft.rks import KohnShamDFT
from pyscf.mp.mp2 import _mo_splitter

from pyscfad.lib._compilation_cache import configure_compilation_cache
from pyscfad.lib._threading import dense_blas_scope
from pyscfad.lno import tools
from pyscfad.mp import dfmp2
from pyscfad.scf.hf import RHF
from pyscfad.tools import resource_profile

from ._selection import (
    DEFAULT_BOYS_GROUPING, BoysDomainThresholds, DomainSelections, FragmentDomainSelection,
    _grouping_indices, _host_array, _normalize_boys_grouping, _resolve_thresholds,
    _validate_boys_target_groups,
)
from .localization import _boys_atom_groups, _build_boys_targets, _resolve_boys_options


@dense_blas_scope()
def build_domain_selections(
    mf, *, frozen, preset="Normal", thresholds=None, lo_kwargs=None, target_coeff=None,
    frag_lolist=None, pair_energy_model="multipole",
    boys_grouping=DEFAULT_BOYS_GROUPING, correlation_auxbasis=None, full_domain=False,
    mp2_laplace_points=6, mp2_grid=None, domain_link=False, atom_reference=None,
):
    """Select primary and extended domains for a converged DF-RHF reference.

    Localize the active occupied orbitals, construct Boughton–Pulay (BP)
    atom lists and screen pairs in the primary domains. Strong partners
    determine the extended domain (ED) for each target. ED orbital ranks
    and QR anchors are resolved later, during fragment preparation.

    Args:
        mf: Converged closed-shell density-fitted RHF reference.
        frozen: Number of frozen occupied orbitals or explicit MO indices.
        preset: Choose Loose, Normal (default), Tight or vTight. The domain
            selection carries the matching LNO cutoffs into CCSD selection.
        thresholds: A mapping overrides individual domain cutoffs in the preset.
            A ``BoysDomainThresholds`` instance supplies all domain cutoffs.
        lo_kwargs: Options for Boys or lambda-Boys localization.
        target_coeff: Optional real AO coefficients of shape (nao, nocc)
            spanning the active occupied space. Columns must be orthonormal
            in the AO metric. Supplying them skips the initial localization.
        frag_lolist: Singleton lists of Boys column indices in target order.
            Each active occupied column must occur exactly once.
        pair_energy_model: Use multipole estimates, exact MP2 scores or
            treat all pairs as strong. Weak corrections use multipoles.
        boys_grouping: How targets share their spaces. The default
            ``"atom_singleton"`` shares each atom's domain across its targets.
        correlation_auxbasis: Auxiliary basis for correlation fitting.
        full_domain: Expand every domain to the whole molecule while
            preserving target labels and physical groups.
        mp2_laplace_points: Number of points for the global MP2 and D/W
            quadrature fitted to the active canonical spectrum.
        mp2_grid: Explicit (roots, weights) overriding that fit. Fragment
            triples quadratures are independent of this choice.
        domain_link: Tighten screening within linked compact BP domains
            and share their virtual support.
        atom_reference: First-geometry selections for atom grouping with
            the same atoms, ordering and AO basis. For population differences
            below 1e-5, retain the previous assignment when the absolute
            orbital overlap exceeds 0.99.

    Returns:
        A ``DomainSelections`` with one row per target in ``strong_mask``.
        Entry (i, j) means that target i includes occupied partner j.

    With ``singleton`` each target has its own domain. Both ``atom`` and
    ``atom_singleton`` share domains and the MP2 partition within Löwdin
    atom groups. The latter builds a separate local interacting space (LIS)
    and CC correction for each target. Weak screening always retains orbital
    labels. ``system`` (alias ``molecule``) places all targets in one group
    and uses full molecular domains.
    """
    from .domain_orbitals import (
        DomainData, TargetOccupiedData, _reference_metric_space,
        _reference_pao_overlap_selection, _reference_pao_products, build_scf_data,
        prepare_primary,
    )
    from .weak_pairs import (
        _WeakScreenProducts, _fake_mol_with_traced_centers,
        _finish_weak_screen_reference, _multipole_orbital_data,
        _origin_zero_moments, pad_endpoint,
    )
    from .local_df import basis_kwargs, basis_identity, selection_auxbasis

    correlation_auxbasis = selection_auxbasis(mf, correlation_auxbasis)
    from ._solver_inputs import _integer_control
    mp2_laplace_points = _integer_control('mp2_laplace_points', mp2_laplace_points)

    thresholds, lno_cutoffs = _resolve_thresholds(preset, thresholds)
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

    # Use the same active space for the quadrature and the Boys rotation.
    overlap, fock = map(_host_array, build_scf_data(mf) if scf_data is None else scf_data)
    if numpy.iscomplexobj(overlap) or numpy.iscomplexobj(fock):
        raise NotImplementedError("Boys DLNO requires real overlap and Fock matrices")
    if not numpy.isfinite(overlap).all() or not numpy.isfinite(fock).all():
        raise ValueError("Boys overlap and Fock must be finite")
    active_occ, active_vir, projected_out = _extract_active_indices(mf, frozen)
    occupied, virtual = (
        _host_array(mf.mo_coeff)[:, indices] for indices in (active_occ, active_vir))
    if not active_occ.size or not active_vir.size:
        raise ValueError("Boys domains require active occupied and virtual spaces")
    from ._mp2_triples_quadrature import build_mp2_grid
    spectrum = _host_array(mf.mo_energy)
    selected_grid, grid_diagnostics = build_mp2_grid(
        spectrum[active_occ], spectrum[active_vir], grid=mp2_grid, points=mp2_laplace_points)

    with resource_profile.section('dlno.domain.selection.boys', reused=target_coeff is not None):
        targets = _host_array(
            (_build_boys_targets(mol, occupied, options, fock=fock)
             if options.get('method') == 'lambda_boys'
             else _build_boys_targets(mol, occupied, options))
            if target_coeff is None else target_coeff)
    if numpy.iscomplexobj(targets):
        raise NotImplementedError("Boys targets must be real")
    if (targets.shape != occupied.shape or not numpy.isfinite(targets).all()
            or not numpy.allclose(targets.T @ overlap @ targets, numpy.eye(active_occ.size),
                                  atol=1e-8, rtol=1e-8)):
        raise ValueError("Boys target columns must be an orthonormal active occupied frame")
    rotation = occupied.T @ overlap @ targets
    residual = targets - occupied @ rotation
    if (not numpy.allclose(rotation.T @ rotation, numpy.eye(active_occ.size), atol=1e-8, rtol=1e-8)
            or numpy.max(abs(residual)) > 1e-8):
        raise ValueError("Boys targets must span the active occupied space")
    groups = _validate_boys_target_groups(frag_lolist, active_occ.size)

    # Both paths produce the same projected atomic orbitals (PAOs). For a
    # gradient, keep the pullback through the projection and normalization.
    common = products = None
    if response is not None:
        common, pao_parent, products = response.prepare_reference(
            active_occ=active_occ, active_vir=active_vir, projected_out=projected_out,
            groups=groups, reference_coeff=targets.copy(),
            reference_coords=_host_array(mol.atom_coords()).copy(),
            lo_kwargs=options, pao_norm=thresholds.pao_norm)
        targets, pao_coeff = map(_host_array, (common.boys_coeff, common.pao_coeff))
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
        products = _WeakScreenProducts(
            pao_products, tuple(overlap_targets[:, group] for group in groups))

    with resource_profile.section('dlno.domain.selection.atom_support'):
        if boys_grouping == "system":
            physical_groups = (numpy.arange(len(groups), dtype=numpy.int32),)
        elif boys_grouping in ("atom", "atom_singleton"):
            physical_groups = _boys_atom_groups(mol, targets, groups, atom_reference=atom_reference)
        else:
            physical_groups = tuple(numpy.array([i], dtype=numpy.int32) for i in range(len(groups)))
        ao2pao = numpy.full(mol.nao, -1, dtype=numpy.int32)
        ao2pao[pao_parent] = numpy.arange(pao_parent.size)

        # Use record order from here on. The three BP cutoffs select PAO
        # centers, primary occupied support and the ED atom list, respectively.
        ordered = targets[:, [int(group[0]) for group in groups]]
        compact, primary_bp, tight = (
            get_bp_domain(mol, ordered, overlap, bp_thr=cutoff, atom_order="population")
            for cutoff in (thresholds.bpcompo, thresholds.bppdo, thresholds.bpedo))
        pao_bp = get_bp_domain(mol, pao_coeff, overlap, bp_thr=thresholds.bppdv)
        primary = get_primary_domain(mol, primary_bp, pao_bp, ao2pao)
        nfrag = len(groups)
        if full_domain:
            compact, primary_bp, tight, primary = [
                tuple(numpy.arange(mol.natm, dtype=numpy.int32) for _ in groups)
                for _ in range(4)]
            pao_bp = tuple(numpy.arange(mol.natm, dtype=numpy.int32)
                           for _ in range(pao_parent.size))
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

    # Start with primary spaces only. The pair screen below determines
    # strong partners and the slot of each target in its own ED.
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

            # Project the target onto the primary AO block D by solving
            # S_DD C_D = (S C)_D. Remove its retained span from the PAOs.
            ao = tools.ao_index_by_atom(mol, primary[i]).astype(numpy.int32)
            s22 = overlap[numpy.ix_(ao, ao)]
            raw_occ = numpy.linalg.solve(s22, overlap_targets[numpy.ix_(ao, group)])
            norm2 = numpy.einsum("ui,uv,vi->i", raw_occ, s22, raw_occ)
            norm_keep = numpy.where(norm2 > thresholds.metric_rank)[0].astype(numpy.int32)
            span_keep = empty
            weak_virtual = None
            if norm_keep.size:
                normalized = raw_occ[:, norm_keep] / numpy.sqrt(norm2[norm_keep])
                occ_span, span_keep = _reference_metric_space(
                    normalized, s22, thresholds.metric_rank)
                weak_virtual, weak_coeff = _reference_pao_overlap_selection(
                    mol, pao_coeff, ao2pao, overlap,
                    parent_atoms=primary_bp[i], support_atoms=primary_bp[i],
                    representation_atoms=primary[i], completeness_threshold=thresholds.bppdv,
                    overlap_threshold=thresholds.domain_pao, occupied_for_projection=occ_span,
                    metric_threshold=thresholds.metric_rank,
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
            fragments[i] = FragmentDomainSelection(
                i, group.copy(), None, empty, empty, empty, empty, empty, None,
                primary[i], ao, primary_bp[i], norm_keep, span_keep, weak_virtual, -1)
    del pao_preprojections, ao_moments

    if common is None:
        common = DomainData(
            overlap, fock, occupied, virtual, _host_array(mf.mo_energy)[active_occ],
            _host_array(mf.mo_energy)[active_vir], targets, pao_coeff,
            tuple(TargetOccupiedData(targets[:, group]) for group in groups))
    static = DomainSelections(
        frozen, thresholds, active_occ, active_vir, projected_out, pao_parent,
        ao2pao, groups, (None,) * nfrag, numpy.zeros((nfrag, nfrag), dtype=bool),
        tuple(fragments), lo_kwargs=options, target_reference_coeff=targets.copy(),
        target_reference_coords=_host_array(mol.atom_coords()).copy(),
        compact_bp_domain=compact, primary_bp_domain=primary_bp, tight_bp_domain=tight,
        pao_bp_domain=pao_bp, primary_domain=primary, pair_energy_model=model,
        boys_grouping=boys_grouping, domain_link=bool(domain_link), lno_cutoffs=lno_cutoffs,
        mp2_grid=selected_grid, mp2_grid_diagnostics=grid_diagnostics,
        physical_groups=tuple(tuple(int(i) for i in members) for members in physical_groups),
        correlation_basis_identity=(
            basis_identity(mf, correlation_auxbasis)
            if model == "exact" and correlation_auxbasis is not None else None))

    # The gradient path carries endpoint derivatives through screening.
    # Forward selection can reuse endpoints from the primary loop.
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

    # All members of a group share the same partner row. Linking can
    # enlarge the virtual support without adding occupied partners.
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
        remember(mf, static, common, verify_stationary=target_coeff is not None)
    return static


def _validate_reference(mf, frozen):
    if not isinstance(mf, RHF) or isinstance(mf, KohnShamDFT):
        raise NotImplementedError("Boys DLNO requires a restricted Hartree-Fock (RHF) reference")
    if any(isinstance(leaf, jax.core.Tracer)
           for leaf in jax.tree_util.tree_leaves((mf.mol, mf.mo_coeff))):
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
    if not all(numpy.isfinite(value).all()
               for value in (coeff, occ, energy, _host_array(mf.mol.atom_coords()))):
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


def _extract_active_indices(mf, frozen):
    """Return active occupied, active virtual and excluded PAO directions.

    The PAO projector removes all occupied and frozen virtual orbitals.
    """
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


# Boughton–Pulay atom selection

class _BPCompleteness:
    """Update the projected orbital norm as each atom joins the domain.

    For ``S_DD = L @ L.T``, completeness is the squared norm of the
    solution to ``L x = (S C)_D``. Appending one AO block requires only
    a Cholesky factorization of its Schur complement. If that fails,
    use a general solve on the full domain for all remaining steps.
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
    """Return the Boughton–Pulay atom list for each orbital column.

    Seed the domain with atoms whose absolute Mulliken population exceeds
    ``q_thr``. Add atoms until the projected orbital norm squared reaches
    ``bp_thr`` or the atom list is exhausted. Occupied domains grow by
    decreasing population. PAO domains grow by distance from the atom
    with largest population.

    ``mos`` has shape (nao, nmo) or (nao,). If ``atmlst`` restricts the
    candidates, the returned indices still refer to atoms in ``mol``.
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
        mos = mos.reshape(-1, 1)
    assert mos.ndim == 2
    nao, nmo = mos.shape
    assert nao == mol.nao

    aoslices = mol.aoslice_by_atom()[:, 2:]
    bp_atmlst = []

    s1e = numpy.asarray(s1e)
    # Gross AO populations C_ui (S C)_ui for all orbitals at once.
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


def get_primary_domain(mol, lmo_bp_domain, pao_bp_domain, ao2pao_map=None):
    """Extend each occupied BP domain by the BP domains of its PAOs.

    A negative entry in ``ao2pao_map`` marks an AO discarded after projection.
    """
    if ao2pao_map is None:
        ao2pao_map = numpy.arange(mol.nao)

    nocc = len(lmo_bp_domain)
    aoslices = mol.aoslice_by_atom()[:, 2:]
    pd_atmlst = []

    for i in range(nocc):
        _atms = numpy.empty((0,), dtype=numpy.int32)
        for a in lmo_bp_domain[i]:
            _tmp = ao2pao_map[slice(*aoslices[a])]
            pao_idx = _tmp[_tmp >= 0]
            _atms = numpy.union1d(
                _atms, _union_index_lists([pao_bp_domain[index] for index in pao_idx]))
        pd_atmlst.append(numpy.union1d(lmo_bp_domain[i], _atms))

    return tuple(numpy.asarray(atoms, dtype=numpy.int32) for atoms in pd_atmlst)


def atom_distance(mol, atmlst=None):
    """Pairwise distances in bohr, in the order of the supplied atom indices."""
    if atmlst is None:
        atmlst = numpy.arange(mol.natm)
    coords = numpy.asarray(mol.atom_coords())[numpy.asarray(atmlst)].reshape(-1, 3)
    diff = coords[:, None, :] - coords[None, :, :]
    return numpy.linalg.norm(diff, axis=-1)


def _union_index_lists(arrays):
    arrays = [numpy.asarray(array, dtype=numpy.int32).reshape(-1) for array in arrays]
    return (numpy.unique(numpy.concatenate(arrays)).astype(numpy.int32)
            if arrays else numpy.zeros(0, dtype=numpy.int32))


# Orbital pair scores and occupied domain membership

def _group_domain_mask(orbital_mask, groups):
    """Share the union of partner orbitals within each target group.

    If i and k share a group and only k has a strong pair with j, target
    i also includes j. Target j can still exclude i. This directionality
    determines whether the weak correction supplies half or all of a pair.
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


def _exact_boys_pair_scores(mf, common, static, *, correlation_auxbasis=None):
    """Compute exact opposite-spin MP2 scores for screening.

    For one virtual pair (a, b), contract the auxiliary index of ``lov[P,i,a]``
    to get (ia|jb). Divide by ε_i + ε_j − ε_a − ε_b in the canonical basis,
    then rotate both occupied indices of the integrals and amplitudes into
    target order. The directed score includes a spin factor of two. Sum both
    orientations for distinct targets and count the diagonal once.
    """
    pt = dfmp2.MP2(mf, frozen=static.frozen)
    eris = pt.ao2mo()
    nocc, nvir = int(pt.nocc), int(pt.nmo - pt.nocc)
    from .local_df import can_reuse_scf_df
    if correlation_auxbasis is None or can_reuse_scf_df(mf, correlation_auxbasis):
        lov = pt.loop_ao2mo(eris.mo_coeff, nocc, with_t2=False)
    else:
        from pyscfad.lno.df import get_local_Lov
        lov = get_local_Lov(mf, eris.mo_coeff, nocc, numpy.arange(mf.mol.natm),
                            integral_direct=True, correlation_auxbasis=correlation_auxbasis)
    lov = numpy.asarray(lov).reshape(-1, nocc, nvir)
    rotation = (numpy.asarray(common.occupied_coeff).T @ numpy.asarray(common.s1e)
                @ numpy.asarray(common.boys_coeff))
    rotation = rotation[:, [int(labels[0]) for labels in static.frag_lolist]]
    energies = numpy.asarray(eris.mo_energy)
    gaps = energies[:nocc, None] - energies[None, nocc:]
    directed = numpy.zeros((rotation.shape[1],) * 2)
    for a in range(nvir):
        for b in range(nvir):
            integrals = lov[:, :, a].T @ lov[:, :, b]
            denominator = gaps[:, a, None] + gaps[None, :, b]
            if numpy.any(numpy.abs(denominator) < 1e-14):
                raise ValueError("an MP2 energy denominator is zero")
            target_integrals = rotation.T @ integrals @ rotation
            target_amplitudes = rotation.T @ (integrals / denominator) @ rotation
            directed += target_integrals * target_amplitudes
    directed *= 2
    physical = directed + directed.T
    numpy.fill_diagonal(physical, numpy.diag(directed))
    return physical


def _link_compact_domains(compact, strength, forced, strong, threshold):
    """Link compact domains that share at least two atoms, transitively.

    For eligible components, promote pairs in ``strong`` in place using the
    tighter cutoff. Return the members that contribute virtual support.
    """
    # Each BP list contains distinct atom indices. The product counts shared atoms.
    sizes = numpy.array([len(atoms) for atoms in compact])
    atoms = numpy.concatenate(compact).astype(numpy.intp, copy=False)
    incidence = csr_matrix((numpy.ones(atoms.size, dtype=numpy.int32), atoms,
                            numpy.r_[0, sizes.cumsum()]),
                           shape=(len(compact), int(atoms.max(initial=-1)) + 1))
    _, labels = connected_components((incidence @ incidence.T) >= 2, directed=False)
    linked_members = {}
    for label in numpy.flatnonzero(numpy.bincount(labels) > 1):
        members = numpy.flatnonzero(labels == label)
        block = numpy.ix_(members, members)
        internal = strength[block]
        # Keep component eligibility fixed at the normal cutoff throughout a sweep.
        if numpy.any((internal <= 1e-5) & ~forced[block]):
            strong[block] |= internal > threshold / 100
            for member in members:
                linked_members[member] = members
    return linked_members


class _PairScreen(NamedTuple):
    pair_energy: numpy.ndarray
    weak_energy: numpy.ndarray
    forced: numpy.ndarray
    strong_pairs: numpy.ndarray  # symmetric, before target grouping
    domain_mask: numpy.ndarray   # directed, after target grouping
    linked_members: dict


def _screen_pair_response(endpoints, static, mask, response):
    """Differentiate the missing shares of pairs after target grouping.

    Weight each pair energy and both endpoint cotangents by the same
    fraction. Accumulate by target so each endpoint needs one pullback.
    """
    from .scf_response import add_cotangent
    from .weak_pairs import pair_energy_and_grad, weak_pair_indices, weak_pair_weight
    order = static.thresholds.multipole_order
    selected = SimpleNamespace(strong_mask=mask, fragments=static.fragments)
    pairs = weak_pair_indices(selected)
    accumulated = {}
    xp = numpy
    energy = xp.zeros(())
    with resource_profile.section('dlno.domain.screen_pair_value_and_grad'):
        for left, right in pairs:
            weight = weak_pair_weight(selected, left, right)
            value, bars = pair_energy_and_grad(endpoints[left], endpoints[right], order)
            energy += weight * value
            for index, bar in zip((left, right), bars):
                bar = jax.tree_util.tree_map(lambda x: weight * x, bar)
                accumulated[index] = (
                    bar if index not in accumulated
                    else jax.tree_util.tree_map(add_cotangent, accumulated[index], bar))
            jax.block_until_ready((energy, accumulated))
    response.update(pairs=pairs, energy=xp.real(energy), endpoint_bars=accumulated)


def screen_pairs(mf, common, static, model='multipole', full_domain=False, **kwargs):
    """Return the pair scores, weak estimates, forced pairs and raw strong pairs."""
    return screen_pair_domains(mf, common, static, model, full_domain, **kwargs)[:4]


def screen_pair_domains(mf, common, static, model='multipole', full_domain=False,
                        *, prepared_endpoints=None, _products_preparation=None, _products=None,
                        _pair_response=None, correlation_auxbasis=None, _reference_endpoints=None,
                        _primary_preparations=None):
    """Classify pairs and form the membership masks used by both energies and forces.

    The symmetric pair scores determine which pairs are strong. The final
    directed domain mask determines the weak correction, even when exact
    scores replace multipoles for the classification.

    In a gradient evaluation, ``prepared_endpoints`` collects each endpoint
    and its orbital pullback for ``weak_pair_energy_and_grad``. The optional
    ``_primary_preparations`` transfer pullbacks from primary selection.
    ``_pair_response`` receives the weak energy and endpoint cotangents
    computed with the final mask. All belong to the current reference.

    Energy calculations can instead reuse ``_reference_endpoints`` from
    the primary spaces. These contain only numerical values.
    """
    from .weak_pairs import (
        _cached_weak_screen_products, _fake_mol_with_traced_centers, _forward_weak_screens,
        _host_fixed_preprojection, _host_products, _multipole_orbital_data,
        _multipole_pair_energy, _origin_zero_moments, _prepare_weak_endpoint,
        _weak_endpoint_from_screen, _weak_pao_preprojection_key,
        build_weak_multipole_screen, pad_endpoint,
    )

    model = str(model).lower().replace('_', '-')
    if _reference_endpoints is not None and prepared_endpoints is not None:
        raise ValueError('reference endpoints cannot replace response replay')
    if _primary_preparations is not None and prepared_endpoints is None:
        raise ValueError('primary response preparations require prepared endpoints')
    if model not in ('multipole', 'multipole-os', 'os-multipole', 'exact', 'all', 'all-strong'):
        raise ValueError(f"unsupported Boys pair energy model {model!r}")
    if prepared_endpoints is not None:
        prepared_endpoints.clear()
    if _pair_response is not None:
        if prepared_endpoints is None:
            raise ValueError('pair response requires prepared screening endpoints')
        _pair_response.clear()
        xp = numpy
        _pair_response.update(pairs=(), energy=xp.zeros(()), endpoint_bars={})
    nfrag = len(static.fragments)
    if full_domain or static.thresholds.pair_energy <= 0 or model in ('all', 'all-strong'):
        strong = numpy.ones((nfrag, nfrag), dtype=bool)
        return _PairScreen(numpy.zeros((nfrag, nfrag)), numpy.zeros((nfrag, nfrag)),
                           strong.copy(), strong, strong, {})
    order = static.thresholds.multipole_order
    if _reference_endpoints is not None:
        if set(_reference_endpoints) != set(range(nfrag)):
            raise ValueError('reference endpoints must cover every fragment')
        endpoints = [_reference_endpoints[index] for index in range(nfrag)]
    elif prepared_endpoints is None:
        endpoints = [None] * nfrag
        products = _products if _products_preparation is None else _products_preparation[0]
        for index, screen in _forward_weak_screens(common, static, range(nfrag), products=products):
            if screen is None:
                screen = build_weak_multipole_screen(common, static, index)
            if screen is not None:
                endpoints[index] = pad_endpoint(_multipole_orbital_data(
                    mf.mol, screen, static.fragments[index].primary_atoms, order))
    else:
        endpoints = [None] * nfrag
        supports, pao_preparations = {}, {}
        products_preparation = _products_preparation
        if products_preparation is None and _products is not None:
            products_preparation = _cached_weak_screen_products(common, _products)
        for index, fragment in enumerate(static.fragments):
            if fragment.weak_virtual is not None:
                atoms = tuple(int(atom) for atom in fragment.primary_atoms)
                supports.setdefault(atoms, []).append(index)
        for atoms, indices in supports.items():
            # Share AO operators across all targets on this ordered support.
            # Release the raw moments before moving to a different support.
            fake_mol = _fake_mol_with_traced_centers(mf.mol, atoms)
            ao_moments = _origin_zero_moments(fake_mol, max(1, order - 1))
            for index in indices:
                if _primary_preparations is not None and index in _primary_preparations:
                    linearization = _primary_preparations.pop(index)
                    endpoint = _weak_endpoint_from_screen(
                        mf, linearization[0], static, index, ao_moments=ao_moments)
                    prepared_endpoints[index] = endpoint, linearization
                    endpoints[index] = pad_endpoint(endpoint)
                    del endpoint, linearization
                    continue
                fragment = static.fragments[index]
                key = _weak_pao_preprojection_key(fragment)
                preparation = {}
                if key is not None:
                    if products_preparation is None:
                        products_preparation = _host_products(common)
                    if key not in pao_preparations:
                        pao_preparations[key] = _host_fixed_preprojection(
                            common, products_preparation[0].pao, fragment)
                    preparation['pao_preparation'] = pao_preparations[key]
                    preparation['products_preparation'] = products_preparation
                prepared_endpoints[index] = _prepare_weak_endpoint(
                    mf, common, static, index, ao_moments=ao_moments, **preparation)
                endpoints[index] = pad_endpoint(prepared_endpoints[index][0])
            del ao_moments, fake_mol
        pao_preparations.clear()

    # Evaluate each unordered pair once. Close pairs and pairs without
    # both endpoints must be included in the explicit domain calculation.
    weak = numpy.zeros((nfrag, nfrag))
    forced = numpy.eye(nfrag, dtype=bool)
    coordinates = numpy.asarray(mf.mol.atom_coords())
    for left in range(nfrag):
        for right in range(left):
            atoms_left = static.frag_atmlist[left]
            atoms_right = static.frag_atmlist[right]
            if atoms_left is None or len(atoms_left) == 0:
                atoms_left = static.compact_bp_domain[left]
            if atoms_right is None or len(atoms_right) == 0:
                atoms_right = static.compact_bp_domain[right]
            separation = numpy.linalg.norm(
                coordinates[numpy.asarray(atoms_left), None, :]
                - coordinates[None, numpy.asarray(atoms_right), :],
                axis=-1).min()
            if (endpoints[left] is None or endpoints[right] is None
                    or separation < static.thresholds.near_pair_distance):
                forced[left, right] = forced[right, left] = True
                continue
            value = float(_multipole_pair_energy(endpoints[left], endpoints[right], order))
            if not numpy.isfinite(value):
                raise RuntimeError(
                    f"nonfinite Boys screening pair estimate for targets {left}, {right}")
            weak[left, right] = weak[right, left] = value
    from .local_df import basis_kwargs
    exact = (_exact_boys_pair_scores(mf, common, static, **basis_kwargs(correlation_auxbasis))
             if model == 'exact' else None)
    pair = exact if exact is not None else weak
    strength = numpy.abs(pair)
    threshold = static.thresholds.pair_energy
    strong = (strength > threshold) | forced
    linked_members = {}
    if getattr(static, 'domain_link', False):
        linked_members = _link_compact_domains(
            static.compact_bp_domain, strength, forced, strong, threshold)
    strong = strong | strong.T
    numpy.fill_diagonal(strong, True)
    mask = strong
    if getattr(static, 'boys_grouping', 'singleton') in ('atom', 'atom_singleton'):
        mask = _group_domain_mask(strong, static.physical_groups)
    if _pair_response is not None:
        _screen_pair_response(endpoints, static, mask, _pair_response)
    return _PairScreen(pair, weak, forced, strong, mask, linked_members)


# Reuse within one gradient calculation

class SelectionResponse:
    """Pass live orbital and weak-pair derivatives from selection to the driver.

    A callback can try several selections. Preparing a new one drops the
    previous work. Only the final object passed to ``bind`` can be consumed
    by ``take``, which releases the reference even if the selection differs.
    """

    def __init__(self, mf, scf_data, scf_data_pullback):
        self.mf = mf
        self.scf_data = scf_data
        self.scf_data_pullback = scf_data_pullback
        self.reset()

    def reset(self):
        """Release work from a previous selection without detaching its owner."""
        self.common = self.common_pullback = self.pending = self.static = None
        self.products_preparation = None

    def matches_reference(self, reference):
        """A callback may deliberately select a different numerical reference."""
        for name in ('mo_coeff', 'mo_energy', 'mo_occ'):
            if not numpy.array_equal(getattr(reference, name), getattr(self.mf, name)):
                return False
        for name in ('_atm', '_bas', '_env'):
            if not numpy.array_equal(getattr(reference.mol, name), getattr(self.mf.mol, name)):
                return False
        return numpy.array_equal(reference.mol.atom_coords(), self.mf.mol.atom_coords())

    def prepare(self, static):
        """Rebuild the shared orbitals and their pullback for a fixed plan."""
        from . import domain_mp2
        self.reset()
        with resource_profile.section('dlno.domain.common_prepare'):
            self.common, self.common_pullback = domain_mp2._build_common_with_pullback(
                self.mf, static, self.scf_data, self.scf_data_pullback)
            jax.block_until_ready(self.common)
        return self.common

    def prepare_reference(self, **options):
        """Share one live Boys/PAO reference with concrete domain selection."""
        from .domain_orbitals import _build_selection_reference
        from .scf_response import add_cotangent
        from .weak_pairs import _cached_weak_screen_products
        self.reset()
        with resource_profile.section('dlno.domain.common_prepare'):
            common, construction_pullback, auxiliary = jax.vjp(
                partial(_build_selection_reference, **options),
                self.mf, self.scf_data, has_aux=True)
            parents, products = auxiliary
            jax.block_until_ready((common, products))
            # Keep the SCF pullback alive after take() releases self.mf.
            data_pullback = self.scf_data_pullback

            def common_pullback(common_bar):
                direct, data_bar = construction_pullback(common_bar)
                if data_pullback is None:
                    return direct, data_bar
                via_data, = data_pullback(data_bar)
                return (jax.tree_util.tree_map(add_cotangent, direct, via_data),)

            self.common, self.common_pullback = common, common_pullback
            self.products_preparation = _cached_weak_screen_products(common, products)
        return common, parents, products

    def complete_weak(self, static, strong, prepared_endpoints, pair_response=None):
        """Apply endpoint pullbacks and retain the weak result for the driver."""
        from .weak_pairs import weak_pair_indices, weak_pair_energy_and_grad
        selected = replace(static, strong_mask=strong)
        pairs = tuple(weak_pair_indices(selected))
        if pairs:
            with resource_profile.section('dlno.domain.selection_weak_response'):
                result = weak_pair_energy_and_grad(
                    self.mf, self.common, selected, pairs=pairs,
                    prepared_endpoints=prepared_endpoints, _grouped_ao_response=True,
                    _prepared_pairs=pair_response)
                jax.block_until_ready(result)
            self.pending = (pairs, result)
        prepared_endpoints.clear()
        if pair_response is not None:
            pair_response.clear()
        self.products_preparation = None

    def bind(self, static):
        self.static = static

    def take(self, static):
        """Transfer work only for the exact final selection, at most once."""
        result = ((self.common, self.common_pullback, self.pending)
                  if static is self.static and self.common is not None else None)
        self.reset()
        self.mf = self.scf_data = self.scf_data_pullback = None
        return result


# Reuse between selection and energy evaluation

# Weak references let either owner release the last numerical preparation.
_latest = None
_STANDARD_OPERATOR_MODULES = frozenset((
    'pyscf.scf.hf', 'pyscfad.scf.hf', 'pyscf.df.df', 'pyscfad.df.df',
    'pyscfad.df.df_jk', 'pyscf.gto.mole', 'pyscfad.gto.mole',
))


def _molecular_state(mol):
    if mol is None:
        return None
    return ({name: getattr(mol, name, None) for name in (
        '_atm', '_bas', '_env', '_basis', 'basis', 'cart', 'charge', 'spin',
        'ecp', '_ecp', '_ecpbas', 'pseudo', '_pseudo', 'coords', 'exp',
        'ctr_coeff', 'r0', 'nucmod', 'nucprop')}, mol.atom_coords())


def _source_state(source):
    if source is None:
        return ('none',), None
    if isinstance(source, jax.Array):
        return ('array', id(source), source.shape, str(source.dtype)), weakref.ref(source)
    if isinstance(source, (str, bytes, os.PathLike)):
        path = os.path.realpath(source)
        stat = os.stat(path)
        return ('file', path, stat.st_dev, stat.st_ino, stat.st_size,
                stat.st_mtime_ns, stat.st_ctime_ns), None
    # Sampling a writable NumPy CDERI would silently miss in-place edits.
    # Read-only views also have potentially writable aliases. Never scan or
    # copy a multi-gigabyte integral buffer just to enable this optimization.
    raise TypeError('mutable or unsupported integral source')


def _state(mf, static):
    """Fingerprint inputs to the orbital and weak-pair preparation.

    Hash small numerical data and track the identity and lifetime of large
    integral sources and operators. An unsupported input disables reuse.
    """
    from ._checkpoint import scientific_digest
    fitting = mf.with_df
    if getattr(mf, '_sgx_backend', None) is not None:
        raise TypeError('SGX preparation has a separate mutable backend')
    # Changes to decorated SCF operators can change Fock even when orbitals,
    # basis descriptors and the fitting source remain numerically identical.
    methods, method_refs = [], []
    auxiliary = getattr(fitting, 'auxmol', None)
    integral_methods = ('intor', 'intor_symmetric', 'atom_coords')
    for owner, names in ((mf, ('get_fock', 'get_ovlp', 'get_hcore', 'get_veff',
                              'make_rdm1', 'get_jk', 'get_j', 'get_k')),
                         (fitting, ('get_jk', 'loop', 'build', '_get_cderi_source')),
                         (mf.mol, integral_methods), (auxiliary, integral_methods)):
        if owner is None:
            continue
        for name in names:
            method = getattr(owner, name, None)
            if method is None:
                continue
            function = getattr(method, '__func__', method)
            if getattr(function, '__module__', None) not in _STANDARD_OPERATOR_MODULES:
                # Decorated references (QMMM, external fields, etc.) can depend
                # on extra mutable state beyond the ordinary RHF/DF inputs.
                raise TypeError('unsupported decorated scientific operator')
            if (name in vars(owner)
                    and function is not getattr(type(owner), name, None)):
                # Arbitrary closures can change captured numerical inputs
                # without replacing themselves. Their state is not attestable.
                raise TypeError('custom instance SCF/DF operator')
            methods.append((name, id(function)))
            method_refs.append(weakref.ref(function))
    get_source = getattr(fitting, '_get_cderi_source', None)
    source = get_source() if get_source is not None else fitting._cderi
    source_state, source_ref = _source_state(source)
    eri_state, eri_ref = _source_state(getattr(mf, '_eri', None))
    identities = (id(mf.mol), id(fitting), id(auxiliary))
    state = (
        static, identities, tuple(methods),
        {name: getattr(mf, name, None) for name in (
            'mo_coeff', 'mo_energy', 'mo_occ', 'level_shift', 'damp',
            'direct_scf', 'direct_scf_tol', 'only_dfj')},
        _molecular_state(mf.mol),
        {name: getattr(fitting, name, None) for name in (
            'auxbasis', 'incore', 'linear_dep_threshold', '_dataname',
            '_prefer_cderi_to_save')},
        _molecular_state(auxiliary),
        source_state, eri_state,
    )
    references = (source_ref, eri_ref, weakref.ref(mf.mol), weakref.ref(fitting),
                  None if auxiliary is None else weakref.ref(auxiliary), *method_refs)
    return scientific_digest(state), references


@dataclass
class _Preparation:
    mf: object
    static: object
    digest: str
    sources: tuple
    common: object
    weak: tuple


def _discard(owner):
    global _latest
    if _latest is not None and (owner is _latest.mf or owner is _latest.static):
        _latest = None


def remember(mf, static, common, *, verify_stationary=False):
    """Keep one immutable numerical preparation for its exact living owners."""
    from ._checkpoint import RestartSerializationError
    global _latest
    _latest = None
    # Detached selection callbacks already have a driver-owned response path.
    if hasattr(mf, '_dlno_selection_response'):
        return
    try:
        digest, sources = _state(mf, static)
        owners = weakref.ref(mf, _discard), weakref.ref(static, _discard)
    except (TypeError, ValueError, OSError, RestartSerializationError):
        return
    if verify_stationary and common.boys_coeff.shape[1] > 1:
        # Supplied targets may still move when refined. Check the replay
        # frame with the existing overlap and Fock matrices before reuse.
        from .localization import _rebuild_boys_targets
        try:
            refined = _rebuild_boys_targets(
                mf, common.occupied_coeff, static, fock=common.fock)
        except (RuntimeError, ValueError):
            # Optional reuse must not move a replay-only error into selection.
            return
        if not numpy.allclose(refined, common.boys_coeff, atol=1e-12, rtol=0.):
            return
    from .weak_pairs import weak_pair_indices, weak_pair_weight
    pairs = tuple(weak_pair_indices(static))
    weak = sum((weak_pair_weight(static, left, right)
                * static.weak_pair_energy[left, right] for left, right in pairs), 0.)

    # Copies detach supplied target frames and NumPy-backed reference arrays.
    # Read-only leaves prevent accidental in-place mutation between calls.
    def snapshot(value):
        result = numpy.array(jax.device_get(value), copy=True)
        result.flags.writeable = False
        return result

    common = jax.tree_util.tree_map(snapshot, common)
    _latest = _Preparation(*owners, digest, sources, common, (pairs, weak))


def lookup(mf, static):
    """Reuse only exact identities with unchanged small scientific inputs."""
    from ._checkpoint import RestartSerializationError
    receipt = _latest
    if receipt is None or receipt.mf() is not mf or receipt.static() is not static:
        return None
    if any(source is not None and source() is None for source in receipt.sources):
        return None
    try:
        digest, _ = _state(mf, static)
    except (TypeError, ValueError, OSError, RestartSerializationError):
        return None
    if digest != receipt.digest:
        return None
    return receipt.common, receipt.weak
