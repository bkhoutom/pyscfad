"""Multipole correction for pairs omitted from one or both MP2 domains.

Each Boys orbital defines a primary-domain screen. Contracting it with AO
moments gives a compact endpoint shared by all pairs involving that orbital.
The pair sum uses half the unordered pair energy per missing direction.

NumPy and SciPy supply explicit pullbacks for real orbitals. A bar denotes
a derivative in the real Frobenius inner product. Sum bars over pairs before
propagating through each endpoint to the orbital and AO integral derivatives.
"""
from collections import Counter
from dataclasses import replace
from functools import partial
import gc
from typing import NamedTuple

import jax
import numpy as np
import scipy.linalg as scipy_linalg

from pyscfad.lib import _multipole_numpy
from pyscfad.lib._cartesian_moments import cartesian_components
from pyscfad.lib._compilation_cache import configure_compilation_cache
from pyscfad.lib._multipole import endpoint_matches_reference, crop_endpoint_cotangent
from pyscfad.lib._threading import blas_threads
from pyscfad.lno.lno_base import SEMICANONICAL_DEG_THRESH
from pyscfad.lno.tools import fake_mol_by_atom
from pyscfad.tools import resource_profile

from ._selection import FixedPAOSubspaceSelection, _PAO_ORTH_THRESHOLD

_MOMENT_SLAB_BYTES = 32 * 1024**2


class WeakScreen(NamedTuple):
    """One normalized Boys target and its semicanonical virtual space.

    Coefficients have shape (nao, 1) and (nao, nvir) in the primary AO
    basis. Energies have shape (1,) and (nvir,) in Hartree.
    """

    occupied_energy: object
    occupied_coeff: object
    virtual_energy: object
    virtual_coeff: object


class _SharedPAOPullback(NamedTuple):
    """Target pullback and the PAO and overlap pullbacks shared across targets."""

    target_pullback: object
    preprojection_pullback: object
    products_pullback: object = None
    occupied_index: int | None = None


class _WeakScreenProducts(NamedTuple):
    """PAO products (P.T @ S @ P, S @ P) and one S @ C_occ per fragment."""

    pao: object
    occupied: tuple


class _WeakProductsPullback(NamedTuple):
    """Shared pullback and shapes needed to allocate its input bars."""

    pullback: object
    shapes: object


# Metric orthonormalization and occupied-space projection

def _host_require_supported(*trees):
    """Weak-pair APIs accept concrete real float64 inputs and explicit VJPs."""
    for tree in trees:
        for value in jax.tree.leaves(tree):
            if isinstance(value, jax.core.Tracer):
                raise TypeError('Weak pairs use an explicit NumPy/SciPy pullback; '
                                'call weak_pair_energy_and_grad instead of JAX AD')
            dtype = getattr(value, 'dtype', None)
            if dtype is not None and np.dtype(dtype).kind in 'fc' and dtype != np.float64:
                raise TypeError('Weak pairs require real float64 inputs')


def _host_zeros(tree):
    return jax.tree.map(np.zeros_like, tree)


def _host_sym(x):
    return (x + x.T) * .5


def _host_keep(values, threshold):
    if not np.isfinite(values).all():
        raise RuntimeError('nonfinite primary-space selection spectrum')
    return np.flatnonzero(values > threshold).astype(np.int32)


def _host_eigh(matrix, deg_thresh=1e-9):
    """Solve the symmetric eigenproblem with identity metric.

    The pullback omits eigenvector rotations within the degeneracy threshold.
    """
    if not len(matrix):
        return ((np.zeros(0, dtype=matrix.dtype), np.zeros_like(matrix)),
                lambda eb, ub: np.zeros_like(matrix))
    values, vectors = scipy_linalg.eigh(
        _host_sym(matrix), np.eye(len(matrix)), driver='gvd', check_finite=False)

    def pullback(values_bar, vectors_bar):
        gaps = values[None, :] - values[:, None]
        factor = np.zeros_like(gaps)
        np.divide(1., gaps, out=factor, where=np.abs(gaps) > deg_thresh)
        inner = factor * (vectors.T @ vectors_bar)
        inner[np.diag_indices_from(inner)] += values_bar
        return _host_sym(vectors @ inner @ vectors.T)

    return (values, vectors), pullback


def _host_normalize(coeff, overlap):
    """For C.T S C = L L.T, return Q = C L^{-T} and its pullback to C and S."""
    metric = _host_sym(coeff.T @ overlap @ coeff)
    lower = scipy_linalg.cholesky(metric, lower=True, check_finite=False)
    value = scipy_linalg.solve_triangular(lower, coeff.T, lower=True, check_finite=False).T

    def pullback(bar):
        cbar = scipy_linalg.solve_triangular(
            lower.T, bar.T, lower=False, check_finite=False).T
        lbar = -cbar.T @ value
        phi = np.tril(lower.T @ lbar)
        phi[np.diag_indices_from(phi)] *= .5
        gbar = scipy_linalg.solve_triangular(
            lower.T, _host_sym(phi), lower=False, check_finite=False)
        gbar = scipy_linalg.solve_triangular(
            lower.T, gbar.T, lower=False, check_finite=False).T
        cbar += overlap @ coeff @ gbar.T + overlap.T @ coeff @ gbar
        return cbar, coeff @ gbar @ coeff.T

    return value, pullback


def _host_metric_space(coeff, overlap, threshold, keep=None):
    """Orthonormalize the retained span with fixed metric eigenvalue indices.

    At full rank, Cholesky normalization suffices. After truncation the
    retained subspace also moves, so differentiate its eigenvectors.
    """
    if coeff.shape[1] == 0:
        return (coeff, lambda bar: (np.zeros_like(coeff), np.zeros_like(overlap)),
                np.empty(0, int))
    if keep is None or not np.array_equal(keep, np.arange(coeff.shape[1])):
        (values, vectors), eig_pb = _host_eigh(coeff.T @ overlap @ coeff)
        labels = _host_keep(values, threshold) if keep is None else np.asarray(keep)
    else:
        labels = np.asarray(keep)
    if not len(labels):
        return (coeff[:, :0], lambda bar: (np.zeros_like(coeff), np.zeros_like(overlap)),
                labels)
    if np.array_equal(labels, np.arange(coeff.shape[1])):
        value, pb = _host_normalize(coeff, overlap)
        return value, pb, labels
    rotation = vectors[:, labels]
    value, norm_pb = _host_normalize(coeff @ rotation, overlap)

    def pullback(bar):
        retained_bar, sbar = norm_pb(bar)
        vbar = np.zeros_like(vectors)
        vbar[:, labels] = coeff.T @ retained_bar
        gbar = eig_pb(np.zeros_like(values), vbar)
        cbar = (retained_bar @ rotation.T
                + overlap @ coeff @ gbar.T + overlap.T @ coeff @ gbar)
        return cbar, sbar + coeff @ gbar @ coeff.T

    return value, pullback, labels


def _host_project_out(occupied, candidate, overlap):
    """Apply I - C C.T S and return its pullback for S-orthonormal occupied C."""
    projection = occupied.T @ overlap @ candidate
    result = candidate - occupied @ projection

    def pullback(bar):
        pbar = -occupied.T @ bar
        return (-bar @ projection.T + overlap @ candidate @ pbar.T,
                bar + overlap.T @ occupied @ pbar,
                occupied @ pbar @ candidate.T)

    return result, pullback


# Primary-domain PAOs and orbital screens

def _host_products(common, cached=None):
    """Build the overlap products once and share their pullback across targets."""
    _host_require_supported(common)
    s, p = np.asarray(common.s1e), np.asarray(common.pao_coeff)
    targets = tuple(np.asarray(x.boys_coeff) for x in common.fragment_occupied_data)
    combined = np.concatenate(targets, axis=1) if targets else None
    offsets = np.cumsum([x.shape[1] for x in targets[:-1]])
    if cached is None:
        sp = s @ p
        occupied = tuple(np.split(s @ combined, offsets, axis=1)) if targets else ()
        value = _WeakScreenProducts((p.T @ sp, sp), occupied)
    else:
        value = jax.tree.map(np.asarray, cached)
        sp = value.pao[1]

    def pullback(bar):
        (gbar, spbar), target_bars = bar
        zbar = p @ gbar + spbar
        pbar = sp @ gbar.T + s.T @ zbar
        sbar = zbar @ p.T
        target_result = ()
        if targets:
            combined_bar = np.concatenate(target_bars, axis=1)
            sbar += combined_bar @ combined.T
            target_result = tuple(np.split(s.T @ combined_bar, offsets, axis=1))
        common_bar = _host_zeros(common)
        # NamedTuple replacement needs the original JAX field name.
        target_tree = tuple(
            x._replace(iao_coeff=b)
            for x, b in zip(common_bar.fragment_occupied_data, target_result))
        return (common_bar._replace(s1e=sbar, pao_coeff=pbar,
                                    fragment_occupied_data=target_tree),)

    shapes = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), value)
    return value, _WeakProductsPullback(pullback, shapes)


def _host_preprojection(common, product_values, *, columns, support, ao,
                        thresholds=None, selection=None, completeness_threshold=None):
    """Select PAOs before removing any individual occupied target.

    Filter the parent PAOs by their Gram spectrum and overlap with the
    support AOs. Express the retained directions on the primary AOs
    (``ao``) and test their squared S norms for completeness. A saved
    selection fixes the three index sets while the orbitals still respond.
    """
    _host_require_supported(common)
    s, p = np.asarray(common.s1e), np.asarray(common.pao_coeff)
    gram_all, sp = map(np.asarray, product_values)
    columns, support, ao = map(np.asarray, (columns, support, ao))
    gram = _host_sym(gram_all[np.ix_(columns, columns)])
    (e, u), gram_pb = _host_eigh(gram, _PAO_ORTH_THRESHOLD)
    canonical = (_host_keep(e, _PAO_ORTH_THRESHOLD)
                 if selection is None else selection.canonical_keep)
    empty = np.empty(0, dtype=np.int32)

    def empty_pb(bar):
        return _host_zeros(common), (np.zeros_like(gram_all), np.zeros_like(sp))

    if not len(canonical):
        return np.zeros((len(ao), 0)), empty_pb, (canonical, empty, empty)
    transform, norm_pb = _host_normalize(u[:, canonical], gram)
    a = sp[np.ix_(support, columns)]
    rhs = a @ transform
    ss = s[np.ix_(support, support)]
    lu = scipy_linalg.lu_factor(ss, check_finite=False)
    projected = scipy_linalg.lu_solve(lu, rhs, check_finite=False)
    (e2, rotation_all), overlap_pb = _host_eigh(rhs.T @ projected, _PAO_ORTH_THRESHOLD)
    overlap_keep = (_host_keep(e2, thresholds.domain_pao)
                    if selection is None else selection.overlap_keep)
    if not len(overlap_keep):
        return np.zeros((len(ao), 0)), empty_pb, (canonical, overlap_keep, empty)
    rotation = rotation_all[:, overlap_keep]

    # Full AO replay uses the PAOs directly. Matching supports reuse the first solve.
    same = np.array_equal(support, ao)
    full = selection is not None and np.array_equal(ao, np.arange(len(s)))
    rep = sp[np.ix_(ao, columns)]
    rep_lu = None
    if full:
        candidate = p[:, columns] @ (transform @ rotation)
    elif same:
        candidate = projected @ rotation
        candidate_rhs = rhs @ rotation
    else:
        candidate_rhs = rep @ (transform @ rotation)
        rep_lu = scipy_linalg.lu_factor(s[np.ix_(ao, ao)], check_finite=False)
        candidate = scipy_linalg.lu_solve(rep_lu, candidate_rhs, check_finite=False)
    if selection is None:
        threshold = (thresholds.bp_pao if completeness_threshold is None
                     else completeness_threshold)
        complete = _host_keep(np.sum(candidate * candidate_rhs, axis=0), threshold)
    else:
        complete = selection.completeness_keep
    value = candidate[:, complete]

    def pullback(bar):
        candidate_bar = np.zeros_like(candidate)
        candidate_bar[:, complete] = bar
        common_bar = _host_zeros(common)
        gbar_all, spbar = np.zeros_like(gram_all), np.zeros_like(sp)
        sbar, pbar = common_bar.s1e, common_bar.pao_coeff
        projected_bar = np.zeros_like(projected)
        if full:
            pbar[:, columns] += candidate_bar @ (transform @ rotation).T
            tbar = p[:, columns].T @ candidate_bar @ rotation.T
            rbar = transform.T @ p[:, columns].T @ candidate_bar
        elif same:
            projected_bar += candidate_bar @ rotation.T
            rbar = projected.T @ candidate_bar
            tbar = np.zeros_like(transform)
        else:
            rb = scipy_linalg.lu_solve(rep_lu, candidate_bar, trans=1, check_finite=False)
            sbar[np.ix_(ao, ao)] -= rb @ candidate.T
            spbar[np.ix_(ao, columns)] += rb @ (transform @ rotation).T
            tbar = rep.T @ rb @ rotation.T
            rbar = transform.T @ rep.T @ rb

        # Differentiate the support projection and its overlap eigenvectors.
        rbar_all = np.zeros_like(rotation_all)
        rbar_all[:, overlap_keep] = rbar
        hbar = overlap_pb(np.zeros_like(e2), rbar_all)
        rhs_bar = projected @ hbar.T
        projected_bar += rhs @ hbar
        pb = scipy_linalg.lu_solve(lu, projected_bar, trans=1, check_finite=False)
        rhs_bar += pb
        sbar[np.ix_(support, support)] -= pb @ projected.T
        spbar[np.ix_(support, columns)] += rhs_bar @ transform.T
        tbar += a.T @ rhs_bar

        # Return the Gram response in the full parent PAO ordering.
        uk_bar, gbar = norm_pb(tbar)
        ubar = np.zeros_like(u)
        ubar[:, canonical] = uk_bar
        gbar += gram_pb(np.zeros_like(e), ubar)
        gbar_all[np.ix_(columns, columns)] = _host_sym(gbar)
        return common_bar, (gbar_all, spbar)

    return value, pullback, (canonical, overlap_keep, complete)


def _host_target(common, candidate, occupied_rhs, *, ao, thresholds, index,
                 norm_keep=None, span_keep=None, metric_keep=None):
    """Project a Boys target into the primary AOs and build its virtual complement.

    Solve S_local C = (S C_occ)[ao], normalize C and remove its span from
    the PAO candidates. The pullback returns bars for the shared molecular
    data, candidate PAOs and full occupied right-hand side, in that order.
    """
    _host_require_supported(common)
    s = np.asarray(common.s1e)[np.ix_(ao, ao)]
    f = np.asarray(common.fock)[np.ix_(ao, ao)]
    candidate, occupied_rhs = map(np.asarray, (candidate, occupied_rhs))
    lu = scipy_linalg.lu_factor(s, check_finite=False)
    projected = scipy_linalg.lu_solve(lu, occupied_rhs[ao], check_finite=False)
    norm2 = np.sum(projected * (s @ projected), axis=0)
    keep = _host_keep(norm2, thresholds.metric_rank)
    if norm_keep is not None and (not np.array_equal(keep, norm_keep) or len(keep) != 1):
        raise RuntimeError('Boys screening target rank changed; rebuild domains')
    if not len(keep):
        return None, None, (keep, np.empty(0, int), np.empty(0, int))
    occupied = projected[:, keep] / np.sqrt(norm2[keep])
    span, span_pb, span_labels = _host_metric_space(
        occupied, s, thresholds.metric_rank, span_keep)
    complement, complement_pb = _host_project_out(span, candidate, s)
    if metric_keep is not None:
        current = _host_keep(
            scipy_linalg.eigvalsh(_host_sym(complement.T @ s @ complement)),
            thresholds.metric_rank)
        if not np.array_equal(current, metric_keep):
            raise RuntimeError('Boys virtual ED metric rank changed; rebuild domains')
    virtual, metric_pb, metric_labels = _host_metric_space(
        complement, s, thresholds.metric_rank, metric_keep)
    if not virtual.shape[1] and metric_keep is None:
        return None, None, (keep, span_labels, metric_labels)

    # Only the virtual block rotates. The occupied energy belongs to the target.
    eo = np.sum(occupied * (f @ occupied), axis=0)
    if virtual.shape[1] == 1:
        ev, rotation = np.diag(virtual.T @ f @ virtual), np.eye(1)

        def fock_pb(ebar, ubar):
            return np.diag(ebar)
    else:
        (ev, rotation), fock_pb = _host_eigh(
            virtual.T @ f @ virtual, SEMICANONICAL_DEG_THRESH)
    value = WeakScreen(eo, occupied, ev, virtual @ rotation)
    gaps = ev[:, None] - eo
    if not np.isfinite(gaps).all() or np.any(gaps <= 0):
        raise RuntimeError(f'Boys target {index} has invalid screening denominators')

    def pullback(bar):
        eo_bar, co_bar, ev_bar, cv_bar = map(np.asarray, bar)
        hbar = fock_pb(ev_bar, virtual.T @ cv_bar)
        vbar = cv_bar @ rotation.T + f @ virtual @ hbar.T + f.T @ virtual @ hbar
        fbar = virtual @ hbar @ virtual.T + (occupied * eo_bar) @ occupied.T
        cbar = co_bar + ((f + f.T) @ occupied) * eo_bar

        # The target contributes directly to the energy and through the projector.
        complement_bar, sbar = metric_pb(vbar)
        span_bar, candidate_bar, ds = complement_pb(complement_bar)
        sbar += ds
        dc, ds = span_pb(span_bar)
        cbar += dc
        sbar += ds

        # Reverse the occupied normalization and the local metric solve.
        original = projected[:, keep]
        nbar = -.5 * np.sum(cbar * original, axis=0) / norm2[keep]**1.5
        projected_bar = np.zeros_like(projected)
        projected_bar[:, keep] = (cbar / np.sqrt(norm2[keep])
                                  + ((s + s.T) @ original) * nbar)
        sbar += (original * nbar) @ original.T
        rhs_bar = np.zeros_like(occupied_rhs)
        rhs_bar[ao] = scipy_linalg.lu_solve(lu, projected_bar, trans=1, check_finite=False)
        sbar -= rhs_bar[ao] @ projected.T
        common_bar = _host_zeros(common)
        common_bar.s1e[np.ix_(ao, ao)] += sbar
        common_bar.fock[np.ix_(ao, ao)] += fbar
        return common_bar, candidate_bar, rhs_bar

    return value, pullback, (keep, span_labels, metric_labels)


def _host_fixed_preprojection(common, product_values, fragment):
    selection = fragment.weak_virtual
    return _host_preprojection(
        common, product_values, columns=selection.parent_columns,
        support=selection.support_ao_indices, ao=fragment.primary_ao_indices,
        selection=selection)[:2]


def _host_fixed_target(common, candidate, rhs, fragment, thresholds, index):
    return _host_target(
        common, candidate, rhs, ao=fragment.primary_ao_indices,
        thresholds=thresholds, index=index, norm_keep=fragment.weak_occ_norm_keep,
        span_keep=fragment.weak_occ_span_metric_keep,
        metric_keep=fragment.weak_virtual.metric_keep)[:2]


def _host_fixed_screen(common, static, index, *, candidate=None, rhs=None):
    """Build one screen, restricting PAO products to the selected parents."""
    _host_require_supported(common)
    fragment = static.fragments[index]
    s = np.asarray(common.s1e)
    target_index = fragment.fragment_index
    occupied = np.asarray(common.fragment_occupied_data[target_index].boys_coeff)
    if rhs is None:
        rhs = s @ occupied
    if candidate is not None:
        return _host_fixed_target(
            common, np.asarray(candidate), np.asarray(rhs), fragment,
            static.thresholds, index)

    columns = fragment.weak_virtual.parent_columns
    p = np.asarray(common.pao_coeff)[:, columns]
    sp = s @ p
    restricted = common._replace(pao_coeff=p)
    selection = replace(fragment.weak_virtual, parent_columns=np.arange(len(columns)))
    candidate, pre_pb, _ = _host_preprojection(
        restricted, (p.T @ sp, sp), columns=selection.parent_columns,
        support=selection.support_ao_indices,
        ao=fragment.primary_ao_indices, selection=selection)
    value, target_pb = _host_fixed_target(
        common, candidate, np.asarray(rhs), fragment, static.thresholds, index)

    def pullback(bar):
        result, candidate_bar, rhs_bar = target_pb(bar)
        pre_bar, (gram_bar, sp_bar) = pre_pb(candidate_bar)
        zbar = p @ gram_bar + sp_bar
        result.s1e[:] += pre_bar.s1e + zbar @ p.T + rhs_bar @ occupied.T
        result.pao_coeff[:, columns] += pre_bar.pao_coeff + sp @ gram_bar.T + s.T @ zbar
        result.fragment_occupied_data[target_index].boys_coeff[:] += s.T @ rhs_bar
        return (result,)

    return value, pullback


def pad_endpoint(endpoint):
    """Concrete endpoints need no padding or shape-specific compilation."""
    _host_require_supported(endpoint)
    return jax.tree.map(np.asarray, endpoint)


def _multipole_pair_energy(left, right, order):
    _host_require_supported(left, right)
    return _multipole_numpy.pair(left, right, order)


def pair_energy_and_grad(left, right, order):
    """Return the unweighted pair energy and both endpoint derivatives.

    Sum ``-4 K_ab**2 / (gap_a + gap_b)`` over local virtuals a and b, where
    K couples their transition moments. The caller applies the same domain
    weight to the energy and both derivatives.
    """
    _host_require_supported(left, right)
    return _multipole_numpy.pair(left, right, order, with_grad=True)


def _weak_screen_products(common):
    """Compute global PAO and independent target products once per invocation."""
    return _host_products(common)[0]


def _cached_weak_screen_products(common, products):
    """Attach the overlap pullback to products computed for this reference."""
    return _host_products(common, cached=products)


def _weak_pao_preprojection_key(fragment):
    """Share the PAO projection only for identical labels in the same order."""
    selection = fragment.weak_virtual
    if not isinstance(selection, FixedPAOSubspaceSelection):
        return None
    return tuple(
        tuple(int(index) for index in labels)
        for labels in (selection.parent_columns, selection.support_ao_indices,
                       fragment.primary_ao_indices, selection.canonical_keep,
                       selection.overlap_keep, selection.completeness_keep))


def _apply_weak_screen_pullback(pullback, screen_bar, shared_pao_bars, shared_product_bars):
    """Apply each shared pullback once, at its last active target.

    The PAO projection is shared within a group. The underlying overlap
    products can span several groups, so they have a separate reference count.
    """
    if isinstance(pullback, _SharedPAOPullback):
        from .scf_response import add_cotangent
        products = pullback.products_pullback
        if products is None:
            common_bar, pao_bar = pullback.target_pullback(screen_bar)
        else:
            common_bar, pao_bar, occupied_bar = pullback.target_pullback(screen_bar)

        shared = pullback.preprojection_pullback
        remaining, previous = shared_pao_bars.pop(shared)
        pao_bar = pao_bar if previous is None else previous + pao_bar
        product_pao_bar = None
        if remaining == 1:
            if products is None:
                shared_bar, = shared(pao_bar)
            else:
                shared_bar, product_pao_bar = shared(pao_bar)
            common_bar = jax.tree_util.tree_map(add_cotangent, common_bar, shared_bar)
        else:
            shared_pao_bars[shared] = (remaining - 1, pao_bar)

        if products is not None:
            # Every target supplies an occupied bar. Only the last target
            # of each PAO group supplies a bar for that group's PAO products.
            remaining, product_bar = shared_product_bars.pop(products.pullback)
            if product_bar is None:
                product_bar = jax.tree_util.tree_map(
                    lambda shape: np.zeros(shape.shape, shape.dtype), products.shapes)
            occupied_bars = list(product_bar.occupied)
            occupied_bars[pullback.occupied_index] += occupied_bar
            pao_bars = product_bar.pao
            if product_pao_bar is not None:
                pao_bars = jax.tree_util.tree_map(add_cotangent, pao_bars, product_pao_bar)
            product_bar = _WeakScreenProducts(pao_bars, tuple(occupied_bars))
            if remaining == 1:
                shared_bar, = products.pullback(product_bar)
                common_bar = jax.tree_util.tree_map(add_cotangent, common_bar, shared_bar)
            else:
                shared_product_bars[products.pullback] = (remaining - 1, product_bar)
    else:
        common_bar, = pullback(screen_bar)
    return common_bar


# AO moments and nuclear derivatives

def _fake_mol_with_traced_centers(mol, atmlst):
    """Build an atom submolecule while retaining its coordinate response."""
    fake_mol = fake_mol_by_atom(mol, atmlst)
    coords = getattr(mol, 'coords', None)
    if atmlst is not None and coords is not None:
        # The shallow copy retains the full coordinate array. Match its rows
        # to the local integral environment before scattering derivatives back.
        _host_require_supported(coords)
        fake_mol.coords = np.asarray(coords)[np.asarray(atmlst, dtype=int)]
    return fake_mol


def _packed_moment_integral(fake_mol, rank, *, bra_derivative=False):
    """Return AO moments with axes (Cartesian component, bra AO, ket AO).

    For ranks two and three, evaluate the full Cartesian set in shell-row
    slabs of at most 32 MiB or one shell, then keep unique components.
    For bra derivatives the first axis also enumerates x, y and z blocks.
    """
    nao = fake_mol.nao
    intor = {0: 'int1e_ovlp', 1: 'int1e_r', 2: 'int1e_rr', 3: 'int1e_rrr'}[rank]
    indices, _ = cartesian_components(rank)
    ncart = 3**rank
    if bra_derivative:
        intor += '_dr10'
        indices = (np.arange(3)[:, None] * ncart + indices).ravel()
        ncart *= 3
    # Overlap and dipoles have no redundant Cartesian components. Avoid
    # packing copies and repeated slab calls, especially for order two.
    if rank <= 1:
        with fake_mol.with_common_origin((0.0, 0.0, 0.0)):
            value = fake_mol.intor(intor)
            return value.reshape(ncart, nao, nao)
    ao_loc = fake_mol.ao_loc_nr()
    rows = max(1, _MOMENT_SLAB_BYTES // max(8 * ncart * nao, 1))
    packed = None
    with fake_mol.with_common_origin((0.0, 0.0, 0.0)):
        start = 0
        while start < fake_mol.nbas:
            end = max(start + 1, int(np.searchsorted(
                ao_loc, ao_loc[start] + rows, side='right') - 1))
            end = min(end, fake_mol.nbas)
            p0, p1 = ao_loc[start], ao_loc[end]
            block = fake_mol.intor(intor, shls_slice=(start, end, 0, fake_mol.nbas))
            block = block.reshape(ncart, p1 - p0, nao)
            _host_require_supported(block)
            if packed is None:
                packed = np.empty((len(indices), nao, nao), dtype=block.dtype)
            packed[:, p0:p1] = np.asarray(block)[indices]
            del block
            start = end
    if packed is None:
        packed = np.empty((len(indices), nao, nao))
    return packed


def _origin_zero_moments(fake_mol, order):
    """Return overlap and packed moments at the origin, using None for higher ranks."""
    _host_require_supported(fake_mol)
    return tuple(
        _packed_moment_integral(fake_mol, rank).reshape(fake_mol.nao, fake_mol.nao)
        if rank == 0 else
        _packed_moment_integral(fake_mol, rank) if rank <= order else None
        for rank in range(4)
    )


def _native_weak_moments_supported(mf):
    """The shell contraction supplies concrete, real coordinate response only."""
    from pyscfad.gto import Mole
    mol = getattr(mf, 'mol', None)
    if (not isinstance(mol, Mole) or mol.coords is None
            or any(getattr(mol, name, None) is not None
                   for name in ('exp', 'ctr_coeff', 'r0'))
            or any(isinstance(leaf, jax.core.Tracer)
                   for leaf in jax.tree_util.tree_leaves(mf))
            or mol.coords.dtype != np.float64):
        return False
    # The native shell buffer holds 144000 doubles. An octupole derivative
    # has three directions and 27 Cartesian components per AO pair.
    largest_shell = int(np.max(np.diff(mol.ao_loc_nr()), initial=0))
    return 0 < largest_shell and 3 * 27 * largest_shell ** 2 <= 144000


def _origin_zero_moments_vjp(mf, atoms, order):
    """Rebuild raw moments and return a pullback to the parent coordinates.

    Endpoints on the same ordered atom list can share the integral response.
    The native driver contracts each bra shell block with W + W.T and
    accumulates the result on local atoms before the scatter to the parent.
    """
    if not _native_weak_moments_supported(mf):
        raise TypeError('Weak-pair pullback requires concrete float64 coordinate-only '
                        'molecules within the native moment shell-size limit')

    fake_mol = _fake_mol_with_traced_centers(mf.mol, atoms)
    raw = _origin_zero_moments(fake_mol, order)

    def pullback(raw_bar):
        _host_require_supported(raw_bar)

        from pyscfad.gto._moleintor_vjp import _int1e_r0_deriv
        coords_bar = np.zeros((fake_mol.natm, 3), dtype=np.float64)
        names = ('int1e_ovlp', 'int1e_r', 'int1e_rr', 'int1e_rrr')
        with fake_mol.with_common_origin((0.0, 0.0, 0.0)):
            for rank, (name, weight) in enumerate(zip(names, raw_bar)):
                if weight is not None:
                    if rank >= 2:
                        # Put each bar in one slot. Filling every permutation
                        # would overcount mixed Cartesian components.
                        packed = np.asarray(weight)
                        weight = np.zeros((3 ** rank, fake_mol.nao, fake_mol.nao),
                                          dtype=packed.dtype)
                        weight[cartesian_components(rank)[0]] = packed
                    # hermi=1 already folds in both AO legs. The driver
                    # supplies the minus sign for nuclear differentiation.
                    coords_bar += _int1e_r0_deriv(
                        fake_mol._add_suffix(name + '_dr10'), None,
                        3 ** rank, 1, fake_mol, weight)
        mf_bar = _host_zeros(mf)
        indices = np.arange(mf.mol.natm) if atoms is None else np.asarray(atoms, dtype=int)
        np.add.at(mf_bar.mol.coords, indices, coords_bar)
        return (mf_bar,)

    return raw, pullback


# Transition moments and endpoint response

def _multipole_orbital_data(mol, screen, atoms, order, *, ao_moments=None):
    """Return the center, transition dipoles, gaps, quadrupoles and octupoles.

    A rank-r transition tensor has r Cartesian axes followed by the virtual
    orbital index. Ranks above order - 1 are absent. Quadrupoles and octupoles
    are translated to the occupied center and made traceless.
    """
    if order not in (2, 3, 4):
        raise ValueError("multipole order must be 2, 3, or 4")
    occupied = screen.occupied_coeff
    virtual = screen.virtual_coeff
    if occupied.ndim != 2 or occupied.shape[1] != 1:
        raise ValueError("a Boys weak screen requires one occupied target")
    if virtual.ndim != 2 or virtual.shape[0] != occupied.shape[0]:
        raise ValueError("weak-screen occupied and virtual AO dimensions differ")
    if ao_moments is None:
        fake_mol = _fake_mol_with_traced_centers(mol, atoms)
        ao_moments = _origin_zero_moments(fake_mol, max(1, order - 1))
    return _multipole_numpy.endpoint(screen, ao_moments, order)


def build_weak_multipole_screen(common, static, fragment_index, *,
                                _pao_preprojection=None, _occupied_projection_rhs=None):
    """Rebuild a screen with the saved AO support and ranks, or return None."""
    fragment = static.fragments[int(fragment_index)]
    if fragment.weak_virtual is None:
        return None
    return _host_fixed_screen(
        common, static, int(fragment_index), candidate=_pao_preprojection,
        rhs=_occupied_projection_rhs)[0]


@blas_threads(1)
def _finish_weak_screen_reference(occupied, virtual, fock, fragment_index):
    """Semicanonicalize reference virtuals for forward-only pair screening."""
    occupied, virtual, fock = map(np.asarray, (occupied, virtual, fock))
    occupied_energy = np.real(np.einsum('ui,uv,vi->i', occupied.conj(), fock, occupied))
    if virtual.shape[1] == 0:
        virtual_energy = np.zeros((0,), dtype=np.real(virtual).dtype)
    else:
        projected = virtual.T.conj() @ fock @ virtual
        projected = .5 * (projected + projected.T.conj())
        if virtual.shape[1] == 1:
            virtual_energy = np.real(projected).reshape(-1)
        else:
            virtual_energy, rotation = scipy_linalg.eigh(projected)
            virtual = virtual @ rotation
    gaps = virtual_energy[:, None] - occupied_energy
    if not np.isfinite(gaps).all() or np.any(gaps <= 0):
        raise RuntimeError(
            f"Boys target {fragment_index} has invalid screening denominators")
    return WeakScreen(occupied_energy, occupied, virtual_energy, virtual)


def _validate_weak_pair(static, left_index, right_index):
    left, right = int(left_index), int(right_index)
    if left == right:
        raise ValueError("a weak pair must contain two distinct fragments")
    left, right = sorted((left, right))
    if not (0 <= left < len(static.fragments) and 0 <= right < len(static.fragments)):
        raise IndexError("weak-pair fragment index is out of range")
    if weak_pair_weight(static, left, right) == 0:
        raise ValueError(f"fragment pair ({left}, {right}) is classified strong")
    return left, right


def weak_screen_pair_energy(mf, left, right, static, left_index, right_index):
    """Return the weak correction for one pair given its two orbital screens."""
    # Preserve endpoint identity when accepting a reversed pair.
    if int(left_index) > int(right_index):
        left, right = right, left
    left_index, right_index = _validate_weak_pair(static, left_index, right_index)
    if left is None or right is None:
        raise RuntimeError("a fixed weak pair has no multipole screen")
    order = static.thresholds.multipole_order
    lhs = _multipole_orbital_data(
        mf.mol, left, static.fragments[left_index].primary_atoms, order)
    rhs = _multipole_orbital_data(
        mf.mol, right, static.fragments[right_index].primary_atoms, order)
    return weak_pair_weight(static, left_index, right_index) * np.real(
        _multipole_pair_energy(pad_endpoint(lhs), pad_endpoint(rhs), order))


def build_weak_endpoint(mf, common, static, fragment_index):
    """Build a forward-only endpoint without retaining orbital pullbacks."""
    configure_compilation_cache()
    screen = build_weak_multipole_screen(common, static, fragment_index)
    return _weak_endpoint_from_screen(mf, screen, static, fragment_index)


def _weak_endpoint_from_screen(mf, screen, static, fragment_index, *, ao_moments=None):
    """Contract AO moments using the supplied, differentiable orbital screen."""
    if screen is None:
        raise RuntimeError(
            f"a fixed weak endpoint {fragment_index} has no multipole screen")
    return _multipole_orbital_data(
        mf.mol, screen, static.fragments[fragment_index].primary_atoms,
        static.thresholds.multipole_order, ao_moments=ao_moments,
    )


def _prepare_weak_endpoint(mf, common, static, fragment_index, *, ao_moments=None,
                           pao_preparation=None, products_preparation=None):
    """Return the endpoint and a pair containing the screen and its pullback.

    Use supplied AO moments only for the forward contraction. Recompute them
    on demand for the coordinate response, reusing the same orbital screen.
    """
    moments = partial(
        _weak_endpoint_from_screen, static=static, fragment_index=fragment_index)
    if ao_moments is not None:
        moments = partial(moments, ao_moments=ao_moments)
    _host_require_supported(common)
    if pao_preparation is None:
        screen, screen_pullback = _host_fixed_screen(common, static, fragment_index)
    else:
        preprojection, preprojection_pullback = pao_preparation
        fragment = static.fragments[fragment_index]
        if products_preparation is None:
            occupied_index = fragment.fragment_index
            target = np.asarray(common.fragment_occupied_data[occupied_index].boys_coeff)
            overlap = np.asarray(common.s1e)
            screen, target_pb = _host_fixed_target(
                common, preprojection, overlap @ target, fragment,
                static.thresholds, fragment_index)

            def target_pullback(bar):
                common_bar, candidate_bar, rhs_bar = target_pb(bar)
                common_bar.s1e[:] += rhs_bar @ target.T
                common_bar.fragment_occupied_data[occupied_index].boys_coeff[:] += (
                    overlap.T @ rhs_bar)
                return common_bar, candidate_bar

            screen_pullback = _SharedPAOPullback(target_pullback, preprojection_pullback)
            return moments(mf, screen), (screen, screen_pullback)
        products, products_pullback = products_preparation
        occupied_index = fragment.fragment_index
        screen, target_pullback = _host_fixed_target(
            common, preprojection, products.occupied[occupied_index], fragment,
            static.thresholds, fragment_index)
        screen_pullback = _SharedPAOPullback(
            target_pullback, preprojection_pullback, products_pullback, occupied_index)
    return moments(mf, screen), (screen, screen_pullback)


def _replay_weak_endpoint(mf, linearization, static, fragment_index, *,
                          shared_pao_bars=None, shared_product_bars=None):
    """Replay AO moments in the saved screen and compose its orbital response."""
    screen, screen_pullback = linearization
    if isinstance(screen_pullback, _SharedPAOPullback):
        linearization = (screen, lambda bar: (_apply_weak_screen_pullback(
            screen_pullback, bar, shared_pao_bars, shared_product_bars),))
    atoms = static.fragments[fragment_index].primary_atoms
    raw, raw_pullback = _origin_zero_moments_vjp(
        mf, atoms, max(1, static.thresholds.multipole_order - 1))
    endpoint, moment_pullback = _weak_moment_vjp(mf, screen, raw, static, fragment_index)

    def pullback(endpoint_bar):
        screen_bar, raw_bar = moment_pullback(endpoint_bar)
        common_bar, = linearization[1](screen_bar)
        mf_bar, = raw_pullback(raw_bar)
        return mf_bar, common_bar

    return endpoint, pullback


def _weak_moment_vjp(mf, screen, raw, static, index):
    return _multipole_numpy.endpoint(
        screen, raw, static.thresholds.multipole_order, with_grad=True)


# Domain weights, pair energies and accumulated response

def weak_pair_energy(mf, common, static, left_index, right_index):
    """Build both endpoints and return the weighted energy for one weak pair."""
    left_index, right_index = _validate_weak_pair(static, left_index, right_index)
    return weak_pair_weight(static, left_index, right_index) * np.real(
        _multipole_pair_energy(
            pad_endpoint(build_weak_endpoint(mf, common, static, left_index)),
            pad_endpoint(build_weak_endpoint(mf, common, static, right_index)),
            static.thresholds.multipole_order,
        ))


def weak_pair_weight(static, left, right):
    """Return the fraction of the unordered pair missing from domain MP2.

    Each true entry in the two directions of ``strong_mask`` accounts for
    half a pair. A partner can belong to one domain without the reciprocal
    inclusion, leaving a weight of 1/2. Two missing directions give weight 1.
    """
    return 0.5 * (int(not static.strong_mask[left, right])
                  + int(not static.strong_mask[right, left]))


def weak_pair_indices(static):
    """List pairs with at least one missing domain contribution, once each."""
    return tuple(
        (left, right)
        for left in range(len(static.fragments))
        for right in range(left + 1, len(static.fragments))
        if weak_pair_weight(static, left, right) > 0
    )


def _weak_endpoints(mf, common, static, pairs):
    indices = sorted({index for pair in pairs for index in pair})
    if len(indices) < len(static.fragments):
        # Partial queries should pay only for their selected PAO parents.
        return {index: build_weak_endpoint(mf, common, static, index) for index in indices}
    return {index: (build_weak_endpoint(mf, common, static, index) if screen is None
                    else _weak_endpoint_from_screen(mf, screen, static, index))
            for index, screen in _forward_weak_screens(common, static, indices)}


def _forward_weak_screens(common, static, indices, *, products=None):
    """Yield current screens sharing primal products, without reverse tapes.

    A None entry denotes an empty or unavailable screen. Each yielded
    screen may be contracted and released before constructing the next.
    """
    preprojections = {}
    for index in indices:
        fragment = static.fragments[index]
        key = (_weak_pao_preprojection_key(fragment)
               if getattr(fragment, 'weak_virtual', None) is not None else None)
        if key is None:
            yield index, None
            continue
        if products is None:
            configure_compilation_cache()
            products = _weak_screen_products(common)
        if key not in preprojections:
            preprojections[key] = _host_fixed_preprojection(
                common, products.pao, fragment)[0]
        yield index, build_weak_multipole_screen(
            common, static, index, _pao_preprojection=preprojections[key],
            _occupied_projection_rhs=products.occupied[fragment.fragment_index])


def _check_endpoint_replay(rebuilt, original, index):
    if not endpoint_matches_reference(rebuilt, original):
        raise RuntimeError(f"weak AO-moment values changed on replay: endpoint {index}")


def weak_pair_energy_sum(mf, common, static, *, pairs=None):
    """Sum weighted energies, constructing each distinct endpoint once.

    By default, visit each unordered weak pair once. A supplied subset
    must use the same counting convention.
    """
    pairs = weak_pair_indices(static) if pairs is None else tuple(pairs)
    with resource_profile.section('dlno.domain.weak_prepare'):
        endpoints = {index: pad_endpoint(value) for index, value in
                     _weak_endpoints(mf, common, static, pairs).items()}
        if resource_profile.enabled():
            jax.block_until_ready(endpoints)
    with resource_profile.section('dlno.cc.weak_forward', pairs=len(pairs)):
        xp = np
        energy = xp.zeros((), dtype=common.s1e.dtype)
        for left, right in pairs:
            energy += weak_pair_weight(static, left, right) * _multipole_pair_energy(
                endpoints[left], endpoints[right], static.thresholds.multipole_order)
        if resource_profile.enabled():
            jax.block_until_ready(energy)
    return xp.real(energy)


def _grouped_weak_pullback(mf, static, endpoints, originals, linearizations,
                          endpoint_bars, bars, shared_pao_bars, shared_product_bars):
    """Combine bars for identical ordered atom lists before the AO pullback."""
    from .scf_response import add_cotangent
    supports = {}
    for index in endpoint_bars:
        atoms = tuple(int(atom) for atom in static.fragments[index].primary_atoms)
        supports.setdefault(atoms, []).append(index)
    order = static.thresholds.multipole_order
    for atoms, indices in supports.items():
        raw, raw_pullback = _origin_zero_moments_vjp(mf, atoms, max(1, order - 1))
        raw_bar = _host_zeros(raw)
        for index in indices:
            endpoint_bar = endpoint_bars.pop(index)
            del endpoints[index]
            original = originals.pop(index)
            screen, screen_pullback = linearizations.pop(index)
            rebuilt, moment_pullback = _weak_moment_vjp(mf, screen, raw, static, index)
            _check_endpoint_replay(rebuilt, original, index)
            screen_bar, operators_bar = moment_pullback(
                crop_endpoint_cotangent(endpoint_bar, original))
            common_bar = _apply_weak_screen_pullback(
                screen_pullback, screen_bar, shared_pao_bars, shared_product_bars)
            bars = (bars[0], jax.tree_util.tree_map(add_cotangent, bars[1], common_bar))
            raw_bar = jax.tree_util.tree_map(add_cotangent, raw_bar, operators_bar)
            jax.block_until_ready((bars[1], raw_bar))
            del (rebuilt, moment_pullback, original, endpoint_bar, screen,
                 screen_pullback, screen_bar, operators_bar, common_bar)
        mf_bar, = raw_pullback(raw_bar)
        bars = (jax.tree_util.tree_map(add_cotangent, bars[0], mf_bar), bars[1])
        jax.block_until_ready(bars)
        del raw, raw_pullback, raw_bar, mf_bar
    return bars


def weak_pair_energy_and_grad(mf, common, static, *, pairs=None,
                             prepared_endpoints=None, _grouped_ao_response=False,
                             _prepared_pairs=None):
    """Return the weak-pair energy and input derivatives ``(mf_bar, common_bar)``.

    The mean-field bar carries the explicit AO integral response. The common
    data bar carries the overlap, Fock, PAO and occupied orbital response.
    The caller propagates these contributions through the SCF calculation.

    Each unordered pair contributes once. Accumulate its weighted derivatives
    at both endpoints before reversing the orbital screens. Recompute AO
    moments for one support at a time while reusing the orbital eigensolutions.

    This call consumes ``prepared_endpoints`` and ``_prepared_pairs`` if given.
    The endpoints must come from the same inputs and weak selections. Only
    the strong mask may change. Prepared pair energies and derivatives must
    already correspond to the final mask.
    """
    from .scf_response import add_cotangent
    configure_compilation_cache()
    pairs = weak_pair_indices(static) if pairs is None else tuple(pairs)
    _host_require_supported(mf, common)
    xp = np
    bars = _host_zeros((mf, common))
    energy = xp.zeros((), dtype=common.s1e.dtype)
    originals, linearizations = {}, {}
    with resource_profile.section('dlno.domain.weak_prepare'):
        for index in sorted({index for pair in pairs for index in pair}):
            if prepared_endpoints is not None and index in prepared_endpoints:
                originals[index], linearizations[index] = prepared_endpoints.pop(index)
            else:
                originals[index], linearizations[index] = _prepare_weak_endpoint(
                    mf, common, static, index)
        if prepared_endpoints is not None:
            # Release screens that have only strong partners.
            prepared_endpoints.clear()

        # Only endpoints in the final weak graph contribute to the shared bars.
        shared_pao_bars = {pullback: (count, None) for pullback, count in Counter(
            value[1].preprojection_pullback for value in linearizations.values()
            if isinstance(value[1], _SharedPAOPullback)).items()}
        shared_product_bars = {pullback: (count, None) for pullback, count in Counter(
            value[1].products_pullback.pullback for value in linearizations.values()
            if isinstance(value[1], _SharedPAOPullback)
            and value[1].products_pullback is not None).items()}
        endpoints = {index: pad_endpoint(value) for index, value in originals.items()}
        zero = _host_zeros
        endpoint_bars = {index: zero(value) for index, value in endpoints.items()}
        if resource_profile.enabled():
            jax.block_until_ready((endpoints, endpoint_bars))

    if _prepared_pairs is not None:
        if _prepared_pairs['pairs'] != tuple(sorted(pairs)):
            raise ValueError('screening pair response does not match the final weak graph')
        if set(_prepared_pairs['endpoint_bars']) != set(endpoints):
            raise ValueError('screening pair response has incompatible endpoints')
        with resource_profile.section('dlno.cc.weak_pair_reuse', pairs=len(pairs)):
            energy = _prepared_pairs.pop('energy')
            endpoint_bars = _prepared_pairs.pop('endpoint_bars')
            _prepared_pairs.clear()
    else:
        with resource_profile.section('dlno.cc.weak_pair_value_and_grad', pairs=len(pairs)):
            for left, right in pairs:
                value, (left_bar, right_bar) = pair_energy_and_grad(
                    endpoints[left], endpoints[right], static.thresholds.multipole_order)
                weight = weak_pair_weight(static, left, right)
                value = weight * value
                left_bar, right_bar = jax.tree_util.tree_map(
                    lambda x: weight * x, (left_bar, right_bar))
                endpoint_bars[left] = jax.tree_util.tree_map(
                    add_cotangent, endpoint_bars[left], left_bar)
                endpoint_bars[right] = jax.tree_util.tree_map(
                    add_cotangent, endpoint_bars[right], right_bar)
                energy += value
                del left_bar, right_bar
            if resource_profile.enabled():
                jax.block_until_ready((energy, endpoint_bars))

    with resource_profile.section('dlno.domain.weak_pullback', includes_replay=True):
        if _grouped_ao_response:
            bars = _grouped_weak_pullback(
                mf, static, endpoints, originals, linearizations, endpoint_bars,
                bars, shared_pao_bars, shared_product_bars)
        else:
            for index in tuple(endpoint_bars):
                endpoint_bar = endpoint_bars.pop(index)
                del endpoints[index]
                original = originals.pop(index)
                linearization = linearizations.pop(index)
                if isinstance(linearization[1], _SharedPAOPullback):
                    rebuilt, pullback = _replay_weak_endpoint(
                        mf, linearization, static, index, shared_pao_bars=shared_pao_bars,
                        shared_product_bars=shared_product_bars)
                else:
                    rebuilt, pullback = _replay_weak_endpoint(
                        mf, linearization, static, index)
                _check_endpoint_replay(rebuilt, original, index)
                contribution = pullback(crop_endpoint_cotangent(endpoint_bar, original))
                bars = jax.tree_util.tree_map(add_cotangent, bars, contribution)
                jax.block_until_ready(bars)
                del rebuilt, original, pullback, contribution, endpoint_bar, linearization
    if pairs:
        # Release each tape promptly, but scan the Python heap only after
        # the complete weak response. Automatic collection remains enabled.
        gc.collect()
    return xp.real(energy), bars
