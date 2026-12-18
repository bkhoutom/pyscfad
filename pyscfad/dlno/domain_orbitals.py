"""Primary and extended-domain orbital spaces and their derivatives.

Concrete orbital selections record ranks and pivot columns. Replaying those
choices reconstructs the orbitals with their current overlap and Fock blocks.
"""
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import numpy
import scipy.linalg as scipy_linalg

from pyscfad import numpy as np, scipy
from pyscfad.lib._threading import blas_threads
from pyscfad.lno import tools
from pyscfad.lno.lno_base import SEMICANONICAL_DEG_THRESH

from .timings import response
from ._selection import (
    DomainSelections, EDLocalPAOSelection, FixedPAOSubspaceSelection,
    _PAO_ORTH_THRESHOLD, _host_array, _validate_virtual_anchor_columns,
    build_domain_groups,
)
from .localization import _rebuild_boys_targets


class TargetOccupiedData(NamedTuple):
    """Current singleton Boys coefficients; labels are held in selections."""

    iao_coeff: object


class DomainData(NamedTuple):
    """Common differentiable Boys/PAO arrays, without occupied weights."""

    s1e: object
    fock: object
    occupied_coeff: object
    virtual_coeff: object
    occupied_energy: object
    virtual_energy: object
    iao_coeff: object
    pao_coeff: object
    fragment_occupied_data: tuple[TargetOccupiedData, ...]


class BoysEDFrame(NamedTuple):
    """Ordered metric-Cholesky ED; target_index labels its local column."""

    occupied_coeff: object
    virtual_coeff: object
    extended_ao_indices: numpy.ndarray
    extended_atoms: numpy.ndarray
    target_index: int
    virtual_anchor_columns: tuple[int, ...]


def _normalized_pao(projected_out, overlap, columns):
    raw_pao = np.eye(overlap.shape[0], dtype=projected_out.dtype) - projected_out @ (projected_out.T.conj() @ overlap)
    raw_pao = raw_pao[:, columns]
    norm2 = np.real(np.einsum("ui,uv,vi->i", raw_pao.conj(), overlap, raw_pao, optimize=True))
    return raw_pao / np.sqrt(norm2)[None, :]


def build_scf_data(mf):
    """Build the differentiable AO overlap and Fock shared by domain setup."""
    overlap = response('dlno.domain.common_pullback.overlap',
                       lambda mol: mol.intor_symmetric("int1e_ovlp"), mf.mol)
    fock = response('dlno.domain.common_pullback.ao_fock', lambda mf: mf.get_fock(), mf)
    return overlap, fock


def _build_selection_reference(
    mf, scf_data, *, active_occ, active_vir, projected_out, groups,
    reference_coeff, reference_coords, lo_kwargs, pao_norm,
):
    """Build one live common frame and auxiliary products for initial selection.

    Discrete parent labels come from detached squared S norms. Only retained columns
    enter square roots, so discarded zero PAOs cannot poison the response.
    Auxiliary products need their separate ambient common-data pullback when
    used by weak screening; they are not differentiated through ``has_aux``.
    """
    from .weak_pairs import _WeakScreenProducts
    overlap, fock = scf_data
    coeff, energy = np.asarray(mf.mo_coeff), np.asarray(mf.mo_energy)
    occupied, virtual = coeff[:, active_occ], coeff[:, active_vir]
    reference = SimpleNamespace(target_reference_coeff=reference_coeff,
                                target_reference_coords=reference_coords, lo_kwargs=lo_kwargs)
    targets = (_rebuild_boys_targets(mf, occupied, reference, _stationary=True, fock=fock)
               if (lo_kwargs or {}).get('method') == 'lambda_boys' else
               _rebuild_boys_targets(mf, occupied, reference, _stationary=True))
    out = coeff[:, projected_out]
    raw = np.eye(overlap.shape[0], dtype=coeff.dtype) - out @ (out.T.conj() @ overlap)
    overlap_raw = overlap @ raw
    norm2 = np.real(np.einsum('ui,ui->i', raw.conj(), overlap_raw))
    host_norm2 = _host_array(jax.lax.stop_gradient(norm2))
    if not numpy.isfinite(host_norm2).all():
        raise ValueError('initial PAO norms must be finite')
    parent_columns = numpy.flatnonzero(host_norm2 > pao_norm).astype(numpy.int32)
    norms = np.sqrt(norm2[parent_columns])
    pao = raw[:, parent_columns] / norms[None, :]
    overlap_pao = overlap_raw[:, parent_columns] / norms[None, :]
    gram = pao.T.conj() @ overlap_pao
    overlap_targets = overlap @ targets
    common = DomainData(overlap, fock, occupied, virtual,
                        energy[active_occ], energy[active_vir], targets, pao,
                        tuple(TargetOccupiedData(targets[:, group]) for group in groups))
    products = _WeakScreenProducts(
        (gram, overlap_pao), tuple(overlap_targets[:, group] for group in groups))
    return common, (parent_columns, products)


def rebuild_domain_data(mf, static, *, scf_data=None, stationary_boys=False,
                         boys_reference_coeff=None):
    """Rebuild continuous data using fixed labels and an optional live S/F pair.

    ``stationary_boys=True`` attaches response at the saved Boys frame without
    localization refinement; an insufficiently stationary frame raises.
    """
    if not isinstance(static, DomainSelections) or static.lo_type != "boys":
        raise TypeError("static must be DLNO Boys DomainSelections")
    overlap, fock = build_scf_data(mf) if scf_data is None else scf_data
    mo_coeff, mo_energy = np.asarray(mf.mo_coeff), np.asarray(mf.mo_energy)
    occupied, virtual = (mo_coeff[:, indices] for indices in (static.active_occ_indices, static.active_vir_indices))
    boys_options = (dict(_stationary=True, _require_stationary=True)
                    if stationary_boys else {})
    boys_static = (static if boys_reference_coeff is None else SimpleNamespace(
        target_reference_coeff=boys_reference_coeff,
        target_reference_coords=static.target_reference_coords, lo_kwargs=static.lo_kwargs))
    targets = ((_rebuild_boys_targets(mf, occupied, boys_static, fock=fock, **boys_options)
                if (static.lo_kwargs or {}).get('method') == 'lambda_boys' else
                _rebuild_boys_targets(mf, occupied, boys_static, **boys_options))
               if occupied.shape[1] else occupied)
    projected_out = mo_coeff[:, static.pao_projected_out_indices]
    pao = response('dlno.domain.common_pullback.pao',
                   lambda coeff, s: _normalized_pao(coeff, s, static.pao_parent_ao_indices),
                   projected_out, overlap)
    return DomainData(overlap, fock, occupied, virtual,
                      mo_energy[static.active_occ_indices], mo_energy[static.active_vir_indices],
                      targets, pao,
                      tuple(TargetOccupiedData(targets[:, indices]) for indices in static.frag_lolist))


def _orthogonalize(occupied, candidate, overlap):
    return candidate - occupied @ (occupied.T.conj() @ overlap @ candidate)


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


def _cholesky_metric_orthonormalize(coeff, overlap, *, metric=None):
    """Return a smooth metric-orthonormal frame for a full-rank column set."""
    if metric is None:
        metric = coeff.T.conj() @ overlap @ coeff
    metric = 0.5 * (metric + metric.T.conj())
    metric_cholesky = np.linalg.cholesky(metric)
    return solve_triangular(
        metric_cholesky, coeff.T.conj(), lower=True
    ).T.conj()


def _fixed_metric_orthonormalize(coeff, overlap, keep):
    coeff = np.asarray(coeff)
    keep = numpy.asarray(keep, dtype=numpy.int32)
    if coeff.shape[1] == 0 or keep.size == 0:
        return np.zeros((coeff.shape[0], 0), dtype=coeff.dtype)
    if (
        keep.size == coeff.shape[1]
        and numpy.array_equal(keep, numpy.arange(keep.size))
    ):
        # For full rank, Cholesky gives Q = C L^{-H}, G = L L^H.
        # It keeps the full metric derivative without a degenerate-eigenvector
        # gauge or the regularized eigh JVP's dropped rotations.
        return _cholesky_metric_orthonormalize(coeff, overlap)
    metric = coeff.T.conj() @ overlap @ coeff
    metric = 0.5 * (metric + metric.T.conj())
    eigenvalue, eigenvector = scipy.linalg.eigh(
        metric, deg_thresh=1e-9
    )
    del eigenvalue
    retained = coeff @ eigenvector[:, keep]
    # Eigh is needed only for the cross-boundary response of the retained
    # range.  Cholesky normalization supplies the complete Frechet response
    # within that range and is primal-equivalent to division by sqrt(lambda).
    return _cholesky_metric_orthonormalize(
        retained, overlap
    )


def _fixed_semicanonicalize(coeff, fock):
    coeff = np.asarray(coeff)
    if coeff.shape[1] == 0:
        return np.zeros((0,), dtype=np.real(coeff).dtype), coeff
    projected = coeff.T.conj() @ fock @ coeff
    projected = 0.5 * (projected + projected.T.conj())
    if coeff.shape[1] == 1:
        return np.real(projected).reshape(-1), coeff
    energy, rotation = scipy.linalg.eigh(
        projected, deg_thresh=SEMICANONICAL_DEG_THRESH
    )
    return np.real(energy), coeff @ rotation


def _validate_boys_metric_rank(coeff, overlap, keep, threshold, label, *, metric=None):
    """Reject a changed domain rank at the eager fixed-selection boundary."""
    if metric is None:
        metric = coeff.T.conj() @ overlap @ coeff
    metric = _host_array(jax.lax.stop_gradient(metric))
    if not numpy.isfinite(metric).all():
        raise RuntimeError(f"Boys {label} metric rank is unusable; rebuild domains")
    values = scipy_linalg.eigvalsh(_hermitian_numpy(metric), check_finite=False)
    current_keep = numpy.flatnonzero(values > threshold)
    if not numpy.array_equal(current_keep, numpy.asarray(keep)):
        raise RuntimeError(f"Boys {label} metric rank changed; rebuild domains")


def _keep(values, threshold):
    values = numpy.asarray(jax.device_get(jax.lax.stop_gradient(values)))
    if not numpy.isfinite(values).all():
        raise RuntimeError('nonfinite primary-space selection spectrum')
    return numpy.flatnonzero(values > threshold).astype(numpy.int32)


def _eigh(matrix, threshold, *, deg_thresh=1e-9):
    matrix = (matrix + matrix.T.conj()) * .5
    # Rank cutoffs and eigenvector-response regularization are independent.
    # Match the fixed-selection replay's regularization at each stage.
    values, vectors = scipy.linalg.eigh(matrix, deg_thresh=deg_thresh)
    return vectors, _keep(jnp.real(values), threshold)


def _metric_space(coeff, overlap, threshold):
    if not coeff.shape[1]:
        return coeff, numpy.empty(0, dtype=numpy.int32)
    metric = coeff.T.conj() @ overlap @ coeff
    if coeff.shape[1] == 1:
        # Only the rank label is detached; normalization retains its S/C response.
        norm2 = jnp.real(metric[0, 0])
        keep = _keep(norm2[None], threshold)
        return (coeff / jnp.sqrt(norm2) if keep.size else coeff[:, :0]), keep
    vectors, keep = _eigh(metric, threshold)
    if keep.size == coeff.shape[1]:
        # The eigensolve has selected the full span. Its eigenvectors are an
        # arbitrary gauge; normalize directly and avoid their reverse rule.
        return _cholesky_metric_orthonormalize(coeff, overlap, metric=metric), keep
    rotation = vectors[:, keep]
    retained = coeff @ rotation
    if not keep.size:
        return retained, keep
    # Rotate the live Gram only when it is no larger than the AO overlap.
    # Its off-diagonal response is needed within degenerate retained spaces;
    # replacing it by the selected eigenvalues would drop that response.
    retained_metric = (rotation.T.conj() @ metric @ rotation
                       if metric.shape[0] <= overlap.shape[0] else None)
    return _cholesky_metric_orthonormalize(retained, overlap, metric=retained_metric), keep


def prepare_primary(common, products_preparation, mol, ao2pao, thresholds,
                    index, primary_bp, primary, cache):
    """Return fixed labels and one live orbital linearization, without replay."""
    products, products_pullback = products_preparation
    columns = _pao_columns_on_atoms(mol, primary_bp, ao2pao)
    support = tools.ao_index_by_atom(mol, numpy.asarray(primary_bp, dtype=numpy.int32)).astype(numpy.int32)
    ao = tools.ao_index_by_atom(mol, numpy.asarray(primary, dtype=numpy.int32)).astype(numpy.int32)
    key = tuple(map(tuple, (columns, support, ao)))
    from .weak_pairs import _host_preprojection, _host_target, _SharedPAOPullback
    if key not in cache:
        cache[key] = _host_preprojection(common, products.pao, columns=columns,
            support=support, ao=ao, thresholds=thresholds)
    candidate, preprojection_pullback, (canonical, overlap_keep, complete) = cache[key]
    screen, target_pullback, (norm_keep, span_keep, metric_keep) = _host_target(
        common, candidate, products.occupied[index], ao=ao, thresholds=thresholds, index=index)
    selection = preparation = None
    if screen is not None:
        selection = FixedPAOSubspaceSelection(
            columns, support, canonical, overlap_keep, complete, metric_keep)
        preparation = screen, _SharedPAOPullback(
            target_pullback, preprojection_pullback, products_pullback, index)
    return ao, norm_keep, span_keep, selection, preparation


def _pao_products(pao_coeff, overlap):
    """Full-AO products shared by all fixed PAO selections in one invocation."""
    overlap_pao = overlap @ pao_coeff
    return pao_coeff.T.conj() @ overlap_pao, overlap_pao


def _rebuild_selected_pao_preprojection(
    common, pao_products=None, *, selection, representation_ao_indices,
):
    """Rebuild a selected PAO span using only local blocks of shared products."""
    s1e = common.s1e
    columns = selection.parent_columns
    if pao_products is None:
        # A standalone endpoint has no other consumers: restrict its global
        # products to the selected parents instead of all system PAOs.
        gram, overlap_pao = _pao_products(common.pao_coeff[:, columns], s1e)
        product_columns = numpy.arange(len(columns))
    else:
        parent_gram, overlap_pao = pao_products
        gram = parent_gram[numpy.ix_(columns, columns)]
        product_columns = columns
    gram = 0.5 * (gram + gram.T.conj())
    gram_e, gram_v = scipy.linalg.eigh(
        gram, deg_thresh=max(_PAO_ORTH_THRESHOLD, 1e-9)
    )
    canonical_keep = selection.canonical_keep
    del gram_e
    # Normalize in parent coordinates. Materializing P_J A would create a
    # full-AO orbital frame and repeat S times that frame for every group.
    transform = _cholesky_metric_orthonormalize(gram_v[:, canonical_keep], gram)

    support_ao = selection.support_ao_indices
    tmp = overlap_pao[numpy.ix_(support_ao, product_columns)] @ transform
    support_metric = s1e[numpy.ix_(support_ao, support_ao)]
    projected = np.linalg.solve(support_metric, tmp)
    projected_overlap = tmp.T.conj() @ projected
    projected_overlap = 0.5 * (
        projected_overlap + projected_overlap.T.conj()
    )
    _, overlap_v = scipy.linalg.eigh(
        projected_overlap, deg_thresh=max(_PAO_ORTH_THRESHOLD, 1e-9)
    )
    rotation = overlap_v[:, selection.overlap_keep][:, selection.completeness_keep]

    representation_ao = numpy.asarray(
        representation_ao_indices, dtype=numpy.int32
    )
    if _all_columns(representation_ao, s1e.shape[0]):
        # The full-basis projection is identity, with no cancelling solve.
        return common.pao_coeff[:, columns] @ (transform @ rotation)
    if numpy.array_equal(support_ao, representation_ao):
        # Reuse the live solve, preserving its overlap/PAO response.
        return projected @ rotation
    rhs = (overlap_pao[numpy.ix_(representation_ao, product_columns)] @ transform) @ rotation
    return np.linalg.solve(s1e[numpy.ix_(representation_ao, representation_ao)], rhs)


def _rebuild_selected_pao_space(
    common,
    selection,
    representation_ao_indices,
    occupied_for_projection,
    *,
    boys_metric_threshold=None,
    preprojection=None,
):
    """Replay continuous PAO transformations with all labels held fixed.

    A supplied preprojection must be the live differentiable output for
    these PAO labels and AO supports. Only the occupied projection and final
    metric normalization depend on the individual target.
    """
    candidate = (_rebuild_selected_pao_preprojection(
        common, selection=selection, representation_ao_indices=representation_ao_indices)
        if preprojection is None else preprojection)
    representation_ao = numpy.asarray(representation_ao_indices, dtype=numpy.int32)
    s22 = common.s1e[numpy.ix_(representation_ao, representation_ao)]
    candidate = _orthogonalize(
        occupied_for_projection, candidate, s22
    )
    if boys_metric_threshold is not None:
        _validate_boys_metric_rank(
            candidate, s22, selection.metric_keep,
            boys_metric_threshold, "virtual ED",
        )
    return _fixed_metric_orthonormalize(
        candidate, s22, selection.metric_keep
    )


def _fragment_support(static, fragment_index):
    """Use the saved fragment, AO, and atom ordering for either packet frame."""
    fragment_index = int(fragment_index)
    fragment = static.fragments[fragment_index]
    return (
        fragment_index, fragment,
        numpy.asarray(fragment.extended_ao_indices),
        numpy.asarray(fragment.extended_atoms),
    )


def _positive_pivot_phases(coeff):
    """Choose a reproducible real phase for each local orbital column."""
    pivot_rows = np.argmax(np.abs(coeff), axis=0)
    pivot_values = coeff[pivot_rows, np.arange(coeff.shape[1])]
    return np.where(pivot_values < 0.0, -1.0, 1.0)


def _all_columns(indices, count):
    return numpy.array_equal(
        numpy.asarray(indices), numpy.arange(count, dtype=numpy.int32)
    )


def _project_to_ao_support(coeff, overlap, ao):
    """The projection onto the entire current AO basis is exactly identity."""
    if _all_columns(ao, overlap.shape[0]):
        # Avoid solving S X = S C, including its cancelling overlap VJP.
        return coeff
    return tools.project_mo(coeff, overlap[ao], overlap[numpy.ix_(ao, ao)])


def _project_ed_columns(common, occupied, parent, ao):
    """Project occupied targets and raw PAOs with one AO overlap solve."""
    nocc = occupied.shape[1]
    columns = np.concatenate((occupied, common.pao_coeff[:, parent]), axis=1)
    projected = _project_to_ao_support(columns, common.s1e, ao)
    return projected[:, :nocc], projected[:, nocc:]


_ED_PAO_COMPLETENESS_MARGIN = 1e-4


def _local_ed_pao_space(common, parent, ao, occupied, thresholds, *, selection=None,
                        projected=None):
    """Select/replay individual PAOs with one local Gram rank decomposition.

    The squared ED norm must be at least ``max(0, ed_pao - 1e-4)``; hence
    the default .995 accepts .9949. ``ed_pao_rank`` applies to the Gram of
    individually normalized projected columns. ED MP2 retains their small
    occupied overlap; cross-orthogonalization is deferred to the LIS.
    Selection and replay
    share this live computation, whose ordinary JAX tape supplies the VJP.
    """
    if not len(parent):
        raise RuntimeError('Boys ED has no parent PAOs; rebuild domains')
    overlap = common.s1e[numpy.ix_(ao, ao)]
    if projected is None:
        projected = _project_to_ao_support(common.pao_coeff[:, parent], common.s1e, ao)
    norm2 = np.real(np.sum(projected.conj() * (overlap @ projected), axis=0))
    host_norm2 = _host_array(jax.lax.stop_gradient(norm2))
    if not numpy.isfinite(host_norm2).all():
        raise RuntimeError('nonfinite individual ED PAO completeness; rebuild domains')
    cutoff = max(0., thresholds.ed_pao - _ED_PAO_COMPLETENESS_MARGIN)
    complete = numpy.flatnonzero((host_norm2 >= cutoff)
                                 & (host_norm2 > thresholds.metric_rank)).astype(numpy.int32)
    if selection is not None:
        if not numpy.array_equal(selection.support_ao_indices, ao):
            raise ValueError('saved local ED PAO support differs from the ED AO support')
        if not numpy.array_equal(complete, selection.completeness_keep):
            raise RuntimeError('individual ED PAO completeness changed; rebuild domains')
        complete = selection.completeness_keep
    if not len(complete):
        raise RuntimeError('Boys ED has no individually complete PAOs; rebuild domains')
    candidate = projected[:, complete] / np.sqrt(norm2[complete])[None, :]
    virtual, metric = _metric_space(candidate, overlap, thresholds.ed_pao_rank)
    if selection is not None and not numpy.array_equal(metric, selection.metric_keep):
        raise RuntimeError('Boys virtual ED metric rank changed; rebuild domains')
    if not len(metric):
        raise RuntimeError('Boys ED has no retained virtual space; rebuild domains')
    return virtual, (complete, metric)


def _rebuild_local_virtual_subspace(
    common, selection, ao, occupied_local, *, boys_metric_threshold=None,
):
    """Retain the DLNO PAO subspace without rotating fully retained modes.

    The canonical PAO rank selection is unchanged. A support-overlap
    eigensolver is needed only when its output columns are subsequently
    truncated; when every column survives, that rotation adds no subspace
    information and has an unstable gauge near an identity overlap.
    """
    overlap = common.s1e
    parent = common.pao_coeff[:, selection.parent_columns]
    gram = parent.T.conj() @ overlap @ parent
    gram = 0.5 * (gram + gram.T.conj())
    _, canonical_vectors = scipy.linalg.eigh(
        gram, deg_thresh=max(_PAO_ORTH_THRESHOLD, 1e-9)
    )
    pao_orth = _cholesky_metric_orthonormalize(
        parent @ canonical_vectors[:, selection.canonical_keep], overlap
    )
    if (_all_columns(selection.overlap_keep, pao_orth.shape[1])
            and _all_columns(selection.completeness_keep, pao_orth.shape[1])):
        candidate = pao_orth
    else:
        support_ao = numpy.asarray(selection.support_ao_indices)
        tmp = overlap[support_ao] @ pao_orth
        support_metric = overlap[numpy.ix_(support_ao, support_ao)]
        projected_overlap = tmp.T.conj() @ np.linalg.solve(
            support_metric, tmp
        )
        projected_overlap = 0.5 * (
            projected_overlap + projected_overlap.T.conj()
        )
        _, overlap_vectors = scipy.linalg.eigh(
            projected_overlap,
            deg_thresh=max(_PAO_ORTH_THRESHOLD, 1e-9),
        )
        candidate = pao_orth @ overlap_vectors[:, selection.overlap_keep]
        candidate = candidate[:, selection.completeness_keep]

    overlap22 = overlap[numpy.ix_(ao, ao)]
    candidate = _project_to_ao_support(candidate, overlap, ao)
    candidate = _orthogonalize(
        occupied_local, candidate, overlap22
    )
    if boys_metric_threshold is not None:
        _validate_boys_metric_rank(
            candidate, overlap22, selection.metric_keep,
            boys_metric_threshold, "virtual ED",
        )
    return _fixed_metric_orthonormalize(
        candidate, overlap22, selection.metric_keep
    )


def _stable_virtual_frame(
    common, fragment, ao, overlap22, virtual_subspace,
    virtual_anchor_columns,
):
    """Replay the retained-space projector onto saved QR-selected parents.

    Only discrete parent labels are fixed. The projector, PAOs, overlap and
    Cholesky normalization retain their full response. Contracting S21 with
    selected parents directly avoids the historical all-parent ED solve:
    V^H S22 solve(S22, S21 P) = V^H S21 P.
    """
    columns = _validate_virtual_anchor_columns(
        virtual_anchor_columns, fragment.strong_virtual.parent_columns,
        virtual_subspace.shape[1],
    )
    if not columns:
        return virtual_subspace, columns
    cross = virtual_subspace.T.conj() @ (
        common.s1e[ao] @ common.pao_coeff[:, columns]
    )
    projected = virtual_subspace @ cross
    return _cholesky_metric_orthonormalize(projected, overlap22), columns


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


def _host(value):
    return numpy.asarray(jax.device_get(jax.lax.stop_gradient(value)))


def select_boys_ed_frame(common, static, index):
    """Select ranks/anchors and construct a frame in one differentiable pass."""
    fragment = static.fragments[index]
    ao, atoms = fragment.extended_ao_indices, fragment.extended_atoms
    partners = fragment.strong_fragments
    overlap = common.s1e[numpy.ix_(ao, ao)]
    targets = np.concatenate([
        common.fragment_occupied_data[int(p)].iao_coeff for p in partners], axis=1)
    if static.ao_atom_slices is None:
        raise ValueError('pending ED selection requires atom AO slices; rebuild domain plans')
    parent_ao = numpy.concatenate([numpy.arange(*static.ao_atom_slices[int(atom)])
                                for atom in fragment.pao_center_atoms])
    parent = static.ao2pao_map[parent_ao]
    parent = parent[parent >= 0].astype(numpy.int32)
    occupied, projected_pao = _project_ed_columns(common, targets, parent, ao)
    occupied, occupied_keep = _metric_space(occupied, overlap, static.thresholds.metric_rank)
    if len(occupied_keep) != len(partners):
        raise RuntimeError(f'Boys domain {index} loses occupied target/partner labels; rebuild domains')
    occupied = occupied * _positive_pivot_phases(occupied)
    virtual, (complete, metric) = _local_ed_pao_space(
        common, parent, ao, occupied, static.thresholds, projected=projected_pao)
    selection = EDLocalPAOSelection(parent, ao, complete, metric)
    anchors = _select_virtual_anchor_columns(
        _host(virtual), _host(common.s1e[ao]), _host(common.pao_coeff), parent)
    selected = replace(fragment, strong_occ_metric_keep=occupied_keep,
                       strong_virtual=selection, virtual_anchor_columns=anchors)
    virtual, _ = _stable_virtual_frame(common, selected, ao, overlap, virtual, anchors)
    virtual = virtual * _positive_pivot_phases(virtual)
    return BoysEDFrame(occupied, virtual, ao, atoms, fragment.target_index, anchors), selected


def resolve_group(static, group, selected):
    """Return new immutable labels for this group; keep other plans untouched."""
    fragments = list(static.fragments)
    for index, original in enumerate(fragments):
        same_plan = (original.strong_virtual is None and all(
            numpy.array_equal(getattr(original, name), getattr(selected, name))
            for name in ('strong_fragments', 'extended_ao_indices', 'pao_center_atoms')))
        if index not in group.fragment_indices and not same_plan:
            continue
        fragments[index] = replace(original, strong_occ_metric_keep=selected.strong_occ_metric_keep,
                                   strong_virtual=selected.strong_virtual,
                                   virtual_anchor_columns=selected.virtual_anchor_columns)
    return replace(static, fragments=tuple(fragments),
                   ed_selection_pending=any(f.strong_virtual is None for f in fragments))


def materialize_domain_selections(mf, static, *, common=None):
    """Explicitly resolve labels for inspection/export, retaining no frames.

    Calculation drivers instead resolve only their current fragment and use
    its frame immediately. This helper is for consumers requesting all ranks.
    """
    common = rebuild_domain_data(mf, static) if common is None else common
    for group in build_domain_groups(static):
        index = group.representative_index
        if static.fragments[index].strong_virtual is None:
            _, selected = select_boys_ed_frame(common, static, index)
            static = resolve_group(static, group, selected)
    return static


def build_boys_ed_frame(common, static, fragment_index, *, virtual_anchor_columns=None):
    """Replay a finite Boys ED with full ordered occupied label retention.

    The target slot is the position of its fragment in strong_fragments. It
    labels an orthogonalized column, not the original projected Boys orbital.
    Saved reference orbitals, supports and anchors do not freeze response.
    """
    if not isinstance(static, DomainSelections) or static.lo_type != "boys":
        raise TypeError("static must be DLNO Boys DomainSelections")
    fragment_index, fragment, ao, atoms = _fragment_support(static, fragment_index)
    if fragment.strong_virtual is None and static.ed_selection_pending:
        if virtual_anchor_columns is not None:
            raise ValueError('pending ED selection cannot override virtual anchors')
        return select_boys_ed_frame(common, static, fragment_index)[0]
    partners = numpy.asarray(fragment.strong_fragments)
    if (partners.ndim != 1 or partners.dtype.kind not in "iu" or len(set(partners.tolist())) != partners.size
            or numpy.any(partners < 0) or numpy.any(partners >= len(static.fragments))):
        raise ValueError(f"Boys domain {fragment_index} has invalid ordered strong partners")
    target_positions = numpy.flatnonzero(partners == fragment_index)
    if (target_positions.size != 1 or fragment.target_index != int(target_positions[0])):
        raise ValueError(f"Boys domain {fragment_index} must retain its unique local target label")
    nocc = partners.size
    if not numpy.array_equal(fragment.strong_occ_metric_keep, numpy.arange(nocc)):
        raise RuntimeError(f"Boys domain {fragment_index} loses occupied target/partner labels; rebuild domains with tighter support")
    overlap22 = common.s1e[numpy.ix_(ao, ao)]
    candidate = np.concatenate([common.fragment_occupied_data[int(partner)].iao_coeff for partner in partners], axis=1)
    if candidate.shape[1] != nocc:
        raise ValueError("Boys targets require a complete singleton partition")
    projected_pao = None
    if isinstance(fragment.strong_virtual, EDLocalPAOSelection):
        occupied, projected_pao = _project_ed_columns(
            common, candidate, fragment.strong_virtual.parent_columns, ao)
    else:
        occupied = _project_to_ao_support(candidate, common.s1e, ao)
    occupied_metric = occupied.T.conj() @ overlap22 @ occupied
    _validate_boys_metric_rank(occupied, overlap22, fragment.strong_occ_metric_keep,
                               static.thresholds.metric_rank, f"domain {fragment_index} occupied target/partner ED",
                               metric=occupied_metric)
    occupied = _cholesky_metric_orthonormalize(occupied, overlap22, metric=occupied_metric)
    occupied = occupied * _positive_pivot_phases(occupied)
    if virtual_anchor_columns is None:
        virtual_anchor_columns = fragment.virtual_anchor_columns
    if virtual_anchor_columns is None:
        raise ValueError("select virtual anchors from concrete data before preparing the domain")
    columns = tuple(virtual_anchor_columns)

    def virtual_frame(pao, overlap, occupied, projected_pao):
        data = SimpleNamespace(pao_coeff=pao, s1e=overlap)
        if isinstance(fragment.strong_virtual, EDLocalPAOSelection):
            virtual, _ = _local_ed_pao_space(
                data, fragment.strong_virtual.parent_columns, ao, occupied,
                static.thresholds, selection=fragment.strong_virtual,
                projected=projected_pao)
        else:
            virtual = _rebuild_local_virtual_subspace(
                data, fragment.strong_virtual, ao, occupied,
                boys_metric_threshold=static.thresholds.metric_rank)
        virtual, _ = _stable_virtual_frame(
            data, fragment, ao, overlap[numpy.ix_(ao, ao)], virtual, columns)
        return virtual * _positive_pivot_phases(virtual)

    virtual = response('dlno.domain.input_pullback.virtual_frame', virtual_frame,
                       common.pao_coeff, common.s1e, occupied, projected_pao,
                       group=fragment_index)
    return BoysEDFrame(occupied, virtual, ao, atoms, fragment.target_index, columns)
