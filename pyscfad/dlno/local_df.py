# Copyright 2026 The PySCFAD Authors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Local density fitting, projected Fock blocks and auxiliary compression.

Use differentiable projections for coupled-cluster inputs. Scalar MP2
uses a host factor view and an explicit integral pullback to avoid a
second full-sized factor. Auxiliary response keeps the selected rank fixed.
"""
from dataclasses import dataclass
import math
import numbers
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from pyscf import lib
from scipy.linalg import eigh, solve_triangular
from scipy.linalg.blas import get_blas_funcs

from pyscfad import numpy as ad_np
from pyscfad.lib._threading import dense_blas_threads
from pyscfad.tools import resource_profile
from ._solver_inputs import validate_full_result, validate_input_cotangents
from .timings import response


def basis_kwargs(correlation_auxbasis):
    """Keep the existing call path unchanged when no override is requested."""
    return ({} if correlation_auxbasis is None else
            {'correlation_auxbasis': correlation_auxbasis})


def selection_auxbasis(mf, correlation_auxbasis):
    """Inherit the run configuration on a detached selection callback only."""
    if correlation_auxbasis is None:
        return getattr(mf, '_dlno_correlation_auxbasis', None)
    return correlation_auxbasis


def basis_identity(mf, correlation_auxbasis):
    from ._checkpoint import scientific_digest
    basis = mf.with_df.auxbasis if correlation_auxbasis is None else correlation_auxbasis
    return scientific_digest(basis)


def validate_selection_basis(mf, static, correlation_auxbasis):
    saved = getattr(static, 'correlation_basis_identity', None)
    if saved is None and correlation_auxbasis is not None:
        # Existing exact-screening/LIS selections used the SCF fit. Multipole
        # domains depend only on orbitals/Fock and may be reused with any fit.
        from .ccsd import CCSDSelections
        if (isinstance(static, CCSDSelections)
                or getattr(static, 'pair_energy_model', None) == 'exact'):
            saved = basis_identity(mf, None)
    if saved is not None and saved != basis_identity(mf, correlation_auxbasis):
        raise ValueError('correlation_auxbasis differs from the saved selection; '
                         'rebuild selections with the requested fitting basis')


def can_reuse_scf_df(mf, correlation_auxbasis):
    """Whether the cached SCF source safely represents this correlation fit.

    Explicit overrides require identical specifications and a matching built
    auxiliary molecule. Automatic SCF basis selection and unattested sources
    stay on the separate direct path. This changes execution, not metadata.
    """
    fitting = mf.with_df
    get_source = getattr(fitting, '_get_cderi_source', None)
    source = get_source() if get_source is not None else fitting._cderi
    if source is None:
        return False
    if correlation_auxbasis is None:
        return True
    from ._checkpoint import scientific_digest
    if (fitting.auxbasis is None or
            scientific_digest(fitting.auxbasis) != scientific_digest(correlation_auxbasis)):
        return False
    auxiliary = getattr(fitting, 'auxmol', None)
    if auxiliary is None:
        return False
    # Auxiliary centers must follow the same geometry leaves. Independently
    # edited/traced fitting exponents or coefficients are not represented by
    # the static basis specification and cannot attest an identical fit.
    if (getattr(auxiliary, 'coords', None) is not getattr(mf.mol, 'coords', None)
            or getattr(auxiliary, 'exp', None) is not None
            or getattr(auxiliary, 'ctr_coeff', None) is not None):
        return False
    from pyscfad.df.addons import make_auxmol
    expected = make_auxmol(mf.mol, correlation_auxbasis)
    # These are fixed integral descriptors, not differentiable geometry leaves.
    # Checking the actual descriptors also rejects manually supplied auxmols
    # whose public basis label happens to match the SCF configuration.
    return (auxiliary.cart == expected.cart
            and scientific_digest(auxiliary._basis) == scientific_digest(expected._basis)
            and np.array_equal(auxiliary._atm, expected._atm)
            and np.array_equal(auxiliary._bas, expected._bas)
            and np.array_equal(auxiliary._env, expected._env))


def cache_mode(*, default='half'):
    mode = os.environ.get('PYSCFAD_LNO_SHARED_LOCAL_DF_CACHE_MODE', default).lower()
    if mode not in ('direct', 'half'):
        raise ValueError('PYSCFAD_LNO_SHARED_LOCAL_DF_CACHE_MODE must be direct or half')
    return mode


def configure_cache(scope, *, default='half'):
    """Choose the forward cache, preserving explicit user configuration."""
    mode = cache_mode(default=default)
    scope.receipt['cache_mode'] = mode
    if mode == 'half':
        from pyscfad.lno._df_half import HalfTransformedDFCache
        scope.half = HalfTransformedDFCache(scope)


def _symmetric_fock_block(fock, coeff):
    """Preserve the real symmetric Fock contract after projection roundoff."""
    block = coeff.T @ fock @ coeff
    # Keep this projection in the AD graph so both transpose paths respond.
    return 0.5 * (block + block.T)


def project_ad_inputs(mf, fock, occupied_coeff, virtual_coeff, atoms, *, aux_atoms, group=None,
                      correlation_auxbasis=None):
    """Use one occupied/virtual frame for both Fock blocks and DF factors."""
    from pyscfad.lno import df as lno_df
    co, cv = occupied_coeff, virtual_coeff
    nocc, nvir = co.shape[1], cv.shape[1]
    coeff = ad_np.concatenate((co, cv), axis=1)
    B = lno_df.get_local_Lov(
        mf, coeff, nocc, atoms, integral_direct=True, aux_atmlst=aux_atoms,
        **basis_kwargs(correlation_auxbasis),
    )
    foo, fvv = response('dlno.domain.input_pullback.local_fock_blocks',
                        lambda f, o, v: (_symmetric_fock_block(f, o),
                                         _symmetric_fock_block(f, v)),
                        fock, co, cv, group=group)
    return {
        "foo": foo,
        "fvv": fvv,
        "B": B.reshape((-1, nocc, nvir)),
    }


def prepare_inputs(mf, common, static, fragment_index, *, return_frame=False,
                   correlation_auxbasis=None):
    """Prepare exactly three tensors in one fixed, labelled finite Boys frame.

    ``common`` is rebuilt by the independent Boys ``rebuild_domain_data``.
    The saved selection owns the target's local slot, retained virtual ranks
    and concrete PAO anchors. That discrete metadata stays outside the
    differentiable tensor packet. Local AO and
    auxiliary supports remain finite through ``get_local_Lov``.

    With ``return_frame=True``, return ``((inputs, (co, cv)), frame)``.
    The coefficient pair is a differentiable output; the full frame is VJP
    auxiliary data carrying the discrete supports and labels. A caller can
    seed both outputs to join downstream frame response with DF/Fock response
    in one preparation pullback.
    """
    from .domain_orbitals import build_boys_ed_frame
    frame = build_boys_ed_frame(common, static, fragment_index)
    ao = np.asarray(frame.extended_ao_indices)
    inputs = project_ad_inputs(
        mf, common.fock[np.ix_(ao, ao)], frame.occupied_coeff,
        frame.virtual_coeff, frame.extended_atoms, group=fragment_index,
        aux_atoms=static.fragments[fragment_index].pao_center_atoms,
        **basis_kwargs(correlation_auxbasis),
    )
    if return_frame:
        return (inputs, (frame.occupied_coeff, frame.virtual_coeff)), frame
    return inputs


def prepare_boys_group_inputs(mf, common, static, group, *, return_frame=False,
                              correlation_auxbasis=None):
    """Prepare three tensors once in the group's saved representative frame.

    The full occupied partner space is retained. Group membership and target
    slots stay outside the differentiable tensor dictionary.
    """
    return prepare_inputs(mf, common, static, group.representative_index,
                          return_frame=return_frame, **basis_kwargs(correlation_auxbasis))


def project_host_inputs(mf, fock, co, cv, atoms, *, aux_atoms, with_grad,
                        correlation_auxbasis=None, group=None):
    """Return logical B[P,i,a] in native storage and an explicit input VJP."""
    from pyscfad.lno import df as lno_df
    from pyscfad.lno._df_direct import _local_direct_nr_e2_impl, _local_direct_nr_e2_bwd

    nocc, nvir = co.shape[1], cv.shape[1]
    slices = (0, nocc, nocc, nocc + nvir)

    def small_inputs(current_mf, current_fock, occupied, virtual):
        mol = lno_df.make_local_mol(current_mf.mol, atoms)
        auxmol = lno_df.make_local_auxmol(current_mf, aux_atoms, correlation_auxbasis)
        coeff = ad_np.concatenate((occupied, virtual), axis=1)
        foo, fvv = response('dlno.domain.input_pullback.local_fock_blocks',
            lambda f, o, v: (_symmetric_fock_block(f, o), _symmetric_fock_block(f, v)),
            current_fock, occupied, virtual, group=group)
        return mol, auxmol, coeff, foo, fvv

    if with_grad:
        small, small_pullback = jax.vjp(small_inputs, mf, fock, co, cv)
    else:
        small = small_inputs(mf, fock, co, cv)
    mol, auxmol, coeff, foo, fvv = small
    max_memory = min(mf.mol.max_memory, lib.current_memory()[0] + mf.with_df.max_memory)
    if nocc and nvir:
        fitted = _local_direct_nr_e2_impl(mol, auxmol, coeff, max_memory, slices, host=True)
    else:
        # Empty orbital pairs have no DF dependence, even for singular metrics.
        fitted = np.empty((auxmol.nao, nocc * nvir), order='F')
    # This is a NumPy view: splitting the last dimension preserves its (ia)
    # order while P stays contiguous. No second full factor is retained.
    b = fitted.reshape(fitted.shape[0], nocc, nvir)
    inputs = dict(foo=foo, fvv=fvv, B=b)
    if not with_grad:
        return inputs, None

    def pullback(bars):
        if nocc and nvir:
            b_bar = np.asarray(bars['B']).reshape(fitted.shape)
            mol_bar, aux_bar, coeff_bar = _local_direct_nr_e2_bwd(
                max_memory, slices, (mol, auxmol, coeff, fitted), b_bar)
        else:
            mol_bar, aux_bar, coeff_bar = jax.tree_util.tree_map(ad_np.zeros_like, (mol, auxmol, coeff))
        return small_pullback((mol_bar, aux_bar, coeff_bar, bars['foo'], bars['fvv']))

    return inputs, pullback


def apply_selected_pullback(pullback, inputs, result, *, energy_bar=1.0):
    """Apply unit-seed bars to an already-created preparation VJP.

    ``inputs`` is the differentiable output returned alongside ``pullback`` by
    ``jax.vjp``. Cast host bars to those output dtypes before applying the
    scalar seed; the existing pullback preserves its primal tree and dtypes.
    This immediate path neither rebuilds preparation nor replays a packet.
    """
    seed = ad_np.asarray(energy_bar)
    if seed.shape != ():
        raise ValueError("energy_bar must be a scalar")
    if not math.isfinite(float(seed)):
        raise ValueError("energy_bar must be finite")
    validate_full_result(result, inputs)
    cotangents = {}
    for name, value in inputs.items():
        if name == 'B' and isinstance(value, np.ndarray):
            bar = np.asarray(result['cotangents'][name], dtype=value.dtype)
            cotangents[name] = bar if float(seed) == 1.0 else bar * float(seed)
        else:
            cotangents[name] = ad_np.asarray(result['cotangents'][name], dtype=value.dtype) * seed
    return pullback(cotangents)


def apply_input_pullback(pullback, inputs, cotangents):
    """Apply matrix VJP bars, which already include all output cotangent seeds."""
    validate_input_cotangents(cotangents, inputs)
    return pullback({name: ad_np.asarray(cotangents[name], dtype=value.dtype)
                     for name, value in inputs.items()})


def normalize_tolerance(tol, *, name="lis_aux_svd_tol"):
    """Return a positive finite real cutoff, or None for disabled compression."""
    if tol is None:
        return None
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, numbers.Real):
        raise TypeError(f'{name} tolerance must be a nonnegative finite real number')
    value = float(tol)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f'{name} tolerance must be a nonnegative finite real number')
    return value if value > 0 else None


@dataclass(frozen=True)
class AuxiliarySelection:
    """Fixed retained rank and auxiliary anchor for explicit selection replay."""
    rank: int
    anchor: object


def _packing(nmo, dtype):
    rows, cols = np.tril_indices(nmo)
    weights = np.sqrt(np.where(rows == cols, 1., 2.)).astype(dtype)
    return rows, cols, weights


def _unpack(matrix, nmo):
    rows, cols, weights = _packing(nmo, matrix.dtype)
    result = np.zeros((matrix.shape[0], nmo, nmo), dtype=matrix.dtype)
    values = matrix / weights
    result[:, rows, cols] = values
    result[:, cols, rows] = values
    return result


def _auxiliary_eigensystem(matrix, tol, selection=None):
    """Return descending auxiliary eigenpairs without unused right vectors.

    The auxiliary Gram is smaller for wide factors. Its roundoff is absolute
    on the scale of the largest eigenvalue, so use the direct SVD when that
    uncertainty could change a cutoff decision or the replay boundary.
    Tall factors retain the thin SVD and its implicit left null space.
    """
    timings = dict(gram_s=0., eigensolve_s=0., svd_s=0.)
    naux, npair = matrix.shape
    method = 'svd_tall'
    if naux <= npair:
        start = time.perf_counter()
        # f2py expects column-major storage. A C-order factor's transpose is
        # already a Fortran-order view; SYRK's transpose flag avoids copying
        # the full factor while still forming matrix @ matrix.T.
        if matrix.flags.f_contiguous:
            operand, trans, layout = matrix, 0, 'F'
        elif matrix.flags.c_contiguous:
            operand, trans, layout = matrix.T, 1, 'C'
        else:
            operand, trans, layout = np.asfortranarray(matrix), 0, 'strided'
        timings.update(gram_copy_s=time.perf_counter() - start,
                       gram_copy_bytes=matrix.nbytes if layout == 'strided' else 0,
                       gram_input_order=layout, gram_trans=trans)
        syrk = get_blas_funcs('syrk', (operand,))
        multiply_start = time.perf_counter()
        gram = syrk(1., operand, trans=trans, lower=1)
        timings['gram_multiply_s'] = time.perf_counter() - multiply_start
        timings['gram_s'] = time.perf_counter() - start
        start = time.perf_counter()
        values, vectors = eigh(gram, lower=True, overwrite_a=True, driver='evd')
        values, vectors = values[::-1].copy(), vectors[:, ::-1].copy()
        timings['eigensolve_s'] = time.perf_counter() - start
        resolution = np.finfo(values.dtype).eps * max(matrix.shape) * abs(values[0])
        uncertain = values[-1] < -resolution
        if selection is None:
            uncertain = uncertain or np.any(np.abs(values - tol) <= resolution)
        elif isinstance(selection.rank, numbers.Integral) and 0 < selection.rank < naux:
            rank = selection.rank
            uncertain = uncertain or values[rank-1] - values[rank] <= 2 * resolution
        if not uncertain:
            # Roundoff can make a discarded zero eigenvalue slightly negative.
            return vectors, np.maximum(values, 0.), dict(method='gram_eigh', **timings)
        method = 'svd_cutoff_fallback'
    start = time.perf_counter()
    left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    timings['svd_s'] = time.perf_counter() - start
    return left, singular ** 2, dict(method=method, **timings)


class AuxiliaryCompressor:
    """One fragment's fixed selection; eigenpairs live only in its VJP."""

    def __init__(self, tol, *, selection=None):
        self.tol = normalize_tolerance(tol)
        self.selection = selection
        self.diagnostics = {}

        @jax.custom_vjp
        def compress(factors):
            return self._forward(factors)[0]

        def forward(factors):
            return self._forward(factors)

        def backward(residual, cotangent):
            before = time.perf_counter()
            with resource_profile.section('lis_aux_svd_pullback'):
                gradient = _pullback(residual, cotangent)
                jax.block_until_ready(gradient)
            self.diagnostics['pullback_s'] = time.perf_counter() - before
            return (gradient,)

        compress.defvjp(forward, backward)
        self._compress = compress

    def __call__(self, factors):
        return self._compress(factors)

    def _forward(self, factors):
        before = time.perf_counter()
        naux, nmo, nmo1 = factors.shape
        if nmo != nmo1:
            raise ValueError('auxiliary factors must have square orbital-pair dimensions')
        if self.tol is None:
            self.diagnostics.update(original_naux=naux, retained_naux=naux,
                                    cutoff=0., forward_s=time.perf_counter() - before,
                                    pullback_s=0.)
            return factors, None

        with (resource_profile.section('lis_aux_svd_forward', original_naux=naux),
              dense_blas_threads()):
            array = np.asarray(factors)
            if np.iscomplexobj(array):
                raise TypeError('auxiliary SVD compression requires real factors')
            rows, cols, weights = _packing(nmo, array.dtype)
            matrix = array[:, rows, cols] * weights
            left, eigenvalues, decomposition = _auxiliary_eigensystem(
                matrix, self.tol, self.selection)
            self.diagnostics.update(decomposition)
            if self.selection is None:
                rank = int(np.count_nonzero(eigenvalues > self.tol))
                if rank == 0:
                    raise ValueError('auxiliary SVD tolerance discards every auxiliary direction')
                anchor = left[:, :rank].copy() if rank < naux else None
                if anchor is not None:
                    anchor.flags.writeable = False
                self.selection = AuxiliarySelection(rank, anchor)
            rank = self.selection.rank
            if not isinstance(rank, numbers.Integral) or not 0 < rank <= min(matrix.shape):
                raise ValueError('fixed auxiliary selection has an invalid retained rank')
            kept = float(eigenvalues[rank - 1])
            discarded = float(eigenvalues[rank]) if rank < len(eigenvalues) else 0.
            gap = kept - discarded
            discarded_weight = float(np.sum(eigenvalues[rank:]))
            total_weight = float(np.sum(eigenvalues))
            self.diagnostics.update(
                original_naux=naux, retained_naux=rank, cutoff=self.tol,
                boundary_kept_eigenvalue=kept,
                boundary_discarded_eigenvalue=discarded,
                boundary_gap=gap, discarded_weight=discarded_weight,
                relative_discarded_weight=discarded_weight / total_weight if total_weight else 0.,
                pullback_s=0.)
            if rank == naux:
                result, residual = factors, None
            else:
                # A genuine boundary degeneracy has no unique retained response.
                resolution = np.finfo(eigenvalues.dtype).eps * max(matrix.shape) * eigenvalues[0]
                if gap <= resolution:
                    raise ValueError('auxiliary retained/discarded boundary is degenerate')
                anchor = np.asarray(self.selection.anchor)
                if anchor.shape != (naux, rank):
                    raise ValueError('fixed auxiliary anchor has incompatible dimensions')
                retained = left[:, :rank]
                projected = retained @ (retained.T @ anchor)
                try:
                    chol = np.linalg.cholesky(projected.T @ projected)
                except np.linalg.LinAlgError as error:
                    raise ValueError('fixed auxiliary anchor no longer spans the retained space') from error
                inverse = solve_triangular(chol.T, np.eye(rank, dtype=array.dtype), lower=False)
                frame = projected @ inverse
                compressed = frame.T @ matrix
                result = jnp.asarray(_unpack(compressed, nmo))
                # No full factors are saved on the compressor itself.
                residual = tuple(jnp.asarray(value) for value in
                                 (matrix, left, eigenvalues, anchor, projected,
                                  chol, inverse, frame))
            self.diagnostics['forward_s'] = time.perf_counter() - before
            return result, residual


def _pullback(residual, cotangent):
    if residual is None:
        return cotangent
    matrix, left, eigenvalues, anchor, projected, chol, inverse, frame = residual
    rank = frame.shape[1]
    nmo = cotangent.shape[1]
    rows, cols, weights = _packing(nmo, cotangent.dtype)
    # Adjoint of symmetric unpacking: both off-diagonal output entries count.
    packed_bar = (cotangent[:, rows, cols]
                  + jnp.where(rows == cols, 0., cotangent[:, cols, rows])) / weights
    matrix_bar = _matrix_pullback(residual, packed_bar)

    # Adjoint of lower-triangle weighted packing (upper input entries unused).
    gradient = jnp.zeros((matrix.shape[0], nmo, nmo), dtype=matrix_bar.dtype)
    return gradient.at[:, rows, cols].set(matrix_bar * weights)


def _matrix_pullback(residual, matrix_cotangent, *, xp=jnp):
    """Adjoint of the anchored spectral projection, for any pair layout."""
    matrix, left, eigenvalues, anchor, projected, chol, inverse, frame = residual
    rank = frame.shape[1]
    matrix_bar = frame @ matrix_cotangent
    frame_bar = matrix @ matrix_cotangent.T

    # Q = Y L^-T, LL^T = Y^T Y. Differentiate this exact forward gauge.
    projected_bar = frame_bar @ inverse.T
    inverse_bar = projected.T @ frame_bar
    chol_bar = -inverse @ inverse_bar.T @ inverse
    middle = chol.T @ chol_bar
    middle = xp.tril(middle) - .5 * xp.diag(xp.diag(middle))
    gram_bar = inverse @ middle @ inverse.T
    projected_bar += projected @ (gram_bar + gram_bar.T)

    retained = left[:, :rank]
    discarded = left[:, rank:]
    # Cross-group projector response; never divide within either spectral group.
    mixing_bar = (projected_bar @ (anchor.T @ retained)
                  + anchor @ (projected_bar.T @ retained))
    if discarded.shape[1]:
        mixing = (discarded.T @ mixing_bar) / (
            eigenvalues[:rank][None, :] - eigenvalues[rank:][:, None])
        matrix_bar += (discarded @ mixing @ (retained.T @ matrix)
                       + retained @ mixing.T @ (discarded.T @ matrix))
    if left.shape[0] > left.shape[1]:
        # The thin SVD omits the left zero eigenspace. Apply its projector
        # without constructing an auxiliary-by-auxiliary identity/projector.
        null_mixing = (mixing_bar - left @ (left.T @ mixing_bar)) / eigenvalues[:rank]
        matrix_bar += null_mixing @ (retained.T @ matrix)

    return matrix_bar


def make_compressor(tol, *, selection=None):
    """Make a fragment-local callback, optionally replaying a fixed selection."""
    return AuxiliaryCompressor(tol, selection=selection)


DEFAULT_MP2_NAF_TOL = 1e-3


def compress_ov(factors, tol=DEFAULT_MP2_NAF_TOL, *, with_grad=False, selection=None):
    """Return ``(B_reduced, pullback, selection, diagnostics)``.

    A supplied selection replays its rank and anchored gauge, useful for
    fixed-selection finite differences. No division within a retained or
    discarded eigenvalue cluster is used. ``None`` or zero disables NAF.
    """
    tol = normalize_tolerance(tol, name='mp2_aux_svd_tol')
    array = np.asarray(factors)
    if array.ndim != 3 or np.iscomplexobj(array):
        raise ValueError('MP2 NAF requires real factors shaped (P, i, a)')
    naux, no, nv = array.shape
    info = dict(cutoff=tol, original_naux=naux, retained_naux=naux,
                forward_s=0., pullback_s=0., method='disabled')
    if tol is None or not array.size:
        return array, (lambda bar: bar) if with_grad else None, selection, info
    start = time.perf_counter()
    with dense_blas_threads():
        matrix = array.reshape(naux, no * nv)
        left, values, decomposition = _auxiliary_eigensystem(matrix, tol, selection)
        if selection is None:
            rank = int(np.count_nonzero(values > tol))
            selection = AuxiliarySelection(rank, left[:, :rank].copy())
        rank = selection.rank
        if not isinstance(rank, (int, np.integer)) or not 0 <= rank <= min(matrix.shape):
            raise ValueError('invalid retained MP2 auxiliary rank')
        info.update(decomposition, retained_naux=int(rank))
        residual = None
        if rank == naux:
            reduced = array
        elif rank == 0:
            reduced = np.empty((0, no, nv), dtype=array.dtype)
        else:
            gap = values[rank-1] - (values[rank] if rank < len(values) else 0.)
            resolution = np.finfo(values.dtype).eps * max(matrix.shape) * values[0]
            if gap <= resolution:
                raise ValueError('MP2 auxiliary retained/discarded boundary is degenerate')
            anchor = np.asarray(selection.anchor)
            if anchor.shape != (naux, rank):
                raise ValueError('fixed MP2 auxiliary anchor has incompatible dimensions')
            retained = left[:, :rank]
            projected = retained @ (retained.T @ anchor)
            chol = np.linalg.cholesky(projected.T @ projected)
            inverse = solve_triangular(chol.T, np.eye(rank), lower=False)
            frame = projected @ inverse
            # P-contiguous storage is shared with the borrowed scalar solver.
            reduced = np.asfortranarray(frame.T @ matrix).reshape(rank, no, nv)
            if with_grad:
                residual = (matrix, left, values, anchor, projected, chol, inverse, frame)
            info.update(boundary_gap=float(gap))
        info.update(forward_s=time.perf_counter()-start,
                    discarded_weight=float(np.sum(values[rank:])))
    if not with_grad:
        return reduced, None, selection, info

    def pullback(cotangent):
        before = time.perf_counter()
        bar = np.asarray(cotangent)
        if bar.shape != reduced.shape:
            raise ValueError('MP2 NAF cotangent has incompatible dimensions')
        with dense_blas_threads():
            if rank == naux:
                result = bar
            elif rank == 0:
                result = np.zeros_like(array)
            else:
                result = _matrix_pullback(residual, bar.reshape(rank, no*nv), xp=np)
                result = np.asfortranarray(result).reshape(array.shape)
        info['pullback_s'] += time.perf_counter()-before
        return result

    return reduced, pullback, selection, info
