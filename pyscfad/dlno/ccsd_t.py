# Copyright 2026 The PySCFAD Authors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Fragment triples with symmetric half-Laplace dressing.

The native kernel transforms the external legs of each numerator and keeps
internal contracted legs undressed. The quadrature stays fixed during
differentiation. Full Fock and projector derivatives are retained, including
at degenerate spectra.

At each point the native kernel builds the connected numerator W once. The
spin contraction <W, A(W + L/2)> has a single combined connected cotangent.
The disconnected term L includes the full T2 Fov contribution.
"""
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from pyscf import lib as pyscf_lib
from pyscf.lib import current_memory, param
from scipy.linalg.blas import dgemm

from pyscfad import lib
from pyscfad.lib._threading import dense_blas_threads
from pyscfad.tools import resource_profile
from ._solver_inputs import (
    DEFAULT_TRIPLES_WORKSPACE_GIB, _finite_control, normalize_triples_controls,
)


_TILE_BYTES = 256 * 1024**2


def _fold_vv(block):
    """Adjoint of symmetric unpacking, with one copy of each diagonal."""
    folded = pyscf_lib.hermi_sum(block, axes=(0, 2, 1))
    diag = np.arange(block.shape[1])
    folded[:, diag, diag] = block[:, diag, diag]
    return pyscf_lib.pack_tril(folded)


def _add_transpose_product(out, left, right):
    """out += left.T @ right without a second factor-sized output."""
    # The transpose of each row-major matrix is a Fortran-order BLAS view.
    result = dgemm(1., right.T, left.T, trans_b=True,
                   beta=1., c=out.T, overwrite_c=True)
    if not np.shares_memory(result, out):
        out[:] = result.T


def _add_df_bars(factors, totals, blocks):
    """Pull back Lov.T @ (Lvv, Loo, Lov) for a single quadrature point."""
    lov, loo, lvv = factors
    dov, doo, dvv = totals
    aux, no, nv = lov.shape
    nov = no * nv
    lov, loo = lov.reshape(aux, nov), loo.reshape(aux, -1)
    dov, doo = dov.reshape(aux, nov), doo.reshape(aux, -1)
    gv, go, gg = blocks
    gv = gv.reshape(nov, nv, nv)
    go, gg = go.reshape(nov, -1), gg.reshape(nov, nov)

    # Tile the ia rows. Both the folded vv pairs and the symmetrized ov
    # pairs must stay bounded even for multi-GiB point cotangents.
    row_bytes = 8 * max(nv*nv + lvv.shape[1], nov + aux, 2*aux)
    step = max(1, _TILE_BYTES // row_bytes)
    with dense_blas_threads():
        for start in range(0, nov, step):
            rows = slice(start, start + step)
            left = np.ascontiguousarray(lov[:, rows].T)
            packed = _fold_vv(gv[rows])
            _add_transpose_product(dvv, left, packed)
            dov[:, rows] += lvv @ packed.T
            del packed
            _add_transpose_product(doo, left, go[rows])
            dov[:, rows] += loo @ go[rows].T
            # Both legs of (ia|jb) carry the same Lov factor.
            dov[:, rows] += lov @ (gg[rows].T + gg[:, rows])


class TriplesBars:
    """Keep integral bars only for callers with independent ERI inputs."""

    def __init__(self, inputs, df_factors=None):
        self.factors = None
        if df_factors is not None:
            self.factors = tuple(np.asarray(x, dtype=np.float64) for x in df_factors)
            inputs = (*inputs[:2], *self.factors, *inputs[5:])
        self.values = tuple(np.zeros(x.shape, dtype=np.float64) for x in inputs)

    def add(self, contribution):
        if self.factors is not None:
            _add_df_bars(self.factors, self.values[2:5], contribution[2:5])
        for i, (total, value) in enumerate(zip(self.values, contribution)):
            if self.factors is None or not 2 <= i < 5:
                np.add(total, value, out=total)


def _dressing_cache_bytes(max_memory):
    """Use at most half current process headroom for one node's reverse tape."""
    available = max(0., float(max_memory) - current_memory()[0]) * .5e6
    cap = os.environ.get('PYSCFAD_TRIPLES_DRESSING_CACHE_MB')
    if cap is not None:
        cap = float(cap)
        if not np.isfinite(cap) or cap < 0:
            raise ValueError('PYSCFAD_TRIPLES_DRESSING_CACHE_MB must be finite and nonnegative')
        available = min(available, cap * 1024**2)
    return int(available)


def run_mrcc(inputs, nodes, weights, *, with_grad, max_memory,
             workspace_gib=DEFAULT_TRIPLES_WORKSPACE_GIB, df_factors=None):
    """Evaluate the quadrature and optionally sum input cotangents.

    When DF factors are supplied, accumulate Lov, Loo and Lvv derivatives
    directly at each point in place of the three integral derivatives.
    """
    workspace_gib = _finite_control('workspace_gib', workspace_gib)
    from . import _native_triples as native
    if not getattr(native, 'TRIPLES_CONFIGURABLE_WORKSPACE', False):
        raise RuntimeError('Rebuild pyscfad/cc/cpp for configurable triples workspace')
    start = time.perf_counter()
    inputs = tuple(np.asarray(x, dtype=np.float64) for x in inputs)
    nodes, weights = np.asarray(nodes), np.asarray(weights)
    if nodes.ndim != 1 or nodes.shape != weights.shape or not len(nodes):
        raise ValueError('Triples require matching nonempty nodes and weights')
    if not np.isfinite(weights).all():
        raise ValueError('Triples require finite quadrature weights')
    engine = native.StableTriplesDressing(inputs, full_external=True, mrcc_partition=True)
    no, nv = inputs[0].shape
    ns = inputs[8].shape[1]
    blocks = ns*no*(no+1)//2
    block_bytes = nv**3*8*(2 if with_grad else 1)
    # Leave more of the native workspace available for parallel worker scratch.
    batch = min(32, blocks)
    cap = os.environ.get('PYSCFAD_TRIPLES_NUMERATOR_CACHE_MB')
    if cap is not None:
        cap = float(cap)
        if not np.isfinite(cap) or cap < 0:
            raise ValueError('PYSCFAD_TRIPLES_NUMERATOR_CACHE_MB must be finite and nonnegative')
        batch = min(batch, max(1, int(cap*1024**2)//block_bytes))
    bars = TriplesBars(inputs, df_factors) if with_grad else None
    energies, prepare, kernel, pullback, build, singles, reverse = ([] for _ in range(7))
    maxima = dict(resident_tensor_bytes=0, reverse_buffer_bytes=0,
        deterministic_workspace_bytes=0, numerator_cache_peak_bytes=0,
        rank_four_packing_bytes=0, sampling_threads=0, setup_threads=0,
        occupied_block_batch_size=0, workspace_budget_bytes=0)
    calls = groups = builds = 0
    profile_grouped = os.environ.get('PYSCFAD_TRIPLES_PROFILE_GROUPED', '0') == '1'
    grouped_profile, grouped_spin, grouped_plan, grouped_jobs, grouped_commit = ([] for _ in range(5))
    for node, weight in zip(nodes, weights):
        cache = _dressing_cache_bytes(max_memory) if with_grad else 0
        tick = time.perf_counter()
        prepared = engine.prepare(float(node), cache_limit_bytes=cache)
        prepare.append(time.perf_counter()-tick)
        budget = int(min(workspace_gib * 1024**3,
                         max(0., max_memory-current_memory()[0])*1e6))
        tick = time.perf_counter()
        result = native.triples_mrcc_point(prepared, float(weight), with_grad=with_grad,
            workspace_limit_bytes=budget, block_batch_size=batch, profile_grouped=profile_grouped)
        kernel.append(time.perf_counter()-tick)
        del prepared
        energies.append(result['energy'])
        build.append(result['connected_build_seconds'])
        singles.append(result['singles_seconds'])
        reverse.append(result['connected_reverse_seconds'])
        grouped_profile.append(result['grouped_profile_worker_seconds'])
        grouped_spin.append(result['grouped_spin_wall_seconds'])
        grouped_plan.append(result['grouped_plan_wall_seconds'])
        grouped_jobs.append(result['grouped_jobs_wall_seconds'])
        grouped_commit.append(result['grouped_commit_wall_seconds'])
        for name in maxima:
            maxima[name] = max(maxima[name], result[name])
        calls += result['connected_gemm_calls']
        builds += result['connected_build_blocks']
        groups += result['grouped_adjoint_gemm_calls']
        tick = time.perf_counter()
        if with_grad:
            contribution = engine.pullback(float(node), result.pop('cotangents'), cache_limit_bytes=cache)
            bars.add(contribution)
            del contribution
        pullback.append(time.perf_counter()-tick if with_grad else 0.)
    # Keep the deterministic diagnostics compatible with the fragment API.
    diagnostics = dict(standard_error=0., samples=0, pilot_samples=0, target_met=True,
        adaptive=False, target_standard_error=0., mrcc_partition=True, mrcc_spin_expression=2024,
        asymmetric_dressing=False, one_sided_dressing=False, stable_dressing=True,
        native_dressing=True, streaming_quartic_memory=True, grouped_left_adjoint=True,
        shared_connected_numerator=True, laplace_points=len(nodes),
        laplace_nodes=nodes, laplace_weights=weights, point_weighted_energies=np.array(energies),
        point_weighted_variances=np.zeros(len(nodes)), point_prepare_seconds=np.array(prepare),
        point_pullback_seconds=np.array(pullback), point_kernel_seconds=np.array(kernel),
        point_connected_build_seconds=np.array(build), point_singles_seconds=np.array(singles),
        point_connected_reverse_seconds=np.array(reverse),
        grouped_profile_enabled=profile_grouped,
        point_grouped_profile_worker_seconds=np.array(grouped_profile),
        point_grouped_spin_wall_seconds=np.array(grouped_spin),
        point_grouped_plan_wall_seconds=np.array(grouped_plan),
        point_grouped_jobs_wall_seconds=np.array(grouped_jobs),
        point_grouped_commit_wall_seconds=np.array(grouped_commit),
        laplace_prepare_seconds=sum(prepare), laplace_pullback_seconds=sum(pullback),
        production_seconds=sum(kernel), sampling_seconds=sum(kernel),
        smooth_triples_seconds=time.perf_counter()-start,
        deterministic_blocks=builds, connected_build_blocks=builds, connected_gemm_calls=calls,
        connected_forward_flops=12*blocks*len(nodes)*nv**3*(nv+no),
        grouped_adjoint_gemm_calls=groups, quadrature_point_batches=len(nodes),
        dressing_cache_peak_bytes=engine.peak_cache_bytes,
        diagonal_occupied_points=sum(engine.occupied_diagonal_at(float(t)) for t in nodes),
        diagonal_virtual_points=sum(engine.virtual_diagonal_at(float(t)) for t in nodes),
        selected_occupied_frame=engine.selected_occupied_frame,
        **maxima)
    return (jnp.asarray(sum(energies)), jax.tree_util.tree_map(jnp.asarray, diagnostics)), (
        bars.values if with_grad else None)


def _integral_blocks(eris, no, nv):
    """Reuse materialized integrals in the current ERI frame, including AD.

    Inspect storage directly so cache discovery never evaluates lazy
    properties. Build missing blocks from density-fitting factors.
    """
    names = ('ovvv', 'ovoo', 'ovov')
    stored = getattr(eris, '__dict__', {})
    blocks = [stored.get(name) for name in names]
    if blocks[0] is not None:
        blocks[0] = lib.unpack_tril(blocks[0].reshape(no * nv, -1)).reshape(no, nv, nv, nv)
    if any(value is None for value in blocks):
        bvo = eris.Lov
        if blocks[0] is None:
            blocks[0] = jnp.einsum('Pia,Pbc->iabc', bvo, lib.unpack_tril(eris.Lvv))
        if blocks[1] is None:
            blocks[1] = jnp.einsum('Pia,Pjk->iajk', bvo, eris.Loo)
        if blocks[2] is None:
            blocks[2] = jnp.einsum('Pia,Pjb->iajb', bvo, bvo)
    return tuple(blocks)


def _df_gradient_inputs(eris):
    """Only redirect derivatives of blocks known to be built from these factors."""
    stored = getattr(eris, '__dict__', {})
    if not getattr(eris, '_triples_df_integrals', False) and any(
            stored.get(name) is not None for name in ('ovvv', 'ovoo', 'ovov')):
        return None
    factors = (eris.Lov, eris.Loo, eris.Lvv)
    return factors if all(x is not None for x in factors) else None


def make_solver(controls, grid, *, with_grad):
    """Create the fragment (T) solver for a fixed quadrature grid."""
    from . import _native_triples as native
    controls = normalize_triples_controls(controls, ccsd_t=True)
    nodes, weights, _ = grid
    capabilities = ('TRIPLES_DIAGONAL_VIRTUAL_DRESSING', 'TRIPLES_MRCC_PARTITION',
                    'TRIPLES_DETERMINISTIC_BLOCKS', 'TRIPLES_QUADRATURE_STREAMING',
                    'TRIPLES_GROUPED_ADJOINT')
    if any(not getattr(native, name, False) for name in capabilities):
        raise RuntimeError('Rebuild pyscfad/cc/cpp for deterministic triples')
    workspace_gib = controls.get('workspace_gib', DEFAULT_TRIPLES_WORKSPACE_GIB)
    max_memory = 0.

    def run(inputs, cache):
        df_factors = None
        if cache is not None:
            df_factors = inputs[2:5]
            inputs = (*inputs[:2], *cache, *inputs[5:])
        return run_mrcc(inputs, nodes, weights, with_grad=with_grad,
                        max_memory=max_memory, df_factors=df_factors,
                        workspace_gib=workspace_gib)

    @jax.custom_vjp
    def evaluate(inputs, cache):
        return run(inputs, cache)[0]

    def forward(inputs, cache):
        return run(inputs, cache)

    def backward(bars, output_bar):
        if not resource_profile.enabled() or any(isinstance(value, jax.core.Tracer)
                for value in jax.tree_util.tree_leaves((bars, output_bar))):
            return tuple(output_bar[0] * value for value in bars), None
        with resource_profile.section('dlno.triples.pullback_scale'):
            scaled = tuple(output_bar[0] * value for value in bars)
            jax.block_until_ready(scaled)
        return scaled, None

    evaluate.defvjp(forward, backward)

    def solver(mcc, eris, prjlo, *, t1, t2, verbose=0):
        nonlocal max_memory
        max_memory = getattr(mcc, 'max_memory', param.MAX_MEMORY)
        no = t1.shape[0]
        # The identity frame projector and the physical fragment target are
        # different objects. A partial S retains U and its full response.
        u = jnp.eye(no, dtype=t1.dtype) if prjlo.shape == (no, no) else prjlo.T
        # Cached tensors retain the same physical integral response as DF
        # construction. Missing blocks are contracted once, outside quadrature.
        tensors = _integral_blocks(eris, no, t1.shape[1])
        factors = _df_gradient_inputs(eris) if with_grad else None
        # Read cached primals once. The pointwise DF pullback already accounts
        # for their entire response, so no second gradient flows via the cache.
        cache = None
        if factors is not None:
            cache = jax.lax.stop_gradient(tensors)
            tensors = factors
        inputs = (t1, t2, *tensors,
                  eris.fock[:no, no:], eris.fock[:no, :no], eris.fock[no:, no:], u)
        energy, diagnostics = evaluate(inputs, cache) if with_grad else run(inputs, cache)[0]
        return energy, diagnostics

    return solver
