"""Deterministic triples energy and response in the symmetric Laplace partition.

At each point the native kernel builds the connected numerator W once. The
spin contraction <W, A(W + L/2)> has a single combined connected cotangent.
The disconnected term L includes the full T2 Fov contribution.
"""
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from pyscf.lib import current_memory

from .controls import DEFAULT_TRIPLES_WORKSPACE_GIB, _finite_control
from ._triples_bars import TriplesBars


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
