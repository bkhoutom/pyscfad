"""Fragment triples with symmetric half-Laplace dressing.

The native kernel transforms the external legs of each numerator and keeps
internal contracted legs undressed. The quadrature stays fixed during
differentiation. Full Fock and projector derivatives are retained, including
at degenerate spectra.
"""
import jax
import jax.numpy as jnp
import numpy as np
from pyscf.lib import param

from pyscfad import lib
from pyscfad.tools import resource_profile
from .controls import (DEFAULT_TRIPLES_WORKSPACE_GIB, _integer_control,
                       normalize_triples_controls)
from .mrcc_triples import run_mrcc


def make_grid(eocc, evir, *, points=4):
    """Positive fitted triples quadrature, fixed during differentiation.

    The fit targets both 1/D and 1/D^2. Report the largest relative error
    for each on a dense grid of positive denominators D.
    """
    from .laplace import fit_grid
    points = _integer_control('triples_laplace_points', points)
    lo = 3 * float(np.min(evir) - np.max(eocc))
    hi = 3 * float(np.max(evir) - np.min(eocc))
    if lo <= 0:
        raise ValueError('smooth triples requires a positive occupied-virtual gap')
    delta = np.geomspace(lo, hi, 300)
    probability = (delta / hi)**2
    probability /= probability.sum()
    try:
        nodes, weights = fit_grid(delta, 100 * probability, points, .1)
    except RuntimeError:
        nodes, weights = fit_grid(delta, probability, points, .1)
    dense = np.geomspace(lo, hi, 10001)
    kernel = np.exp(-dense[:, None] * nodes)
    return nodes, weights, dict(kind='fitted', denominator_bounds=[lo, hi],
        points=points, lambda_gradient=.1,
        max_relative_energy_error=float(np.max(np.abs(dense * (kernel @ weights) - 1))),
        max_relative_derivative_error=float(np.max(np.abs(
            dense**2 * (kernel @ (weights * nodes)) - 1))))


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
