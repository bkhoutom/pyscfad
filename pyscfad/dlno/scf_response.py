# Copyright 2026 The PySCFAD Authors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""SCF initialization and the shared molecular gradient response.

Accumulate all fragment and common-frame cotangents before applying the
single SCF pullback. Shared DF and SGX producers own their response scopes.
"""
from contextlib import ExitStack, contextmanager, nullcontext
import gc
import math

import jax
from pyscf import lib

from pyscfad import config_update, numpy as np
from pyscfad.tools import resource_profile
from ._memory import release_memory as _release_memory


def _coordinate_only(mol):
    if any(getattr(mol, name, None) is not None for name in ("exp", "ctr_coeff", "r0")):
        raise NotImplementedError(
            "DLNO molecular gradients differentiate nuclear coordinates only; "
            "build mol with trace_exp=False and trace_ctr_coeff=False, and no r0 leaf"
        )


def fix_restart_mo_phases(mf):
    """Fix canonical phases inside SCF response, copied from native MP2.

    This small numerical helper intentionally has no native DLNO dependency.
    Near-tied maximal AO coefficients use the first row, preserving the
    existing restart gauge even under small converged-SCF roundoff.
    """
    import jax.numpy as jnp

    coeff = jnp.asarray(mf.mo_coeff)
    coeff_abs = jnp.abs(coeff)
    largest = jnp.max(coeff_abs, axis=0)
    near_largest = coeff_abs >= (largest[None, :] * (1.0 - 1e-10))
    pivot_rows = jnp.argmax(near_largest, axis=0)
    pivot = coeff[pivot_rows, jnp.arange(coeff.shape[1])]
    pivot_abs = jnp.abs(pivot)
    phase = jnp.where(pivot_abs > 0, jnp.conj(pivot) / pivot_abs,
                      jnp.ones_like(pivot))
    mf.mo_coeff = coeff * phase[None, :]
    return mf


def add_cotangent(left, right):
    """Add live numerical bars, preserving native MP2's None/float0 rules."""
    if left is None:
        return right
    if right is None:
        return left
    if hasattr(left, "dtype") and left.dtype == jax.dtypes.float0:
        return right
    if hasattr(right, "dtype") and right.dtype == jax.dtypes.float0:
        return left
    return left + right


def zero_mf_cotangent(mf, dtype):
    """Construct a live MF-shaped zero tree using the primal's own VJP."""
    _, pullback = jax.vjp(lambda current: np.zeros((), dtype=dtype), mf)
    mf_bar, = pullback(np.ones((), dtype=dtype))
    return mf_bar


def zero_term_cotangents(mf, common):
    """Construct live zero MF/common trees for one separately released term.

    Copied from native MP2's zero-tree helper; this retains molecule and DF
    leaf conventions instead of manufacturing detached numerical records.
    """
    _, pullback = jax.vjp(
        lambda current_mf, current_common: np.zeros((), dtype=current_common.s1e.dtype),
        mf, common,
    )
    return pullback(np.ones((), dtype=common.s1e.dtype))


class _JointSCFPullback:
    """One immutable SCF tape accepting orbital/energy and S/F output seeds."""

    def __init__(self, pullback, scf_data):
        self.pullback = pullback
        self.scf_data = scf_data

    def __call__(self, mf_bar, data_bar=None):
        if data_bar is None:
            data_bar = jax.tree_util.tree_map(np.zeros_like, self.scf_data)
        return self.pullback((mf_bar, data_bar))


def _initialize_scf(mol, build_mf, *, fix_phases=True, combine_df=False,
                    share_scf_data=False):
    """Build one implicit SCF VJP, optionally exposing its final live S/F.

    Domain drivers request joint outputs so the common-frame cotangents can
    join the original SCF tape. Builders that adopt a prebuilt reference or
    use a different kernel retain the ordinary separate S/F response path.
    """
    _coordinate_only(mol)
    if not callable(build_mf):
        raise TypeError("build_mf must be callable")
    from pyscfad.df._ooc_cotangent import capture_producers
    from pyscfad.sgx import _shared as sgx_shared
    with (capture_producers(enabled=combine_df),
          sgx_shared.capture_producers(enabled=combine_df),
          config_update("pyscfad_scf_implicit_diff", True),
          config_update("pyscfad_scf_first_order_custom", False)):
        build = (lambda mol_: fix_restart_mo_phases(build_mf(mol_))) if fix_phases else build_mf
        if not share_scf_data:
            mf, pullback = jax.vjp(build, mol)
            return mf, _sgx_scf_pullback(mf, pullback)
        from pyscfad.scf._response_data import capture

        def build_with_data(current):
            with capture() as records:
                mf = build(current)
                saved = records.get(id(mf))
                data = saved[1] if saved is not None and saved[0] is mf else None
            return mf, data

        (mf, data), pullback = jax.vjp(build_with_data, mol)
        return mf, _sgx_scf_pullback(mf, _JointSCFPullback(pullback, data))


def _sgx_scf_pullback(mf, pullback):
    """Own SGX accumulation when no wider common-Fock reverse owns it."""
    if getattr(mf, '_sgx_backend', None) is None:
        return pullback
    from pyscfad.sgx import _shared
    def apply(cotangent, data_bar=None):
        with _shared.producer_scope(mf):
            return (pullback(cotangent) if data_bar is None
                    else pullback(cotangent, data_bar))
    apply.scf_data = getattr(pullback, 'scf_data', None)
    return apply


def _root_owned_scf_response(comm, parallel_scf_jk):
    """Whether the complete shared reverse runs without a distributed J/K service."""
    return (comm is None or comm.Get_size() <= 1
            or not parallel_scf_jk)


def _serial_scf_pullback(pullback):
    """Use existing DF buffers/thread scopes for one complete root-owned reverse.

    Producer registration remains opt-in before tracing. An enclosing caller
    scope owns its finalization; otherwise this pullback must include the DF
    producer. Standalone/partial VJPs and distributed J/K keep their existing paths.
    """
    from pyscfad.lib import _cotangent_buffer
    from pyscfad.lib._threading import dense_blas_scope, fixed_threads

    def apply(cotangent, data_bar=None):
        shared = (nullcontext() if _cotangent_buffer.is_active()
                  else _cotangent_buffer.reverse_scope())
        with shared, dense_blas_scope(), fixed_threads():
            result = (pullback(cotangent) if data_bar is None
                      else pullback(cotangent, data_bar))
            jax.block_until_ready(result)
        return result

    apply.scf_data = getattr(pullback, 'scf_data', None)
    return apply


def _add_bars(state, mf_bar, common_bar):
    state["mf_bar"] = jax.tree_util.tree_map(add_cotangent, state["mf_bar"], mf_bar)
    state["common_bar"] = jax.tree_util.tree_map(add_cotangent,
                                              state["common_bar"], common_bar)


def _finish(state, *, with_grad, include_hf,
            uncertainty_label=None):
    energy = state["energy"]
    if uncertainty_label:
        lib.logger.info(state["mf"], "DLNO correlation energy %.12g; %s %.6g",
                        float(energy), uncertainty_label, math.sqrt(state["variance"]))
    else:
        lib.logger.info(state["mf"], "DLNO correlation energy %.12g", float(energy))
    if not with_grad:
        jax.block_until_ready(energy)
        return energy
    with _global_df_response(state):
        mf_bar = state.pop("mf_bar")
        common_pullback = state.pop("common_pullback", None)
        common_bar = state.pop("common_bar", None)
        if common_pullback is not None:
            with resource_profile.section('dlno.domain.common_pullback'):
                common_bars = common_pullback(common_bar)
                common_mf_bar = common_bars[0]
                if len(common_bars) == 2:
                    state['_scf_data_bar'] = common_bars[1]
                mf_bar = jax.tree_util.tree_map(add_cotangent, mf_bar, common_mf_bar)
                jax.block_until_ready((mf_bar, common_bars[1:]))
                del common_mf_bar, common_bars
        # VJP callables retain their forward residuals even after being called.
        # Consume the common frame before allocating the SCF-response workspace.
        del common_pullback, common_bar
        state.pop("common", None)
        _release_memory('before_scf_response', energy, mf_bar,
                        state.get('_scf_data_bar'))
        return _finish_response(state, energy, mf_bar, include_hf=include_hf)


@contextmanager
def _global_df_response(state):
    """Share root-owned common-Fock/SCF geometry work and response headroom."""
    from pyscfad.df import _ooc_cotangent
    from pyscfad.lib import _scf_response_cache
    from pyscfad.lib._threading import fixed_threads
    from pyscfad.sgx import _shared as sgx_shared
    obj = getattr(state['mf'], 'with_df', None)
    roots, shared = [], None
    with ExitStack() as stack:
        stack.enter_context(fixed_threads())
        sgx = stack.enter_context(sgx_shared.producer_scope(state['mf']))
        if obj is not None and getattr(obj, '_ooc_geometry_producer', None) is not None:
            roots = stack.enter_context(_scf_response_cache.record_response_caches())
            stack.enter_context(_scf_response_cache.memory_scope(obj))
            shared = stack.enter_context(_ooc_cotangent.producer_scope(obj))
        yield
    if sgx is not None:
        lib.logger.info(state['mf'], 'Shared SGX SCF reverse: %s', sgx.stats)
    if shared is not None:
        lib.logger.info(state['mf'], 'Shared global SCF DF reverse: %s', shared.stats)
    for receipt in roots:
        if receipt['occupied_transform_calls'] or receipt['preconditioner_cache_bytes']:
            lib.logger.info(state['mf'], 'SCF response factor cache: %s', receipt)


def _finish_response(state, energy, mf_bar, *, include_hf):
    """Add HF once, then apply the single implicit SCF response."""
    if include_hf:
        hf_energy = state["mf"].e_tot
        mf_bar.e_tot = add_cotangent(mf_bar.e_tot, np.ones_like(hf_energy))
        energy = energy + hf_energy
    with resource_profile.section('dlno.domain.scf_response'):
        scf_pullback = state.pop("scf_pullback")
        data_bar = state.pop('_scf_data_bar', None)
        mol_bar, = (scf_pullback(mf_bar) if data_bar is None
                    else scf_pullback(mf_bar, data_bar))
        jax.block_until_ready((energy, mol_bar))
        del scf_pullback
        gc.collect()
    return energy, mol_bar
