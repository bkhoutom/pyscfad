# Copyright 2026 The PySCFAD Authors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Fragment DLNO-MP2 energies and molecular gradients.

Discrete domains, ranks, partner sets and Laplace grid are fixed. Nuclear
coordinate gradients require coordinate-only molecule leaves and a
positive-definite local auxiliary fitting metric.
"""

from contextlib import contextmanager
import gc
import warnings

import jax
import numpy
from pyscf import lib

from pyscfad import numpy as np
from pyscfad.ops import stop_trace
from pyscfad.lib._compilation_cache import configure_compilation_cache
from pyscfad.tools import resource_profile
from . import scf_response
from ._memory import check_domain_memory, memory_calculation, release_memory as _release_memory
from ._selection import (
    DomainSelections, _validate_boys_target_groups as validate_boys_target_groups,
    build_domain_groups,
)
from ._solver_inputs import (
    ARRAY_NAMES, _stream_seed, host_inputs, normalize_mp2_controls,
    validate_full_result, validate_scalar_controls,
)
from .domain_orbitals import (
    build_boys_ed_frame, build_scf_data, rebuild_domain_data, resolve_group,
    select_boys_ed_frame,
)
from .domains import SelectionResponse, _extract_active_indices, build_domain_selections, lookup
from .local_df import (
    apply_selected_pullback, basis_kwargs, can_reuse_scf_df,
    compress_ov, configure_cache, normalize_tolerance, prepare_boys_group_inputs,
    project_ad_inputs, project_host_inputs, validate_selection_basis,
)
from .weak_pairs import weak_pair_energy_and_grad, weak_pair_energy_sum, weak_pair_indices


def _root_call(comm, rank, function, phase):
    """Complete a root-only phase and announce failure before continuing."""
    if comm is None:
        return function()
    result = None
    if rank == 0:
        try:
            result = function()
            error = None
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    else:
        error = None
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f"DLNO {phase} failed on root: {error}")
    return result


def _validate_static(static):
    if not isinstance(static, DomainSelections):
        raise TypeError("static must be DomainSelections")
    if vars(static).get('domain_convention') != 'individual-partners-pair4-pcd-aux-pao-norm2-v3':
        raise ValueError('incompatible domain convention; rebuild domain selections')
    if static.frozen is None:
        raise ValueError("DLNO requires an explicit frozen-space setting")
    nocc = len(static.active_occ_indices)
    if (static.lo_type != "boys" or len(static.fragments) != nocc
            or static.frag_lolist is None):
        raise ValueError("Boys targets must form a complete singleton partition")
    groups = validate_boys_target_groups(static.frag_lolist, nocc)
    mask = numpy.asarray(static.strong_mask, dtype=bool)
    if mask.shape != (nocc, nocc) or not numpy.diag(mask).all():
        raise ValueError("strong_mask must contain every target in its own domain")
    for index, fragment in enumerate(static.fragments):
        if not numpy.array_equal(fragment.iao_indices, groups[index]):
            raise ValueError("fragment target does not match the singleton partition")
        partners = numpy.asarray(fragment.strong_fragments)
        if (partners.ndim != 1 or partners.dtype.kind not in "iu"
                or not numpy.array_equal(numpy.sort(partners), numpy.flatnonzero(mask[index]))):
            raise ValueError("strong partner selections disagree with strong_mask")


def _validate_reference(mf, static, *, correlation_auxbasis=None):
    validate_selection_basis(mf, static, correlation_auxbasis)
    _active_indices(mf, static.frozen)
    for name, expected in zip(
        ("active_occ_indices", "active_vir_indices", "pao_projected_out_indices"),
        _extract_active_indices(mf, static.frozen),
    ):
        if not numpy.array_equal(getattr(static, name), expected):
            raise ValueError(f"saved {name} does not match this SCF/frozen setting")
    # The portable path must never silently fall back to cached AO-pair CDERI.
    try:
        from pyscf.mp.dfmp2 import _init_mp_df_eris_direct
    except ImportError as exc:
        raise RuntimeError("DLNO requires PySCF's integral-direct local Lov helper") from exc
    if not callable(_init_mp_df_eris_direct):
        raise RuntimeError("DLNO requires PySCF's integral-direct local Lov helper")


def _select_domain_reference(mf, build_static, *, reuse_weak=True,
                             correlation_auxbasis=None,
                             scf_data=None, scf_data_pullback=None):
    """Share live S/F with a callback through its detached numerical reference."""
    if scf_data is None:
        # Standalone/prebuilt references have no jointly owned SCF output tape.
        with resource_profile.section('dlno.domain.scf_data_prepare'):
            scf_data, scf_data_pullback = jax.vjp(build_scf_data, mf)
            jax.block_until_ready(scf_data)
    host_data = tuple(numpy.asarray(jax.device_get(value)) for value in scf_data)

    prepared = SelectionResponse(mf, scf_data, scf_data_pullback) if reuse_weak else None

    def select(reference):
        # Only the detached copy carries this selection-time cache. In
        # particular, it must never become metadata on the live SCF pytree.
        reference._dlno_scf_data = host_data
        reference._dlno_selection_response = prepared
        reference._dlno_correlation_auxbasis = correlation_auxbasis
        try:
            return build_static(reference)
        finally:
            reference.__dict__.pop('_dlno_scf_data', None)
            reference.__dict__.pop('_dlno_selection_response', None)
            reference.__dict__.pop('_dlno_correlation_auxbasis', None)

    with resource_profile.section('dlno.domain.selection'):
        selected = stop_trace(select)(mf)
    return selected, scf_data, scf_data_pullback, prepared


def _build_common_with_pullback(mf, static, scf_data, scf_data_pullback, *,
                                stationary_boys=False, boys_reference_coeff=None):
    options = dict(stationary_boys=True) if stationary_boys else {}
    if boys_reference_coeff is not None:
        options['boys_reference_coeff'] = boys_reference_coeff
    common, construction_pullback = jax.vjp(
        lambda current, data: rebuild_domain_data(current, static, scf_data=data, **options),
        mf, scf_data)
    if scf_data_pullback is None:
        # Independent output seeds rejoin the single SCF tape in scf_response._finish.
        return common, construction_pullback

    def common_pullback(common_bar):
        direct, data_bar = construction_pullback(common_bar)
        via_scf_data, = scf_data_pullback(data_bar)
        return (jax.tree_util.tree_map(scf_response.add_cotangent, direct, via_scf_data),)

    return common, common_pullback


def _weak_energy_and_grad(state, static, pairs):
    """Consume a selection-time contribution, or evaluate saved-static inputs."""
    pairs = tuple(pairs)
    pending = state.pop('_prepared_weak', None)
    if pending is not None and pairs == pending[0]:
        return pending[1]
    return weak_pair_energy_and_grad(state['mf'], state['common'], static, pairs=pairs)


def _weak_energy(state, static, pairs):
    """Use the same-reference screening result, or rebuild the weak endpoints."""
    pending = state.get('_prepared_weak_energy')
    if pending is not None and tuple(pairs) == pending[0]:
        return pending[1]
    return weak_pair_energy_sum(state['mf'], state['common'], static, pairs=pairs)


def _initialize(mf, static, controls, *, with_grad, scf_pullback=None,
                scf_data=None, scf_data_pullback=None, prepared_domain=None,
                correlation_auxbasis=None, stationary_boys=False, boys_reference_coeff=None,
                mp2_aux_svd_tol=1e-3):
    mp2_aux_svd_tol = normalize_tolerance(mp2_aux_svd_tol, name='mp2_aux_svd_tol')
    _validate_static(static)
    controls = normalize_mp2_controls(controls, static=static)
    _validate_reference(mf, static, **basis_kwargs(correlation_auxbasis))
    configure_compilation_cache()
    pending = pending_energy = None
    with resource_profile.section('dlno.domain.common_prepare'):
        if with_grad:
            if scf_data is None:
                scf_data = getattr(scf_pullback, 'scf_data', None)
            if scf_data is None:
                scf_data, scf_data_pullback = jax.vjp(build_scf_data, mf)
            if (scf_data_pullback is None
                    and getattr(scf_pullback, 'scf_data', None) is None):
                raise ValueError('live S/F data require their pullback for gradients')
            adopted = None if prepared_domain is None else prepared_domain.take(static)
            if adopted is None:
                options = dict(stationary_boys=True) if stationary_boys else {}
                if boys_reference_coeff is not None:
                    options['boys_reference_coeff'] = boys_reference_coeff
                common, common_pullback = _build_common_with_pullback(
                    mf, static, scf_data, scf_data_pullback, **options)
            else:
                common, common_pullback, pending = adopted

            mf_bar, common_bar = scf_response.zero_term_cotangents(mf, common)
        else:
            adopted = lookup(mf, static) if scf_data is None else None
            if adopted is None:
                if scf_data is None:
                    scf_data = getattr(mf, '_dlno_scf_data', None)
                options = dict(stationary_boys=True) if stationary_boys else {}
                if boys_reference_coeff is not None:
                    options['boys_reference_coeff'] = boys_reference_coeff
                common = rebuild_domain_data(mf, static, scf_data=scf_data, **options)
            else:
                common, pending_energy = adopted
            common_pullback = mf_bar = common_bar = None
        jax.block_until_ready(common)
    return {"mf": mf, "correlation_auxbasis": correlation_auxbasis, "static": static,
            "mp2_aux_svd_tol": mp2_aux_svd_tol,
            "common": common, "common_pullback": common_pullback,
            "scf_pullback": scf_pullback, "mf_bar": mf_bar, "common_bar": common_bar,
            "energy": np.zeros((), dtype=common.s1e.dtype), "variance": 0.0,
            "weak_pairs": tuple(weak_pair_indices(static)), "_prepared_weak": pending,
            "_prepared_weak_energy": pending_energy}


def _prepare(state, static, group, controls, with_grad, *, return_frame=False):
    """Compress the ED OV factor once; merge its response before the ED VJP."""
    prepared = _prepare_uncompressed(state, static, group, controls, with_grad,
                                     return_frame=return_frame)
    tolerance = state.get('mp2_aux_svd_tol')
    if not tolerance:
        return prepared
    inputs, host, ed_pullback, *frame = prepared
    with resource_profile.section('dlno.domain.mp2_naf', group=group.representative_index):
        reduced, naf_pullback, _, diagnostics = compress_ov(
            inputs['B'], tolerance, with_grad=with_grad)
    state.setdefault('mp2_auxiliary_compression', {})[group.representative_index] = diagnostics
    inputs = dict(inputs, B=reduced)
    native_factors = not return_frame
    host = host_inputs(inputs, native_factors=native_factors)
    pullback = None
    if with_grad:
        def pullback(seed):
            bars, extra = seed if return_frame else (seed, None)
            with resource_profile.section('dlno.domain.mp2_naf_pullback'):
                original_bars = dict(bars, B=naf_pullback(bars['B']))
            return ed_pullback((original_bars, extra) if return_frame else original_bars)
    return (inputs, host, pullback, *frame)


def _prepare_uncompressed(state, static, group, controls, with_grad, *, return_frame=False):
    """Prepare a domain, optionally exposing its frame and combined VJP.

    The optional fourth return value is the frame. Its occupied/virtual
    coefficients are also outputs of the saved VJP, whose seed then has shape
    ``(input_bars, (occupied_bar, virtual_bar))``. Static frame metadata never
    enters the differentiable output tree.
    """
    if not return_frame:
        return _prepare_host_domain(state, static, group, controls, with_grad)
    if static.fragments[group.representative_index].strong_virtual is None and static.ed_selection_pending:
        return _prepare_planned_domain(state, static, group, controls, with_grad,
                                       return_frame=return_frame)
    state['_prepared_domain_static'] = static
    check_domain_memory(state["mf"], static, group.representative_index,
                        with_grad=with_grad,
                        virtual_block_size=controls.get("virtual_block_size", 16),
                        target_batch_size=controls.get("target_batch_size", 1),
                        threads=controls.get("threads"),
                        **basis_kwargs(state.get("correlation_auxbasis")))

    def prepare(mf, common):
        return prepare_boys_group_inputs(
            mf, common, static, group, return_frame=True,
            **basis_kwargs(state.get("correlation_auxbasis")))

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="integral-direct local Lov is unavailable.*",
                                category=RuntimeWarning)
        if with_grad:
            (inputs, _), pullback, frame = jax.vjp(
                prepare, state["mf"], state["common"], has_aux=True)
        else:
            (inputs, _), frame = prepare(state["mf"], state["common"])
            pullback = None
    jax.block_until_ready(inputs)
    return inputs, host_inputs(inputs), pullback, frame


def _prepare_host_domain(state, static, group, controls, with_grad):
    """Share one fitted B between scalar MP2 and the saved integral reverse."""
    index = group.representative_index
    pending = (static.fragments[index].strong_virtual is None and static.ed_selection_pending)

    def select(common):
        if pending:
            frame, labels = select_boys_ed_frame(common, static, index)
        else:
            frame, labels = build_boys_ed_frame(common, static, index), None
        ao = frame.extended_ao_indices
        return (common.fock[numpy.ix_(ao, ao)], frame.occupied_coeff,
                frame.virtual_coeff), (frame, labels)

    with resource_profile.section('dlno.domain.select_ed', group=index):
        if with_grad:
            values, frame_pullback, (frame, labels) = jax.vjp(
                select, state['common'], has_aux=True)
        else:
            values, (frame, labels) = select(state['common'])
    resolved = resolve_group(static, group, labels) if pending else static
    state['_prepared_domain_static'] = resolved
    if pending:
        lib.logger.info(state['mf'], 'DLNO domain %d prepared: AO %d; occupied %d; virtual %d',
                        index, len(frame.extended_ao_indices), values[1].shape[1],
                        values[2].shape[1])
    check_domain_memory(state['mf'], resolved, index, with_grad=with_grad,
        virtual_block_size=controls.get('virtual_block_size', 16), mode='deterministic',
        shared_factor=True,
        target_batch_size=controls.get('target_batch_size', 1), threads=controls.get('threads'),
        **basis_kwargs(state.get('correlation_auxbasis')))
    inputs, input_pullback = project_host_inputs(
        state['mf'], *values, frame.extended_atoms,
        aux_atoms=resolved.fragments[index].pao_center_atoms, group=index,
        with_grad=with_grad, **basis_kwargs(state.get('correlation_auxbasis')))
    if with_grad:
        def pullback(seed):
            mf_bar, fock_bar, co_bar, cv_bar = input_pullback(seed)
            common_bar, = frame_pullback((fock_bar, co_bar, cv_bar))
            return mf_bar, common_bar
    else:
        pullback = None
    jax.block_until_ready(inputs)
    return inputs, host_inputs(inputs, native_factors=True), pullback


def _prepare_planned_domain(state, static, group, controls, with_grad, *, return_frame=False):
    """Select one ED, check its actual size, then project without frame replay."""
    index = group.representative_index
    def select(common):
        frame, labels = select_boys_ed_frame(common, static, index)
        return (frame.occupied_coeff, frame.virtual_coeff), (frame, labels)
    with resource_profile.section('dlno.domain.select_ed', group=index):
        if with_grad:
            coefficients, frame_pullback, (frame, labels) = jax.vjp(
                select, state['common'], has_aux=True)
        else:
            coefficients, (frame, labels) = select(state['common'])
    resolved = resolve_group(static, group, labels)
    state['_prepared_domain_static'] = resolved
    lib.logger.info(state['mf'], 'DLNO domain %d prepared: AO %d; occupied %d; virtual %d',
                    index, len(frame.extended_ao_indices), coefficients[0].shape[1],
                    coefficients[1].shape[1])
    check_domain_memory(state['mf'], resolved, index, with_grad=with_grad,
                        virtual_block_size=controls.get('virtual_block_size', 16),
                        target_batch_size=controls.get('target_batch_size', 1),
                        threads=controls.get('threads'),
                        **basis_kwargs(state.get('correlation_auxbasis')))
    ao, atoms = frame.extended_ao_indices, frame.extended_atoms
    def project(mf, common, co, cv):
        return project_ad_inputs(
            mf, common.fock[numpy.ix_(ao, ao)], co, cv, atoms,
            aux_atoms=labels.pao_center_atoms, group=index,
            **basis_kwargs(state.get('correlation_auxbasis')))
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='integral-direct local Lov is unavailable.*',
                                category=RuntimeWarning)
        if with_grad:
            inputs, input_pullback = jax.vjp(project, state['mf'], state['common'], *coefficients)
            def pullback(seed):
                packet_bar, extra = seed if return_frame else (seed, None)
                mf_bar, common_bar, co_bar, cv_bar = input_pullback(packet_bar)
                if extra is not None:
                    co_bar, cv_bar = co_bar + extra[0], cv_bar + extra[1]
                frame_bar, = frame_pullback((co_bar, cv_bar))
                return mf_bar, jax.tree_util.tree_map(scf_response.add_cotangent, common_bar, frame_bar)
        else:
            inputs, pullback = project(state['mf'], state['common'], *coefficients), None
    jax.block_until_ready(inputs)
    if return_frame:
        return inputs, host_inputs(inputs), pullback, frame
    return inputs, host_inputs(inputs), pullback


def _solve_local(inputs, metadata, controls, *, with_grad, aux_offsets):
    from . import _native_mp2

    return _native_mp2.solve_selected(
        *(inputs[key] for key in ARRAY_NAMES), tuple(metadata['target_indices']),
        controls, aux_offsets=aux_offsets, with_grad=with_grad)


def solve(inputs, metadata, controls, *, with_grad=True, aux_offsets=None):
    """Solve one fragment locally; the driver distributes complete groups."""
    if not isinstance(metadata, dict) or not isinstance(controls, dict):
        raise ValueError("metadata and controls must be dictionaries")
    validate_scalar_controls(controls)
    arrays = host_inputs(inputs, native_factors=True)
    if aux_offsets is None:
        group_size = controls.get('auxiliary_group_size', 32)
        if (not isinstance(group_size, (int, numpy.integer))
                or isinstance(group_size, (bool, numpy.bool_)) or group_size <= 0):
            raise ValueError('auxiliary_group_size must be a positive integer')
        naux = arrays['B'].shape[0]
        aux_offsets = numpy.asarray([*range(0, naux, int(group_size)), naux]
                                    if naux else [0, 0], dtype=numpy.int64)
    seed = _stream_seed(controls.get('global_seed', 0), metadata.get('fragment_id', 0))
    result = _solve_local(arrays, metadata, dict(controls, global_seed=seed),
                          with_grad=with_grad, aux_offsets=aux_offsets)
    validate_full_result(result, arrays, with_grad=with_grad)
    result['metadata'] = dict(result.get('metadata', {}), **metadata,
                              global_seed=int(controls.get('global_seed', 0)),
                              effective_seed=seed, cotangent_seed=1.0)
    return result


def accumulate_global_mp2(state, static, controls, *, with_grad):
    """Evaluate the full active-space baseline without domain or NAF truncation."""
    domains = static.mp2_static
    mf, common = state['mf'], state['common']

    def orbital_inputs(current, data):
        return (data.fock, current.mo_coeff[:, domains.active_occ_indices],
                current.mo_coeff[:, domains.active_vir_indices])

    with resource_profile.section('dlno.cc.global_mp2'):
        if with_grad:
            values, orbital_pullback = jax.vjp(orbital_inputs, mf, common)
        else:
            values = orbital_inputs(mf, common)
        atoms = numpy.arange(mf.mol.natm, dtype=numpy.int32)
        inputs, input_pullback = project_host_inputs(
            mf, *values, atoms, aux_atoms=atoms, with_grad=with_grad,
            correlation_auxbasis=state.get('correlation_auxbasis'))
        result = solve(inputs,
            dict(fragment_id=0, target_indices=tuple(range(len(domains.active_occ_indices)))),
            controls, with_grad=with_grad)
        if with_grad:
            mf_bar, fock_bar, co_bar, cv_bar = input_pullback(result['cotangents'])
            orbital_mf_bar, common_bar = orbital_pullback((fock_bar, co_bar, cv_bar))
            mf_bar = jax.tree.map(lambda a, b: a + b, mf_bar, orbital_mf_bar)
            scf_response._add_bars(state, mf_bar, common_bar)
        state['energy'] = state['energy'] + result['energy']
        state['baseline_energy'] = state.get('baseline_energy', 0.) + float(result['energy'])
        state['variance'] += float(result['energy_standard_error']) ** 2
        jax.block_until_ready((state['energy'], state['mf_bar'], state['common_bar']))


@contextmanager
def _mp2_df_scope(state, atoms=None, aux_atoms=None, *, with_grad=True):
    """Retain the metric; default to resident H only for domain pullbacks."""
    from pyscfad.lno import _df_shared
    mf = state['mf']
    if not hasattr(mf, 'mol'):
        yield None
        return
    basis = state.get('correlation_auxbasis')
    domain_scope = atoms is not None
    if atoms is None:
        if can_reuse_scf_df(mf, basis):
            yield None
            return
        atoms = numpy.arange(mf.mol.natm, dtype=numpy.int32)
    with _df_shared.reverse_scope(mf, atoms, aux_atoms=aux_atoms, with_grad=with_grad,
                                  **basis_kwargs(basis)) as shared:
        if domain_scope:
            configure_cache(shared, default='half' if with_grad else 'direct')
        yield shared


def _finish_mp2_df(shared, mf_bar):
    """Consume deferred integral response once, before the final SCF response."""
    if shared is not None:
        # The coefficient VJP has consumed H. Geometry uses the saved MO
        # adjoints and coefficient snapshots, so release H before its scratch.
        if shared.half is not None:
            shared.half.release_consumed()
        with resource_profile.section('dlno.mp2.shared_df_integral_pullback'):
            coords = shared.finish()
            if mf_bar is not None:
                mf_bar.mol.coords += np.asarray(coords)
                jax.block_until_ready(mf_bar.mol.coords)
    return mf_bar


def _run_serial(initializer, static, controls, *, with_grad, include_hf=False,
                merge_identical=True):
    """Consume each group's energy and response before preparing the next."""
    with resource_profile.section('dlno.domain.initialize'):
        state = initializer()
    if state.get('empty', False):
        return scf_response._finish(state, with_grad=with_grad, include_hf=include_hf)
    _release_memory('after_selection', state['common'], state['mf_bar'],
                    state['common_bar'], state['energy'], clear_caches=True)
    if static is None:
        static = state['static']
    controls = normalize_mp2_controls(controls, static=static)
    groups = build_domain_groups(static, merge_identical=merge_identical)
    pairs = state['weak_pairs']
    if pairs:
        with resource_profile.section('dlno.domain.weak'):
            if with_grad:
                energy, bars = _weak_energy_and_grad(state, static, pairs)
                scf_response._add_bars(state, *bars)
                del bars
            else:
                energy = _weak_energy(state, static, pairs)
            state['energy'] = state['energy'] + energy
            jax.block_until_ready((state['energy'], state['mf_bar'], state['common_bar']))
        if not with_grad:
            gc.collect()
    for group in groups:
        fragment_id = group.representative_index
        fragment = static.fragments[fragment_id]
        with _mp2_df_scope(state, fragment.extended_atoms, fragment.pao_center_atoms,
                           with_grad=with_grad) as shared:
            with resource_profile.section('dlno.domain.prepare'):
                inputs, host, pullback = _prepare(state, static, group, controls, with_grad)
            metadata = {"fragment_id": fragment_id, "target_indices": group.target_indices,
                        "fragment_indices": group.fragment_indices,
                        "global_target_orbitals": tuple(int(static.frag_lolist[i][0])
                                                        for i in group.fragment_indices),
                        "budget": {"total_tolerance": None,
                                   "effective_tolerance": None,
                                   "original_target_count": len(static.fragments),
                                   "group_count": len(groups)}}
            with resource_profile.section('dlno.domain.native'):
                result = solve(host, metadata, controls, with_grad=with_grad)
            with resource_profile.section('dlno.domain.input_pullback'):
                if with_grad:
                    scf_response._add_bars(
                        state, *apply_selected_pullback(pullback, inputs, result))
                state['mf_bar'] = _finish_mp2_df(shared, state['mf_bar'])
                state['energy'] = state['energy'] + result['energy']
                state['variance'] += float(result['energy_standard_error']) ** 2
                jax.block_until_ready((state['energy'], state['mf_bar'], state['common_bar']))
        del inputs, host, pullback, result
        _release_memory('after_domain', state['energy'], state['mf_bar'], state['common_bar'],
                        fragment_id=fragment_id)
    with resource_profile.section('dlno.domain.response'):
        return scf_response._finish(state, with_grad=with_grad, include_hf=include_hf)


def _select_grouping(static, boys_grouping, frozen, lo_kwargs=None, domain_link=False):
    """Validate root-owned grouping before automatic or saved selection."""
    if boys_grouping is not None:
        from ._selection import _normalize_boys_grouping
        boys_grouping = _normalize_boys_grouping(boys_grouping)
        if static is not None:
            raise ValueError("boys_grouping must come from static when static is supplied")
    elif frozen is not None:
        raise ValueError("frozen must come from static; automatic selection requires boys_grouping")
    elif lo_kwargs is not None:
        raise ValueError("localization options must come from static.lo_kwargs; automatic selection requires boys_grouping")
    elif domain_link:
        raise ValueError("set domain_link when building selections or pass boys_grouping for automatic selection")
    return boys_grouping


def _shared_grouping(static, boys_grouping, frozen, comm, lo_kwargs=None, domain_link=False):
    rank = 0 if comm is None else comm.Get_rank()
    selected = _root_call(comm, rank, lambda: _select_grouping(static, boys_grouping, frozen, lo_kwargs, domain_link),
                          "grouping selection")
    return selected if comm is None else comm.bcast(selected, root=0)


def _active_indices(mf, frozen):
    """Validate restricted DF and frozen spaces before inherited selection."""
    if getattr(mf, "with_df", None) is None:
        raise ValueError("DLNO requires a density-fitted SCF object")
    if not getattr(mf, "converged", False):
        raise ValueError("DLNO requires a converged SCF reference")
    coeff, occ = numpy.asarray(mf.mo_coeff), numpy.asarray(mf.mo_occ)
    if numpy.iscomplexobj(coeff) or numpy.iscomplexobj(occ):
        raise NotImplementedError("DLNO supports real orbitals only")
    if (coeff.ndim != 2 or occ.ndim != 1 or occ.size != coeff.shape[1]
            or not numpy.all((numpy.abs(occ) < 1e-12) | (numpy.abs(occ - 2) < 1e-12))):
        raise NotImplementedError("DLNO supports restricted closed-shell references only")
    if not numpy.isfinite(coeff).all() or not numpy.isfinite(occ).all():
        raise ValueError("SCF orbitals and occupations must be finite")
    energies = numpy.asarray(mf.mo_energy)
    if (energies.shape != (coeff.shape[1],) or numpy.iscomplexobj(energies)
            or not numpy.isfinite(energies).all()):
        raise ValueError("SCF orbital energies must be real, finite and match the coefficient columns")
    noccupied, nmo = int(numpy.count_nonzero(occ > 1)), occ.size
    if frozen is None:
        frozen = 0
    if isinstance(frozen, (int, numpy.integer)) and not isinstance(frozen, (bool, numpy.bool_)):
        if not 0 <= frozen <= noccupied:
            raise ValueError("frozen integer must lie between zero and occupied count")
        frozen = int(frozen)
    elif isinstance(frozen, (list, tuple, numpy.ndarray)):
        values = list(frozen)
        if any(not isinstance(i, (int, numpy.integer)) or isinstance(i, (bool, numpy.bool_))
               for i in values):
            raise ValueError("frozen list must contain integer MO indices")
        if any(i < 0 or i >= nmo for i in values) or len(set(values)) != len(values):
            raise ValueError("frozen MO indices must be unique and within the MO range")
        frozen = [int(i) for i in values]
    else:
        raise TypeError("frozen must be None, an integer, or an integer MO index list")
    occupied, virtual, _ = _extract_active_indices(mf, frozen)
    return occupied, virtual


def _empty_reference(mf, frozen, *, with_grad, scf_pullback=None):
    """Skip correlation work when freezing removes an entire active space."""
    occupied, virtual = _active_indices(mf, frozen)
    if len(occupied) and len(virtual):
        return None
    return dict(empty=True, mf=mf, scf_pullback=scf_pullback,
                energy=np.zeros((), dtype=mf.mo_coeff.dtype), variance=0.0,
                mf_bar=scf_response.zero_mf_cotangent(mf, mf.mo_coeff.dtype) if with_grad else None)


@memory_calculation
def kernel(mf, static=None, *, boys_grouping=None, frozen=None, domain_link=False, controls, comm=None,
           lo_kwargs=None, merge_identical=True, parallel_scf_jk=True,
           correlation_auxbasis=None, mp2_aux_svd_tol=1e-3):
    """Return correlation energy on root.

    ``mp2_aux_svd_tol=1e-3`` compresses the ED OV factors before MP2;
    keep auxiliary eigenvalues strictly greater than this cutoff. ``None``
    or zero disables it. Weak-pair screening/completion is unchanged.
    ``correlation_auxbasis`` overrides local correlation fitting only. Its
    default ``None`` retains the existing SCF fitting configuration/workflow.
    Domain jobs share identical saved frames by default. ``merge_identical=False``
    runs each singleton separately for diagnostic comparisons.
    With a multi-rank domain communicator, each rank supplies a matching MF
    object; workers may use an unconverged skeleton. Root's canonical state
    is installed on workers without SCF. Only root needs selections/controls.
    The default ``parallel_scf_jk=True`` distributes common-preparation DF J/K
    work for multi-rank domain calls; ``False`` keeps this work on root.
    SCF preceding this energy-only API is caller-owned.
    Explicit boys_grouping selects fragments automatically; "system" uses one full-system fragment.
    """
    boys_grouping = _shared_grouping(static, boys_grouping, frozen, comm, lo_kwargs, domain_link)
    rank = 0 if comm is None else comm.Get_rank()
    controls = _root_call(comm, rank, lambda: normalize_mp2_controls(controls, defer_grid=True),
                          "control validation")

    def initialize():
        if any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(mf)):
            raise TypeError("DLNO kernel is forward-only; use value_and_grad")
        selected = static
        if boys_grouping is not None:
            empty = _empty_reference(mf, frozen, with_grad=False)
            if empty is not None:
                return empty
            selected = build_domain_selections(
                mf, boys_grouping=boys_grouping, frozen=0 if frozen is None else frozen,
                lo_kwargs=lo_kwargs, domain_link=domain_link, **basis_kwargs(correlation_auxbasis))
        return _initialize(mf, selected, controls, with_grad=False,
                           mp2_aux_svd_tol=mp2_aux_svd_tol, **basis_kwargs(correlation_auxbasis))

    if comm is not None and comm.Get_size() > 1:
        from ._mpi import _run_domain_mpi

        def initialize_worker(canonical):
            if mf is None:
                raise ValueError("domain MPI kernel requires an MF skeleton on every rank")
            for name, value in canonical.items():
                setattr(mf, name, np.asarray(value))
            mf.converged = True
            return mf

        return _run_domain_mpi(initialize, initialize_worker, static, controls, comm,
                               with_grad=False, merge_identical=merge_identical,
                               parallel_scf_jk=parallel_scf_jk,
                               scf_worker_initializer=lambda: mf)
    return _run_serial(initialize, static, controls, with_grad=False,
                       merge_identical=merge_identical)


@memory_calculation
def value_and_grad(mol, build_mf, static=None, *, boys_grouping=None, frozen=None, domain_link=False,
                   controls, comm=None, include_hf=False, lo_kwargs=None, merge_identical=True,
                   build_static=None, parallel_scf_jk=True, correlation_auxbasis=None,
                   mp2_aux_svd_tol=1e-3):
    """Return ``(energy, mol_bar)`` on root; worker ranks return ``None``.

    ``mp2_aux_svd_tol=1e-3`` follows :func:`kernel`. The fixed-rank NAF
    subspace response joins the ED factor cotangent before its DF reverse;
    it does not add an integral pass. Derivatives at rank changes are undefined.
    ``correlation_auxbasis`` selects local correlation fitting independently
    of HF/Fock/SCF response. ``None`` preserves the existing fitting workflow.
    A selection callback inherits the explicit correlation basis.
    Discrete selections and the Laplace grid are fixed. ``boys_grouping="system"``
    builds one molecular fragment and uses the same preparation, selected
    solver and response as domain calculations. Its ``lo_kwargs`` and frozen
    setting are used when selecting that fragment. Domain calls use the
    settings saved in ``static``.
    Domain calls may instead supply ``build_static(mf)``. It runs once on
    a detached, phase-fixed reference after the single differentiated SCF,
    and returns fixed ``DomainSelections``. AO overlap/Fock data are built
    once and shared by selection and differentiable common preparation.
    Selection-only mutations cannot
    change the live SCF tree retained by its pullback. ``static`` and
    ``build_static`` are mutually exclusive. Explicit ``boys_grouping`` uses neither.
    Identical domain frames share one selected solve/VJP unless the diagnostic
    option ``merge_identical=False`` is supplied. Public targets stay singleton.
    Multi-rank domain calls distribute whole groups and weak endpoints.
    Worker ``build_mf`` must accept ``mo_coeff_init``, ``mo_energy_init``,
    ``mo_occ_init`` and ``e_tot_init``, adopt their supplied values, and skip
    SCF. Workers may pass ``None`` for selections and controls; ``build_static``
    runs only on root. Results are returned only on communicator rank zero.
    The default ``parallel_scf_jk=True`` distributes DF J/K contractions in SCF,
    common-data preparation and their coordinate pullbacks.
    With this option, workers first build an unrun reference with placeholder
    canonical arrays to prepare compatible global DF factors, then adopt
    root's converged state.
    An attached out-of-core CDERI source must be available on every rank.
    ``parallel_scf_jk=False`` retains root-only SCF and common response.
    Serial and single-rank calls never activate this executor.
    All root-owned calls, including MPI fragment execution, scope the complete
    SCF pullback for DF geometry fusion, response caching, resident DF buffer
    sharing and dense-BLAS controller reuse. Enable
    PYSCFAD_DF_SHARED_COTANGENT before tracing build_mf to use shared buffers;
    build_mf must include their DF producer. A caller-owned complete reverse
    scope is reused. See README_SERIAL_DF_SCF.md for staged/prebuilt DF cases.
    """
    boys_grouping = _shared_grouping(static, boys_grouping, frozen, comm, lo_kwargs, domain_link)
    rank = 0 if comm is None else comm.Get_rank()
    controls = _root_call(comm, rank, lambda: normalize_mp2_controls(controls, defer_grid=True),
                          "control validation")

    def initialize():
        scf_response._coordinate_only(mol)
        if build_static is not None:
            if boys_grouping is not None:
                raise ValueError("select boys_grouping inside build_static, not alongside it")
            if static is not None:
                raise ValueError("supply either static or build_static, not both")
            if not callable(build_static):
                raise TypeError("build_static must be callable")
        elif boys_grouping is None:
            _validate_static(static)
        local_response = scf_response._root_owned_scf_response(comm, parallel_scf_jk)
        with resource_profile.section('dlno.domain.scf'):
            mf, scf_pullback = scf_response._initialize_scf(
                mol, build_mf, combine_df=local_response, share_scf_data=True)
        if local_response:
            scf_pullback = scf_response._serial_scf_pullback(scf_pullback)
        selector = build_static
        if boys_grouping is not None:
            empty = _empty_reference(mf, frozen, with_grad=True, scf_pullback=scf_pullback)
            if empty is not None:
                return empty
            selector = lambda reference: build_domain_selections(
                reference, boys_grouping=boys_grouping, frozen=0 if frozen is None else frozen,
                lo_kwargs=lo_kwargs, domain_link=domain_link, **basis_kwargs(correlation_auxbasis))
        selected = static
        scf_data = getattr(scf_pullback, 'scf_data', None)
        scf_data_pullback = prepared_domain = None
        if selector is not None:
            # Distributed MP2 already owns endpoint work across ranks. Preserve
            # that executor; CCSD's root-owned weak completion can reuse selection.
            selected, scf_data, scf_data_pullback, prepared_domain = _select_domain_reference(
                mf, selector, reuse_weak=comm is None or comm.Get_size() == 1,
                scf_data=scf_data,
                **basis_kwargs(correlation_auxbasis))
        return _initialize(mf, selected, controls, with_grad=True,
                           mp2_aux_svd_tol=mp2_aux_svd_tol,
                           scf_pullback=scf_pullback, scf_data=scf_data,
                           scf_data_pullback=scf_data_pullback,
                           prepared_domain=prepared_domain, **basis_kwargs(correlation_auxbasis))

    if comm is not None and comm.Get_size() > 1:
        from ._mpi import _run_domain_mpi

        def initialize_worker(canonical):
            scf_response._coordinate_only(mol)
            try:
                return build_mf(mol, **{name + "_init": value
                                        for name, value in canonical.items()})
            except TypeError as exc:
                raise TypeError(
                    "domain MPI worker build_mf must accept mo_coeff_init, "
                    "mo_energy_init, mo_occ_init, and e_tot_init without running SCF"
                ) from exc

        def initialize_scf_worker():
            nao = mol.nao
            occupation = numpy.zeros(nao)
            occupation[:mol.nelectron // 2] = 2.0
            return initialize_worker({
                "mo_coeff": numpy.eye(nao), "mo_energy": numpy.zeros(nao),
                "mo_occ": occupation, "e_tot": numpy.asarray(0.0),
            })

        return _run_domain_mpi(initialize, initialize_worker, static, controls, comm,
                               with_grad=True, include_hf=include_hf,
                               merge_identical=merge_identical,
                               parallel_scf_jk=parallel_scf_jk,
                               scf_worker_initializer=initialize_scf_worker)
    return _run_serial(initialize, static, controls, with_grad=True, include_hf=include_hf,
                       merge_identical=merge_identical)
