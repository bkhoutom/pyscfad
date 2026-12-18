# Copyright 2026 The PySCFAD Authors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Occupied and virtual D, W and V densities for local interacting spaces.

D and W share the deterministic MP2 kernels. V uses direct Coulomb Gram
matrices. The pullbacks replay the corresponding forward calculations.
"""
import math
from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from pyscfad.lib._threading import blas_threads
from pyscfad.tools import resource_profile
from ._solver_inputs import (
    ARRAY_NAMES, _matrix_aux_offsets, _matrix_targets, _stream_seed,
    check_solver_memory, estimate_matrix_memory, host_inputs, matrix_request_fingerprint,
    normalize_matrix_controls, validate_full_inputs, validate_input_cotangents,
    validate_matrix_result,
)


@dataclass(frozen=True)
class _MatrixReplay:
    """Owned, process-local plans; numerical tensors and AD tapes are not saved."""
    fingerprint: str
    aux_offsets: np.ndarray
    batches: tuple
    native_version: str
    memory_warned: set = field(default_factory=set, compare=False, repr=False)


def _matrix_kernel_version(extension):
    version = getattr(extension, "matrix_kernel_version", None)
    if not isinstance(version, str) or not version:
        raise ImportError("rebuild pyscfad/cc/cpp for native D/W matrices")
    return version


def _matrix_extension(settings, matrix_kind='W'):
    from . import _native_mp2

    if settings.get('mode', 'deterministic') != 'deterministic':
        raise ValueError('matrix mode must be deterministic')
    return _native_mp2


def _matrix_batch_controls(settings, seed):
    """Remove host-only batching and memory options from a native request."""
    local = {key: value for key, value in settings.items()
             if key not in ("target_batch_size", "memory_limit_mb", "auxiliary_group_size")}
    local["global_seed"] = seed
    return local


def _check_matrix_memory(inputs, ntarget, settings, offsets, *,
                         matrix_kind="W", stage="forward", warned=None,
                         output_count=1):
    """Check each staged call against current residency before tensor copies."""
    from ._memory import observe_memory

    naux, nocc, nvir = inputs["B"].shape
    estimate = estimate_matrix_memory(naux, nocc, nvir, ntarget, settings,
                                      matrix_kind=matrix_kind, with_grad=True,
                                      auxiliary_group_count=len(offsets) - 1)
    if output_count > 1:
        # Per-target native outputs, Python results/SEs and reverse seed copies.
        extra = 4 * (output_count - 1) * 8 * (nocc*nocc + nvir*nvir)
        estimate['orbital_outputs'] = extra
        estimate['total_bytes'] += extra
    observation = observe_memory()
    resident_mb = observation.rss_mb
    peak_bytes = (None if resident_mb is None else
                  estimate["total_bytes"] + int(resident_mb*1e6))
    # Every call creates occupied/virtual output matrices. Nonempty native
    # calls copy the factors into owned native matrix storage;
    # reverse also creates input-shaped bars, including on the empty fast path.
    # Count the largest single new allocation, never original input residency
    # or the conservative estimator's safety factors, as a proven lower bound.
    names = ARRAY_NAMES if (stage == "reverse" or (naux and nvir)) else ("foo", "fvv")
    unavoidable_bytes = max(
        math.prod(inputs[name].shape) * np.dtype(inputs[name].dtype).itemsize
        for name in names)
    forecast = estimate if peak_bytes is None else {"total_bytes": peak_bytes}
    check_solver_memory(forecast, settings.get("memory_limit_mb"),
                        stage=f"matrix {matrix_kind} {stage}",
                        estimate_kind="workspace" if peak_bytes is None else "peak",
                        unavoidable_bytes=unavoidable_bytes, warned=warned,
                        observation=observation)
    return estimate, resident_mb, peak_bytes


def solve_matrices(inputs, metadata, controls, *, matrix_kind="W", aux_offsets=None):
    """Return selection matrices with a delayed arbitrary-seed reverse.

    Blocks are sums over selected targets in the input frame. W returns
    half the sum of the occupied and virtual traces as its energy. D returns
    density blocks and the selected MP2 energy.
    CCSD/(T) consumes this forward result for its MP2 baseline and LIS response.
    Standalone MP2 uses the scalar solve interface instead.
    V returns direct Coulomb matrices only, without a scalar energy.
    """
    if matrix_kind == 'V':
        return _solve_v(inputs, metadata, controls)
    settings = normalize_matrix_controls(controls, matrix_kind)
    validate_full_inputs(inputs)
    naux, nocc, nvir = inputs["B"].shape
    targets = _matrix_targets(metadata, nocc)
    offsets = _matrix_aux_offsets(naux, aux_offsets, settings["auxiliary_group_size"])
    memory_warned = set()
    estimate, resident_mb, peak_bytes = _check_matrix_memory(
        inputs, len(targets), settings, offsets, matrix_kind=matrix_kind,
        warned=memory_warned)
    # Check before making host/layout copies or entering the native allocator.
    arrays = host_inputs(inputs)
    saved_metadata = deepcopy(metadata)
    saved_metadata["target_indices"] = targets
    size = settings["target_batch_size"] or len(targets)
    target_batches = [targets[first:first+size] for first in range(0, len(targets), size)]
    if not naux or not nvir:
        target_batches = []
    seeds = [_stream_seed(settings["global_seed"], metadata.get("fragment_id", 0), batch)
             for batch in range(len(target_batches))]
    saved_metadata["effective_seeds"] = seeds
    extension = (_matrix_extension(settings, matrix_kind)
                 if target_batches else None)
    native_version = _matrix_kernel_version(extension) if extension else "empty_matrix_v2"
    saved_metadata["native_version"] = native_version
    saved_metadata["native_options"] = []
    result = {"energy": np.float64(0.), "occupied": np.zeros((nocc, nocc)),
              "virtual": np.zeros((nvir, nvir)), "matrix_kind": matrix_kind,
              "metadata": saved_metadata, "controls": deepcopy(settings)}
    plans, batch_diagnostics = [], []
    native_timings = {}
    variance = {name: 0. for name in ("energy", "occupied", "virtual")}
    matrix_variance = {name: np.zeros_like(result[name]) for name in ("occupied", "virtual")}
    production_draws = 0
    native_kwargs = {"aux_offsets": offsets}
    if matrix_kind == "D":
        native_kwargs["matrix_kind"] = matrix_kind
    for targets_in_batch, seed in zip(target_batches, seeds):
        native_controls = _matrix_batch_controls(settings, seed)
        local = extension.solve_matrices(*(arrays[key] for key in ARRAY_NAMES),
                                         targets_in_batch, native_controls, **native_kwargs)
        validate_matrix_result(local, arrays, matrix_kind=matrix_kind)
        for name in ("energy", "occupied", "virtual"):
            result[name] += local[name]
        diagnostics = dict(local["diagnostics"])
        for name, seconds in diagnostics.get("native_timings", {}).items():
            native_timings[name] = native_timings.get(name, 0.) + float(seconds)
        if diagnostics["native_version"] != native_version:
            raise ValueError("matrix result native version changed during forward")
        saved_metadata["native_options"].append(deepcopy(diagnostics["effective_options"]))
        for name in ("energy", "occupied", "virtual"):
            key = "energy_standard_error" if name == "energy" else name+"_frobenius_se"
            variance[name] += float(diagnostics[key])**2
        for name in ("occupied", "virtual"):
            matrix_variance[name] += np.square(diagnostics.pop(name+"_standard_error"))
        production_draws += int(diagnostics.get("production_draws", 0))
        # Keep summaries and the small replay, never each batch's tensor outputs.
        batch_diagnostics.append(diagnostics)
        plan = local["replay"]
        plans.append(plan)
    diagnostics = {
        "mode": settings["mode"], "matrix_kind": matrix_kind,
        "batch_count": len(plans), "batch_seeds": seeds,
        "batches": batch_diagnostics, "production_draws": production_draws,
        "memory_estimate_bytes": estimate, "current_rss_mb": resident_mb,
        "estimated_process_peak_mb": None if peak_bytes is None else peak_bytes/1e6,
        "uncertainty_convention": "independent_batch_sum",
        "energy_standard_error": math.sqrt(variance["energy"]),
        "native_timings": native_timings,
    }
    for name in ("occupied", "virtual"):
        se = math.sqrt(variance[name])
        diagnostics[name+"_frobenius_se"] = se
        diagnostics[name+"_standard_error"] = np.sqrt(matrix_variance[name])
        diagnostics[name+"_target_met"] = True
    result["diagnostics"] = diagnostics
    if native_timings:
        resource_profile.checkpoint('dlno.matrix.native_forward_timings',
            frag=metadata.get('fragment_id', 0) + 1, timings=native_timings)
    # Fingerprint resolved source defaults as well as the requested controls.
    fingerprint = matrix_request_fingerprint(arrays, saved_metadata, settings,
                                             offsets, matrix_kind=matrix_kind)
    result["replay"] = _MatrixReplay(fingerprint, offsets, tuple(plans), native_version,
                                     memory_warned)
    validate_matrix_result(result, arrays)
    return result


@dataclass(frozen=True)
class OrbitalMatrices:
    """Per-orbital W outputs and small replays sharing one domain's inputs."""
    forwards: tuple
    metadata: dict
    controls: dict
    aux_offsets: np.ndarray
    fingerprint: str
    batches: tuple


def solve_orbital_matrices(inputs, fragments, controls):
    """Construct every singleton W before CC, sharing deterministic MP2 work.

    A target batch limit bounds amplitude storage while sharing the same
    extended domain across every selected orbital.
    """
    settings = normalize_matrix_controls(controls)
    arrays = host_inputs(inputs)
    fragments = tuple(fragments)
    targets = tuple(t for _, selected in fragments for t in selected)
    if any(len(selected) != 1 for _, selected in fragments):
        raise ValueError('orbital matrices require singleton targets')
    metadata = dict(target_indices=targets, fragment_ids=tuple(i for i, _ in fragments))
    _matrix_targets(metadata, arrays['foo'].shape[0])
    offsets = _matrix_aux_offsets(arrays['B'].shape[0], None, settings['auxiliary_group_size'])
    fingerprint = matrix_request_fingerprint(arrays, metadata, settings, offsets)
    if not arrays['B'].size:
        forwards = tuple(solve_matrices(arrays, dict(fragment_id=i, target_indices=selected),
                                        settings, aux_offsets=offsets) for i, selected in fragments)
        return OrbitalMatrices(forwards, metadata, settings, offsets, fingerprint, ())
    extension = _matrix_extension(settings)
    if not hasattr(extension, 'solve_orbital_matrices'):
        raise ImportError('rebuild pyscfad/cc/cpp for atom_singleton orbital W support')
    size = settings['target_batch_size'] or len(targets)
    forwards, batches = [], []
    for first in range(0, len(targets), size):
        selected = targets[first:first+size]
        _check_matrix_memory(arrays, len(selected), settings, offsets, output_count=len(selected))
        native_controls = _matrix_batch_controls(settings, settings['global_seed'])
        local = extension.solve_orbital_matrices(*(arrays[key] for key in ARRAY_NAMES),
            selected, native_controls, aux_offsets=offsets)
        if len(local) != len(selected):
            raise ValueError('native orbital matrix count mismatch')
        batches.append((first, len(local), local[0]['replay']))
        for slot, forward in enumerate(local, first):
            validate_matrix_result(forward, arrays)
            forward['metadata'] = dict(fragment_id=fragments[slot][0],
                                       target_indices=(targets[slot],))
            forward['controls'] = settings
            forward['matrix_kind'] = 'W'
            forwards.append(forward)
    return OrbitalMatrices(tuple(forwards), metadata, settings, offsets, fingerprint, tuple(batches))


def pullback_orbital_matrices(inputs, batch, matrix_bars, *, energy_bar=1.):
    """Consume labeled W seeds after all CC reverses; return one input bar tree.

    Each target's MP2 energy has the supplied scalar seed (zero with a global
    baseline). Arbitrary W seeds stay
    separate until their target-specific contractions have been reversed.
    """
    if not isinstance(batch, OrbitalMatrices):
        raise TypeError('orbital reverse requires its forward batch')
    energy_bar = np.asarray(energy_bar)
    if energy_bar.shape != () or not np.isfinite(energy_bar):
        raise ValueError('energy_bar must be a finite scalar')
    energy_bar = float(energy_bar)
    if len(matrix_bars) != len(batch.forwards):
        raise ValueError('orbital matrix cotangent count mismatch')
    arrays = host_inputs(inputs)
    if matrix_request_fingerprint(arrays, batch.metadata, batch.controls,
                                  batch.aux_offsets) != batch.fingerprint:
        raise ValueError('orbital matrix replay inputs or controls changed')
    for forward, bars in zip(batch.forwards, matrix_bars):
        validate_matrix_result(forward, arrays)
        if set(bars) != {'occupied', 'virtual'}:
            raise ValueError('orbital seeds must contain occupied and virtual')
        for name, source in (('occupied', 'foo'), ('virtual', 'fvv')):
            value = np.asarray(bars[name])
            if (value.dtype != np.float64 or value.shape != arrays[source].shape
                    or not np.isfinite(value).all()):
                raise ValueError('orbital W cotangents must be finite float64 matrices')
    total = None
    if not batch.batches:
        packets = (pullback_matrices(arrays, forward, energy_bar=energy_bar,
                    occupied_bar=bars['occupied'], virtual_bar=bars['virtual'])
                   for forward, bars in zip(batch.forwards, matrix_bars))
    else:
        extension = _matrix_extension(batch.controls)
        def native_packets():
            for first, count, replay in batch.batches:
                _check_matrix_memory(arrays, count, batch.controls, batch.aux_offsets,
                                     stage='reverse', output_count=count)
                seeds = matrix_bars[first:first+count]
                yield extension.pullback_orbital_matrices(
                    *(arrays[key] for key in ARRAY_NAMES), replay, [energy_bar] * count,
                    [np.ascontiguousarray(b['occupied']) for b in seeds],
                    [np.ascontiguousarray(b['virtual']) for b in seeds])
        packets = native_packets()
    for bars in packets:
        validate_input_cotangents(bars, arrays)
        if total is None:
            total = {key: value if value.flags.writeable else value.copy()
                     for key, value in bars.items()}
        else:
            for key in ARRAY_NAMES:
                total[key] += bars[key]
    return total


def pullback_matrices(inputs, forward, *, energy_bar, occupied_bar, virtual_bar):
    """Replay production plans and return already-seeded foo/fvv/B bars."""
    validate_full_inputs(inputs)
    validate_matrix_result(forward, inputs)
    if forward.get('matrix_kind') == 'V':
        return _pullback_v(inputs, forward, energy_bar=energy_bar,
                           occupied_bar=occupied_bar, virtual_bar=virtual_bar)
    replay = forward["replay"]
    if not isinstance(replay, _MatrixReplay):
        raise ValueError("matrix replay must come from solve_matrices in this process")
    matrix_kind = forward.get("matrix_kind")
    fingerprint = matrix_request_fingerprint(
        inputs, forward["metadata"], forward["controls"],
        replay.aux_offsets, matrix_kind=matrix_kind)
    if fingerprint != replay.fingerprint:
        raise ValueError("matrix replay fingerprint changed: inputs, frame, kind or controls differ")
    extension = (_matrix_extension(forward['controls'], matrix_kind)
                 if replay.batches else None)
    if extension and _matrix_kernel_version(extension) != replay.native_version:
        raise ValueError("matrix replay native version differs from the loaded extension")
    seed = np.asarray(energy_bar)
    if seed.shape != () or not np.isfinite(seed):
        raise ValueError("energy_bar must be a finite scalar")
    # Downstream work may have allocated memory since the forward call.
    _check_matrix_memory(inputs, len(forward["metadata"]["target_indices"]),
                         forward["controls"], replay.aux_offsets,
                         matrix_kind=matrix_kind, stage="reverse",
                         warned=replay.memory_warned)
    seeds = {"occupied": np.asarray(occupied_bar), "virtual": np.asarray(virtual_bar)}
    for name, source in (("occupied", "foo"), ("virtual", "fvv")):
        value = seeds[name]
        if (value.shape != inputs[source].shape or value.dtype != np.dtype("float64")
                or not np.isfinite(value).all()):
            raise ValueError(f"{name}_bar must be a finite float64 matrix in the input frame")
        seeds[name] = np.ascontiguousarray(value)
    if not replay.batches:
        return {name: np.zeros_like(inputs[name]) for name in ARRAY_NAMES}
    arrays = host_inputs(inputs)
    total = None
    native_timings = {}
    timed_pullback = getattr(extension, 'pullback_matrices_with_timings', None)
    for plan in replay.batches:
        arguments = (*(arrays[key] for key in ARRAY_NAMES), plan,
                     float(seed), seeds["occupied"], seeds["virtual"])
        if timed_pullback is None:
            bars = extension.pullback_matrices(*arguments)
        else:
            bars, timings = timed_pullback(*arguments)
            for name, seconds in timings.items():
                native_timings[name] = native_timings.get(name, 0.) + float(seconds)
        validate_input_cotangents(bars, arrays)
        if total is None:
            total = bars
        else:
            for name in ARRAY_NAMES:
                total[name] += bars[name]
        # Only the accumulated result is needed by the next native batch.
        # Keeping the last batch here overlaps another full B cotangent with
        # the following call (hundreds of MB for large local domains).
        del bars
    forward['diagnostics']['native_reverse_timings'] = native_timings
    if native_timings:
        resource_profile.checkpoint('dlno.matrix.native_reverse_timings',
            frag=forward['metadata'].get('fragment_id', 0) + 1, timings=native_timings)
    return total


def begin_sequential_matrices(inputs, metadata, controls, *, matrix_kind="W"):
    """Occupied W/D and a workspace for occupied-conditioned virtual W/D.

    Deterministic matrix construction. All target amplitudes are retained
    until their common occupied space has been selected; no DF or Laplace
    work is repeated in the second stage. The energy remains full-ED MP2.
    """
    from ._memory import assess_memory
    if matrix_kind not in ('W', 'D'):
        raise ValueError('sequential matrices require W or D')
    settings = normalize_matrix_controls(controls, matrix_kind)
    validate_full_inputs(inputs)
    naux, no, nv = inputs['B'].shape
    targets = _matrix_targets(metadata, no)
    # T and spin(G) for all physical targets plus one projected pair, the DF
    # layout and small W matrices. Unlike the ordinary streaming path this
    # intentionally retains all target slices until occupied selection.
    retained_bytes = (16 * (len(targets)+1) * no
                      + 8 * min(no, settings['threads'])) * nv * nv
    assess_memory('sequential_w', (retained_bytes + 16*naux*no*nv)/1e6,
                  configured_mb=settings.get('memory_limit_mb'),
                  unavoidable_bytes=retained_bytes)
    arrays = host_inputs(inputs)
    extension = _matrix_extension(settings)
    native_controls = _matrix_batch_controls(settings, settings['global_seed'])
    with blas_threads(1):
        result = extension.begin_sequential_matrices(
            *(arrays[k] for k in ARRAY_NAMES), targets, native_controls, matrix_kind=matrix_kind)
    result['matrix_kind'] = matrix_kind
    return result


def finish_sequential_virtual(forward, occupied_rotation):
    """Consume the cached amplitudes/Grams using an orthonormal ED rotation."""
    from . import _native_mp2
    if forward['diagnostics'].get('native_version') != _native_mp2.matrix_kernel_version:
        raise ValueError('sequential matrix replay version differs from the native kernel')
    started = perf_counter()
    occupied_rotation = np.asarray(occupied_rotation, dtype=np.float64)
    no = forward['occupied'].shape[0]
    if (occupied_rotation.ndim != 2 or occupied_rotation.shape[0] != no
            or occupied_rotation.shape[1] > no or not np.isfinite(occupied_rotation).all()):
        raise ValueError('occupied rotation must be a finite ED coefficient matrix')
    with blas_threads(1):
        result = _native_mp2.finish_sequential_virtual(
            forward.pop('workspace'), np.ascontiguousarray(occupied_rotation))
    # Retain only the small occupied rotation, never the amplitude workspace.
    forward['occupied_rotation'] = np.array(occupied_rotation, dtype=np.float64, order='C', copy=True)
    forward['occupied_rotation'].flags.writeable = False
    forward['diagnostics'].update(retained_occupied=occupied_rotation.shape[1],
                                 sequential_virtual_seconds=perf_counter()-started)
    return result


def pullback_sequential_matrices(inputs, forward, *, energy_bar, occupied_bar,
                                 virtual_bar, rotation_pullback):
    """Reverse sequential W/D, including the selected occupied-space response.

    ``rotation_pullback`` consumes dE/dU and returns the additional occupied-matrix
    seed. Its caller also accumulates the target/metric/ED-frame cotangents.
    """
    from . import _native_mp2
    from ._memory import assess_memory
    validate_full_inputs(inputs)
    if forward['diagnostics'].get('native_version') != _native_mp2.matrix_kernel_version:
        raise NotImplementedError('sequential W/D reverse requires the native SciPy BLAS kernel')
    if 'occupied_rotation' not in forward:
        raise ValueError('finish sequential virtual W before its pullback')
    naux, no, nv = inputs['B'].shape
    replay = forward['replay']
    nt, threads = len(replay.targets), replay.controls['threads']
    # T, dT, G per target; dG stays in the retained occupied space until its
    # target is consumed. Include projected scratch, one full dG and workers.
    nr = forward['occupied_rotation'].shape[1]
    retained = (8*(3*nt*no+(nt+3)*nr+no) + 16*min(no, threads))*nv*nv
    assess_memory('sequential_w_reverse', (retained+48*naux*no*nv)/1e6,
                  configured_mb=replay.controls.get('memory_limit_mb'),
                  unavoidable_bytes=retained)
    arrays = host_inputs(inputs)
    with blas_threads(1):
        bars, timings = _native_mp2.pullback_sequential_matrices(
            *(arrays[k] for k in ARRAY_NAMES), replay, forward['occupied_rotation'],
            rotation_pullback, energy_bar, occupied_bar, virtual_bar)
    validate_input_cotangents(bars, arrays)
    forward['diagnostics']['native_reverse_timings'] = timings
    return bars


V_MATRIX_KERNEL_VERSION = 'direct_coulomb_v_v1'


@dataclass(frozen=True)
class _VReplay:
    fingerprint: str


def _symmetrize(a):
    return (a + a.T) * .5


def _v_target_batches(targets, settings):
    size = settings['target_batch_size'] or len(targets)
    for first in range(0, len(targets), size):
        yield list(targets[first:first + size])


def _v_grams(b, targets, settings):
    p, no, nv = b.shape
    x = b.reshape(p, no * nv)
    h = x @ x.T
    k = np.zeros_like(h)
    vv = np.zeros((nv, nv))
    for indices in _v_target_batches(targets, settings):
        y = b[:, indices, :].reshape(p, len(indices) * nv)
        k += y @ y.T
        hy = (h @ y).reshape(p, len(indices), nv)
        vv += .5 * np.einsum('Pia,Pic->ac', y.reshape(hy.shape), hy)
    return x, h, k, vv


def _v_memory(inputs, targets, settings, with_grad):
    p, no, nv = inputs['B'].shape
    estimate = estimate_matrix_memory(p, no, nv, len(targets), settings,
                                      matrix_kind='V', with_grad=with_grad)
    check_solver_memory(estimate, settings.get('memory_limit_mb'), stage='V matrices')
    return estimate['total_bytes']


def _solve_v(inputs, metadata, controls):
    """Direct Coulomb Gram matrices for LIS selection, without MP2 amplitudes.

    For real g[i,j,a,b] = (ia|jb), summed over selected targets i:
        Vo[j,k] = sum(i,a,b) g[i,j,a,b] g[i,k,a,b]
        Vv[a,c] = .5 sum(i,j,b) (g[i,j,a,b] g[i,j,c,b]
                                 + g[i,j,b,a] g[i,j,b,c]).
    No spin factor or exchange term is included. Eigenvalues have units Eh**2.
    Auxiliary Gram contractions give quartic dense cost and cubic storage.
    Only a fingerprint and small metadata survive forward; reverse rebuilds the
    Gram matrices and returns the exact arbitrary-seed DF-factor derivative.
    """
    validate_full_inputs(inputs)
    settings = normalize_matrix_controls(controls, 'V')
    targets = _matrix_targets(metadata, inputs['B'].shape[1])
    memory = _v_memory(inputs, targets, settings, False)
    metadata = dict(fragment_id=metadata.get('fragment_id', 0), target_indices=targets,
                    native_version=V_MATRIX_KERNEL_VERSION)
    started = perf_counter()
    with threadpool_limits(settings['threads'], user_api='blas'):
        b = np.asarray(inputs['B'])
        x, _, k, vv = _v_grams(b, targets, settings)
        kb = (k @ x).reshape(b.shape)
        vo = _symmetrize(np.einsum('Pja,Pka->jk', b, kb))
        vv = _symmetrize(vv + .5 * np.einsum('Pja,Pjc->ac', b, kb))
    diagnostics = dict(mode='deterministic', matrix_kind='V',
        native_version=V_MATRIX_KERNEL_VERSION, threads=settings['threads'],
        occupied_frobenius_se=0., virtual_frobenius_se=0.,
        occupied_standard_error=np.zeros_like(vo), virtual_standard_error=np.zeros_like(vv),
        occupied_target_met=True, virtual_target_met=True,
        memory_estimate_bytes=memory, production_draws=0,
        native_timings={'contraction_seconds': perf_counter() - started})
    fingerprint = matrix_request_fingerprint(inputs, metadata, settings, None, matrix_kind='V')
    result = dict(occupied=vo, virtual=vv, matrix_kind='V', diagnostics=diagnostics,
                  metadata=metadata, controls=settings, replay=_VReplay(fingerprint))
    validate_matrix_result(result, inputs, matrix_kind='V')
    return result


def _pullback_v(inputs, forward, *, energy_bar, occupied_bar, virtual_bar):
    seed = np.asarray(energy_bar)
    if seed.shape != () or not np.isfinite(seed) or seed != 0:
        raise ValueError('V is matrix-only and requires energy_bar=0')
    replay = forward['replay']
    settings = normalize_matrix_controls(forward['controls'], 'V')
    fingerprint = matrix_request_fingerprint(
        inputs, forward['metadata'], settings, None, matrix_kind='V')
    if not isinstance(replay, _VReplay) or replay.fingerprint != fingerprint:
        raise ValueError('V matrix replay fingerprint changed')
    seeds = []
    for name, value in (('occupied', occupied_bar), ('virtual', virtual_bar)):
        value = np.asarray(value, dtype=np.float64)
        if value.shape != forward[name].shape or not np.isfinite(value).all():
            raise ValueError(f'invalid V {name} cotangent')
        seeds.append(_symmetrize(value))
    so, sv = seeds
    targets = forward['metadata']['target_indices']
    _v_memory(inputs, targets, settings, True)
    with threadpool_limits(settings['threads'], user_api='blas'):
        b = np.asarray(inputs['B'])
        p, no, nv = b.shape
        x, h, k, _ = _v_grams(b, targets, settings)
        ox = np.einsum('jk,Pka->Pja', so, b).reshape(x.shape)
        vx = (b @ sv).reshape(x.shape)
        kbar = _symmetrize(ox @ x.T + .5 * (vx @ x.T))
        bbar = (k @ (2 * ox + vx)).reshape(b.shape)
        hbar = np.zeros_like(h)
        for indices in _v_target_batches(targets, settings):
            y = b[:, indices, :]
            vy = (y @ sv).reshape(p, len(indices) * nv)
            y = y.reshape(vy.shape)
            hbar += .5 * (vy @ y.T)
            bbar[:, indices, :] += (h @ vy + 2 * kbar @ y).reshape(p, len(indices), nv)
        bbar += ((hbar + hbar.T) @ x).reshape(b.shape)
    return dict(foo=np.zeros_like(inputs['foo']), fvv=np.zeros_like(inputs['fvv']), B=bbar)
