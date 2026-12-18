# Copyright 2026 The PySCFAD Authors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Host array validation, solver settings and deterministic workspace estimates."""

import hashlib
import itertools
import json
import math
import os

import numpy as np

from ._mp2_triples_quadrature import default_laplace_grid, resolve_mp2_grid


DEFAULT_TRIPLES_WORKSPACE_GIB = 16.0
ARRAY_NAMES = ("foo", "fvv", "B")
_BLOCK_ELEMENTS = 1 << 16


def _json_value(value):
    """Convert small metadata to a portable JSON value without stringifying it."""
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("metadata and controls keys must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("metadata and controls must contain finite numbers")
        return value
    raise ValueError(f"metadata and controls cannot encode {type(value).__name__}")


def canonical_json(value):
    """Encode small metadata consistently for HDF5 and SHA-256."""
    return json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _check_mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a dictionary")


def _block_slices(shape, max_elements=_BLOCK_ELEMENTS):
    """Yield contiguous C-order slices containing at most max_elements values."""
    total = math.prod(shape)
    if total == 0:
        return
    if total <= max_elements:
        yield (slice(None),) * len(shape)
        return
    for axis in range(len(shape)):
        trailing = math.prod(shape[axis + 1:])
        if trailing <= max_elements:
            width = max(1, max_elements // trailing)
            for prefix in itertools.product(*(range(size) for size in shape[:axis])):
                for start in range(0, shape[axis], width):
                    yield prefix + (slice(start, min(start + width, shape[axis])),) + (slice(None),) * (len(shape) - axis - 1)
            return


def _check_array(value, name, shape=None, symmetric=False):
    if not hasattr(value, "shape") or not hasattr(value, "dtype"):
        raise ValueError(f"{name} must be a float64 array")
    if np.dtype(value.dtype) != np.dtype("float64"):
        raise ValueError(f"{name} must have float64 dtype")
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name} shape {value.shape} does not match {shape}")
    for slices in _block_slices(value.shape):
        if not np.isfinite(np.asarray(value[slices])).all():
            raise ValueError(f"{name} must contain finite values")
    if symmetric:
        if len(value.shape) != 2 or value.shape[0] != value.shape[1]:
            raise ValueError(f"{name} shape must be square")
        # Full matrices are retained. Only numerical roundoff is tolerated.
        if not np.allclose(value, np.asarray(value).T, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{name} must be symmetric")


def _update_input_digest(digest, inputs):
    """Hash tensors in bounded blocks, using a stable byte convention."""
    for name in ARRAY_NAMES:
        array = inputs[name]
        digest.update(name.encode("ascii") + b"\0")
        digest.update(canonical_json({"shape": array.shape, "dtype": "float64"}).encode("ascii"))
        for slices in _block_slices(array.shape):
            block = np.asarray(array[slices], dtype="<f8", order="C")
            digest.update(block.tobytes(order="C"))


def _native_factor_layout(value):
    """Recognize the validated, contiguous-in-P host factor view."""
    return (isinstance(value, np.ndarray) and value.ndim == 3
            and value.flags.aligned and (not value.size or all(
                size == 1 or stride == expected
                for size, stride, expected in zip(value.shape, value.strides, (
                    value.itemsize, value.shape[0] * value.shape[2] * value.itemsize,
                    value.shape[0] * value.itemsize)))))


def host_inputs(inputs, *, native_factors=False):
    """Transfer each preparation output once, retaining its float64 dtype."""
    if not isinstance(inputs, dict) or set(inputs) != set(ARRAY_NAMES):
        raise ValueError("inputs must contain exactly " + ", ".join(ARRAY_NAMES))
    arrays = {key: (inputs[key] if key == 'B' and native_factors
                   and _native_factor_layout(inputs[key])
                   else np.ascontiguousarray(inputs[key])) for key in ARRAY_NAMES}
    validate_full_inputs(arrays)
    return arrays


def _stream_seed(global_seed, fragment_id, stream=0):
    for name, value in (("global_seed", global_seed), ("fragment_id", fragment_id)):
        if (not isinstance(value, (int, np.integer))
                or isinstance(value, (bool, np.bool_)) or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer")
    # Keep fragment metadata independent of MPI rank and execution order.
    state = np.random.SeedSequence([int(global_seed), int(fragment_id), int(stream)])
    return int(state.generate_state(1, dtype=np.uint64)[0])


def _matrix_targets(metadata, nocc):
    if not isinstance(metadata, dict):
        raise ValueError("matrix metadata must be a dictionary")
    targets = metadata.get("target_indices")
    if not isinstance(targets, (tuple, list)) or not targets:
        raise ValueError("target_indices must be a nonempty ordered list or tuple")
    if any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
           or i < 0 or i >= nocc for i in targets):
        raise ValueError("invalid selected occupied index")
    if len(set(targets)) != len(targets):
        raise ValueError("target_indices must be distinct")
    return tuple(int(i) for i in targets)


def _matrix_aux_offsets(naux, offsets, group_size):
    if offsets is None:
        offsets = [*range(0, naux, group_size), naux] if naux else [0, 0]
    offsets = np.asarray(offsets)
    if (offsets.ndim != 1 or offsets.dtype.kind not in "iu" or len(offsets) < 2
            or offsets[0] != 0 or offsets[-1] != naux
            or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("aux_offsets must be nondecreasing integers spanning [0,naux]")
    saved = np.array(offsets, dtype=np.int64, copy=True)
    saved.flags.writeable = False
    return saved


def validate_matrix_kind(matrix_kind):
    if not isinstance(matrix_kind, str) or matrix_kind not in ("D", "W", "V"):
        raise ValueError("matrix_kind must be D, W or V")


def matrix_request_fingerprint(inputs, metadata, controls, aux_offsets, *, matrix_kind="W"):
    """Identify the frame, native version and resolved options of a matrix call."""
    validate_full_inputs(inputs)
    _check_mapping(metadata, "matrix metadata")
    _check_mapping(controls, "matrix controls")
    validate_matrix_kind(matrix_kind)
    digest = hashlib.sha256(b"dlno_matrix_request_v2\0")
    digest.update(canonical_json({
        "metadata": metadata, "controls": controls, "matrix_kind": matrix_kind,
        "aux_offsets": aux_offsets,
    }).encode("utf-8"))
    _update_input_digest(digest, inputs)
    return digest.hexdigest()


def validate_full_inputs(inputs):
    """Check real tensors without any legacy packet metadata."""
    _check_mapping(inputs, "inputs")
    if set(inputs) != set(ARRAY_NAMES):
        raise ValueError("inputs must contain exactly " + ", ".join(ARRAY_NAMES))
    for name, value in inputs.items():
        if not hasattr(value, "shape") or not hasattr(value, "dtype"):
            raise ValueError(f"{name} must be a float64 array")
    foo, fvv, B = (inputs[name] for name in ARRAY_NAMES)
    if len(foo.shape) != 2 or len(fvv.shape) != 2 or len(B.shape) != 3:
        raise ValueError("input shape ranks must be foo(oo), fvv(vv), B(Pia)")
    nocc, nvir = foo.shape[0], fvv.shape[0]
    if nocc == 0:
        raise ValueError("empty occupied space is a host-side no-work case")
    _check_array(foo, "foo", (nocc, nocc), symmetric=True)
    _check_array(fvv, "fvv", (nvir, nvir), symmetric=True)
    _check_array(B, "B", (B.shape[0], nocc, nvir))


def validate_full_result(result, inputs, *, with_grad=True):
    _check_mapping(result, "result")
    for name in ("energy", "energy_standard_error", "diagnostics"):
        if name not in result:
            raise ValueError(f"result missing {name}")
    for name in ("energy", "energy_standard_error"):
        value = np.asarray(result[name])
        if (value.shape != () or value.dtype != np.dtype("float64")
                or not np.isfinite(value)):
            raise ValueError(f"{name} must be a finite float64 scalar")
        if name == "energy_standard_error" and value < 0:
            raise ValueError("energy_standard_error must be nonnegative")
    _check_mapping(result["diagnostics"], "diagnostics")
    cotangents = result.get("cotangents")
    if not with_grad and (cotangents is None or
                          isinstance(cotangents, dict) and not cotangents):
        return
    _check_mapping(cotangents, "cotangents")
    if set(cotangents) != set(ARRAY_NAMES):
        raise ValueError("cotangents must contain exactly " + ", ".join(ARRAY_NAMES))
    for name in ARRAY_NAMES:
        _check_array(cotangents[name], name + " cotangent", inputs[name].shape,
                     symmetric=name in ("foo", "fvv"))


def validate_input_cotangents(cotangents, inputs):
    """Check already-seeded bars independently of the scalar energy contract."""
    _check_mapping(cotangents, "input cotangents")
    if set(cotangents) != set(ARRAY_NAMES):
        raise ValueError("input cotangents must contain exactly foo, fvv, and B")
    for name in ARRAY_NAMES:
        _check_array(cotangents[name], name + " cotangent", inputs[name].shape,
                     symmetric=name in ("foo", "fvv"))


def validate_matrix_result(result, inputs, *, matrix_kind=None):
    """Validate matrix primals without requiring scalar unit-energy bars."""
    _check_mapping(result, "matrix result")
    matrix_only = result.get('matrix_kind') == 'V'
    for field in ("occupied", "virtual", "diagnostics", "replay"):
        if field not in result:
            raise ValueError(f"matrix result missing {field}")
    if not matrix_only:
        if 'energy' not in result:
            raise ValueError('matrix result missing energy')
        energy = np.asarray(result["energy"])
        if (energy.shape != () or energy.dtype != np.dtype("float64")
                or not np.isfinite(energy)):
            raise ValueError("matrix energy must be a finite float64 scalar")
    _check_array(result["occupied"], "occupied matrix", inputs["foo"].shape,
                 symmetric=True)
    _check_array(result["virtual"], "virtual matrix", inputs["fvv"].shape,
                 symmetric=True)
    _check_mapping(result["diagnostics"], "matrix diagnostics")
    diagnostics = result["diagnostics"]
    reported_kind = diagnostics.get("matrix_kind")
    validate_matrix_kind(reported_kind)
    if (result.get("matrix_kind", reported_kind) != reported_kind
            or (matrix_kind is not None and matrix_kind != reported_kind)):
        raise ValueError("matrix result kind differs from the request")
    errors = ('occupied_frobenius_se', 'virtual_frobenius_se')
    if not matrix_only:
        errors += ('energy_standard_error',)
    for name in errors:
        value = np.asarray(diagnostics.get(name))
        if (value.shape != () or value.dtype.kind not in "fi"
                or not np.isfinite(value) or value < 0):
            raise ValueError(f"matrix {name} must be finite and nonnegative")
    for name, source in (("occupied", "foo"), ("virtual", "fvv")):
        error = diagnostics.get(name+"_standard_error")
        _check_array(error, name+" standard error", inputs[source].shape)
        if np.any(error < 0):
            raise ValueError(f"{name} standard error must be nonnegative")


_MATRIX_COMMON = frozenset((
    'mode', 'laplace_roots', 'laplace_weights', 'global_seed', 'threads',
    'target_batch_size', 'memory_limit_mb', 'auxiliary_group_size',
))

_SCALAR_KEYS = _MATRIX_COMMON | {'canonical_fock', 'virtual_block_size'}
_TRIPLES_KEYS = frozenset(('mode', 'partition', 'workspace_gib'))


def _check_controls(settings, allowed, name):
    if settings.get('mode', 'deterministic') != 'deterministic':
        raise ValueError(f'{name} mode must be deterministic')
    unknown = settings.keys() - allowed
    if unknown:
        raise ValueError(f'unsupported {name} controls: ' + ', '.join(sorted(map(str, unknown))))


def validate_scalar_controls(settings):
    """Reject unsupported solver options before building any domain."""
    _check_controls(settings, _SCALAR_KEYS, 'MP2')


def normalize_mp2_controls(controls, *, static=None, defer_grid=False):
    """Copy root-owned options and apply high-level defaults before preparation."""
    if not isinstance(controls, dict):
        raise TypeError("controls must be a dictionary")
    controls = controls.copy()
    missing_grid = not {'laplace_roots', 'laplace_weights'} & controls.keys()
    if missing_grid:
        if static is None:
            controls['laplace_roots'], controls['laplace_weights'] = default_laplace_grid()
        else:
            grid = getattr(static, 'mp2_grid', None)
            if grid is None:
                raise ValueError('domain selections have no saved MP2 grid; rebuild selections')
            controls.update(resolve_mp2_grid(grid))
    _validate_controls(controls)
    if controls.get("canonical_fock", False):
        raise ValueError("DLNO uses full local Fock blocks and requires canonical_fock=False")
    if defer_grid and missing_grid:
        # Preflight settings before SCF, but resolve the actual grid only
        # after the saved selection or selection callback is available.
        controls.pop('laplace_roots')
        controls.pop('laplace_weights')
    return controls


def _validate_controls(controls):
    if not isinstance(controls, dict):
        raise TypeError("controls must be a dictionary")
    validate_scalar_controls(controls)
    if "canonical_fock" in controls and not isinstance(controls["canonical_fock"], bool):
        raise TypeError("canonical_fock must be a bool")
    for name in ("laplace_roots", "laplace_weights"):
        if name not in controls:
            raise ValueError(f"controls must supply {name}")
        values = np.asarray(controls[name], dtype=np.float64)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError(f"{name} must be a nonempty finite vector")
    roots = np.asarray(controls["laplace_roots"])
    weights = np.asarray(controls["laplace_weights"])
    if roots.shape != weights.shape or np.any(roots < 0):
        raise ValueError("Laplace roots/weights must match and roots must be nonnegative")
    block = controls.get("virtual_block_size", 16)
    if (not isinstance(block, (int, np.integer))
            or isinstance(block, (bool, np.bool_)) or block <= 0):
        raise ValueError("virtual_block_size must be a positive integer")


def _integer_control(name, value, minimum=1):
    if (not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_)) or value < minimum):
        adjective = 'nonnegative' if minimum == 0 else 'positive'
        raise ValueError(f'{name} must be a {adjective} integer')
    return int(value)


def _finite_control(name, value, *, positive=True):
    try:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be finite and positive') from exc
    if not np.isfinite(value) or (value <= 0 if positive else value < 0):
        adjective = 'positive' if positive else 'nonnegative'
        raise ValueError(f'{name} must be finite and {adjective}')
    return value


def normalize_triples_controls(controls, *, ccsd_t):
    """Validate the triples partition and optional workspace limit."""
    if not ccsd_t:
        if controls is not None:
            raise ValueError('triples_controls requires ccsd_t=True')
        return None
    if controls is None:
        return {'mode': 'deterministic', 'partition': 'mrcc'}
    if not isinstance(controls, dict):
        raise TypeError('triples_controls must be a dictionary')
    settings = controls.copy()
    _check_controls(settings, _TRIPLES_KEYS, 'triples')
    settings.setdefault('mode', 'deterministic')
    if settings.setdefault('partition', 'mrcc') != 'mrcc':
        raise ValueError('deterministic triples require partition=mrcc')
    if 'workspace_gib' in settings:
        settings['workspace_gib'] = _finite_control('workspace_gib', settings['workspace_gib'])
    return settings


def normalize_matrix_controls(controls, matrix_kind='W'):
    """Validate deterministic D, W and V matrix settings and own the quadrature."""
    validate_matrix_kind(matrix_kind)
    if not isinstance(controls, dict):
        raise TypeError('controls must be a dictionary')
    settings = controls.copy()
    _check_controls(settings, _MATRIX_COMMON, 'matrix')
    settings.setdefault('mode', 'deterministic')
    if matrix_kind == 'V':
        if {'laplace_roots', 'laplace_weights'} & settings.keys():
            raise ValueError('V matrices do not use a Laplace grid')
    else:
        settings.update(resolve_mp2_grid(
            None if not {'laplace_roots', 'laplace_weights'} & settings.keys() else
            (settings.get('laplace_roots'), settings.get('laplace_weights'))))
    for name, default in (('global_seed', 0), ('threads', 1),
                          ('auxiliary_group_size', 32)):
        settings[name] = _integer_control(name, settings.get(name, default),
                                         minimum=0 if name == 'global_seed' else 1)
    # Share the domain's Laplace factors across the physical fragment by
    # default. An explicit batch cap remains available for memory constraints.
    settings.setdefault('target_batch_size', None)
    if settings['target_batch_size'] is not None:
        settings['target_batch_size'] = _integer_control(
            'target_batch_size', settings['target_batch_size'])
    if settings.get('memory_limit_mb') is not None:
        settings['memory_limit_mb'] = _finite_control('memory_limit_mb', settings['memory_limit_mb'])
    return settings


def estimate_matrix_memory(naux, nocc, nvir, ntarget, controls, *, matrix_kind='W',
                           with_grad=True, auxiliary_group_count=None):
    """Conservative bytes newly needed by one staged matrix call and reverse.

    Counts include host/native layout copies, native factors, matrix output/SE
    arrays, per-worker accumulators and worst-case compact-domain caches. They
    exclude existing inputs, SCF/preparation tapes, allocator/BLAS overhead and
    the rest of the process. Add current process residency when enforcing a
    process budget. No allocation proportional to all targets is assumed for
    deterministic calls beyond the requested target batch. The default batch
    contains all targets in the physical fragment and is counted in full.
    """
    settings = normalize_matrix_controls(controls, matrix_kind)
    dims = [_integer_control(name, value, minimum=0 if name in ('naux', 'nvir') else 1)
            for name, value in
            (('naux', naux), ('nocc', nocc), ('nvir', nvir), ('ntarget', ntarget))]
    naux, nocc, nvir, ntarget = dims
    if ntarget > nocc:
        raise ValueError('ntarget must not exceed nocc')
    factor = 8 * naux * nocc * nvir
    matrices = 8 * (nocc * nocc + nvir * nvir)
    threads = settings['threads']
    batch = ntarget if settings['target_batch_size'] is None else min(ntarget, settings['target_batch_size'])
    if matrix_kind == 'V':
        # No four-index amplitudes. Bound layout copies, target panels,
        # Gram matrices and the explicit polynomial reverse.
        breakdown = dict(factor_buffers=(8 if with_grad else 3) * factor,
                         target_buffers=8 * (5 if with_grad else 3) * naux * batch * nvir,
                         auxiliary_grams=8 * (6 if with_grad else 3) * naux**2,
                         output_buffers=8 * matrices)
        breakdown['total_bytes'] = sum(breakdown.values())
        return breakdown
    single_amplitude = 8 * nocc * nvir * nvir
    breakdown = {
        'input_copies': 2 * (factor + matrices),
        'factor_buffers': (8 if with_grad else 4) * factor + 8 * matrices,
        'amplitude_buffers': 0,
        'accumulators': 0,
        'compact_caches': 0,
        'atom_weights': 0,
        'proposal_caches': 0,
        'locks': 0,
        'reverse_updates': 0,
        'scratch': 0,
        'output_buffers': (8 if with_grad else 4) * matrices,
    }
    if naux == 0 or nvir == 0:
        breakdown = {name: value if name == 'output_buffers' else 0
                     for name, value in breakdown.items()}
        breakdown['total_bytes'] = breakdown['output_buffers']
        return breakdown
    # Selected amplitudes, reverse amplitudes, and single-target spin/Gram
    # cubes. Deterministic W uses no spin-amplitude cube in either pass.
    if matrix_kind == 'D':
        extra = 2 if with_grad else 1
        panel = 0
    else:
        extra = 3 if with_grad else 0
        # Reserve the occupied W panel of up to four spin-Gram columns per worker.
        panel = min(4, max(1, nocc // threads))
    breakdown['amplitude_buffers'] = (
        (2 if with_grad else 1) * batch + extra) * single_amplitude
    breakdown['scratch'] = 8 * threads * ((6 + panel) * nvir * nvir + 2 * naux * nvir)
    breakdown['total_bytes'] = sum(breakdown.values())
    return breakdown


def check_solver_memory(estimate, limit_mb, *, stage='matrix solver',
                        estimate_kind='workspace', unavoidable_bytes=0,
                        warned=None, observation=None):
    """Warn on matrix forecasts; reject only a proven impossible allocation.

    The optional configured MB budget is advisory. ``estimate_kind`` states
    whether residency is already included in the forecast. Keep the original
    two positional arguments and estimated-MB return value for callers.
    """
    from ._memory import assess_memory

    total_mb = int(estimate['total_bytes']) / 1e6
    if limit_mb is not None:
        limit_mb = _finite_control('memory_limit_mb', limit_mb)
    assess_memory(stage, total_mb, configured_mb=limit_mb,
                  estimate_kind=estimate_kind, unavoidable_bytes=unavoidable_bytes,
                  warned=warned, observation=observation)
    return total_mb
