# Copyright 2026 The PySCFAD Authors
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Quadratures, solver controls and memory forecasts for deterministic DLNO."""

import numpy

from .protocol import validate_matrix_kind

DEFAULT_TRIPLES_WORKSPACE_GIB = 16.0


def default_laplace_grid():
    """Return independent arrays for the original six-point fixed grid."""
    roots = numpy.array([0.003431, 0.023534, 0.088984, 0.275603, 0.757121, 1.906218])
    weights = numpy.array([0.009348, 0.035196, 0.107559, 0.293035, 0.729094, 1.690608])
    return roots * 2.6, weights * 2.6


def resolve_mp2_grid(grid=None):
    """Own and validate the shared MP2 and matrix (roots, weights) pair."""
    if grid is None:
        grid = default_laplace_grid()
    if not isinstance(grid, (tuple, list)) or len(grid) != 2:
        raise ValueError('mp2_grid must be a (roots, weights) pair')
    result = {}
    for name, raw in zip(('laplace_roots', 'laplace_weights'), grid):
        if raw is None or numpy.iscomplexobj(raw):
            raise ValueError(f'{name} must be a nonempty finite real vector')
        try:
            values = numpy.array(raw, dtype=numpy.float64, copy=True)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'{name} must be a nonempty finite real vector') from exc
        if values.ndim != 1 or not values.size or not numpy.isfinite(values).all():
            raise ValueError(f'{name} must be a nonempty finite real vector')
        result[name] = values
    if result['laplace_roots'].shape != result['laplace_weights'].shape or numpy.any(result['laplace_roots'] < 0):
        raise ValueError('Laplace roots/weights must match and roots must be nonnegative')
    return result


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


def _integer_control(name, value, minimum=1):
    if (not isinstance(value, (int, numpy.integer))
            or isinstance(value, (bool, numpy.bool_)) or value < minimum):
        adjective = 'nonnegative' if minimum == 0 else 'positive'
        raise ValueError(f'{name} must be a {adjective} integer')
    return int(value)


def _finite_control(name, value, *, positive=True):
    try:
        if isinstance(value, (bool, numpy.bool_)):
            raise ValueError
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be finite and positive') from exc
    if not numpy.isfinite(value) or (value <= 0 if positive else value < 0):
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
