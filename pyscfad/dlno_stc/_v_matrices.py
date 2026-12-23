"""Spin-summed Coulomb/exchange matrices without MP2 amplitudes.

For real g[i,j,a,b] = (ia|jb), let u = 2*g - g.swapaxes(2, 3).
Summing over selected targets i gives the closed-shell numerator density:
    Vo[j,k] = sum(i,a,b) g[i,j,a,b] u[i,k,a,b]
    Vv[a,c] = .5 sum(i,j,b) (g[i,j,a,b] u[i,j,c,b]
                             + g[i,j,b,a] u[i,j,b,c]).
Equivalently, the symmetric and antisymmetric virtual-pair channels have
positive Gram weights 1 and 3. Both matrices are positive semidefinite with
equal traces. Eigenvalues have units Eh**2; there are no energy denominators.
Stream one target's g[j,a,b] at a time: cubic storage, quintic dense cost
when the target, occupied, virtual and auxiliary dimensions grow together.
Only a fingerprint and small metadata survive forward; reverse rebuilds the
channels and returns the exact arbitrary-seed DF-factor derivative.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .controls import normalize_matrix_controls, estimate_matrix_memory, check_solver_memory
from .protocol import matrix_request_fingerprint, validate_full_inputs, validate_matrix_result

matrix_kernel_version = 'spin_summed_coulomb_exchange_v_v2'


@dataclass(frozen=True)
class _Replay:
    fingerprint: str


def _sym(a):
    return (a + a.T) * .5


def _target_batches(targets, settings):
    size = settings['target_batch_size'] or len(targets)
    for first in range(0, len(targets), size):
        yield list(targets[first:first + size])


def _target_integrals(b, targets, settings):
    """Yield (ia|jb) for one i, never the full target/partner tensor."""
    p, no, nv = b.shape
    x = b.reshape(p, no * nv)
    for indices in _target_batches(targets, settings):
        for i in indices:
            yield i, (b[:, i, :].T @ x).reshape(nv, no, nv).transpose(1, 0, 2)


def _channel(g, sign):
    return .5 * (g + sign * g.swapaxes(1, 2))


def _panels(q):
    no, nv, _ = q.shape
    return q.reshape(no, nv * nv), q.transpose(1, 0, 2).reshape(nv, no * nv)


def _memory(inputs, targets, settings, with_grad):
    p, no, nv = inputs['B'].shape
    estimate = estimate_matrix_memory(p, no, nv, len(targets), settings,
                                      matrix_kind='V', with_grad=with_grad)
    check_solver_memory(estimate, settings.get('memory_limit_mb'), stage='V matrices')
    return estimate['total_bytes']


def solve(inputs, metadata, controls):
    from .backend import _matrix_targets
    validate_full_inputs(inputs)
    settings = normalize_matrix_controls(controls, 'V')
    targets = _matrix_targets(metadata, inputs['B'].shape[1])
    memory = _memory(inputs, targets, settings, False)
    metadata = dict(fragment_id=metadata.get('fragment_id', 0), target_indices=targets,
                    native_version=matrix_kernel_version)
    started = perf_counter()
    with threadpool_limits(settings['threads'], user_api='blas'):
        b = np.asarray(inputs['B'])
        _, no, nv = b.shape
        vo, vv = np.zeros((no, no)), np.zeros((nv, nv))
        for _, g in _target_integrals(b, targets, settings):
            for sign, weight in ((1, 1.), (-1, 3.)):
                qo, qv = _panels(_channel(g, sign))
                vo += weight * (qo @ qo.T)
                vv += weight * (qv @ qv.T)
        vo, vv = _sym(vo), _sym(vv)
    diagnostics = dict(mode='deterministic', matrix_kind='V',
        native_version=matrix_kernel_version, threads=settings['threads'],
        occupied_frobenius_se=0., virtual_frobenius_se=0.,
        occupied_standard_error=np.zeros_like(vo), virtual_standard_error=np.zeros_like(vv),
        occupied_target_met=True, virtual_target_met=True,
        memory_estimate_bytes=memory, production_draws=0,
        native_timings={'contraction_seconds': perf_counter() - started})
    fingerprint = matrix_request_fingerprint(inputs, metadata, settings, None, matrix_kind='V')
    result = dict(occupied=vo, virtual=vv, matrix_kind='V', diagnostics=diagnostics,
                  metadata=metadata, controls=settings, replay=_Replay(fingerprint))
    validate_matrix_result(result, inputs, matrix_kind='V')
    return result


def pullback(inputs, forward, *, energy_bar, occupied_bar, virtual_bar):
    seed = np.asarray(energy_bar)
    if seed.shape != () or not np.isfinite(seed) or seed != 0:
        raise ValueError('V is matrix-only and requires energy_bar=0')
    replay = forward['replay']
    settings = normalize_matrix_controls(forward['controls'], 'V')
    fingerprint = matrix_request_fingerprint(
        inputs, forward['metadata'], settings, None, matrix_kind='V')
    if (not isinstance(replay, _Replay) or replay.fingerprint != fingerprint
            or forward['metadata'].get('native_version') != matrix_kernel_version):
        raise ValueError('V matrix replay fingerprint changed')
    seeds = []
    for name, value in (('occupied', occupied_bar), ('virtual', virtual_bar)):
        value = np.asarray(value, dtype=np.float64)
        if value.shape != forward[name].shape or not np.isfinite(value).all():
            raise ValueError(f'invalid V {name} cotangent')
        seeds.append(_sym(value))
    so, sv = seeds
    targets = forward['metadata']['target_indices']
    _memory(inputs, targets, settings, True)
    with threadpool_limits(settings['threads'], user_api='blas'):
        b = np.asarray(inputs['B'])
        p, no, nv = b.shape
        x = b.reshape(p, no * nv)
        bbar = np.zeros_like(b)
        for i, g in _target_integrals(b, targets, settings):
            gbar = np.zeros_like(g)
            for sign, weight in ((1, 1.), (-1, 3.)):
                qo, qv = _panels(_channel(g, sign))
                qbar = 2 * weight * ((so @ qo).reshape(no, nv, nv)
                    + (sv @ qv).reshape(nv, no, nv).transpose(1, 0, 2))
                gbar += .5 * (qbar + sign * qbar.swapaxes(1, 2))
            # Each DF factor participates as both target and partner, including
            # i == j. Accumulate both paths before proceeding to the next i.
            bbar[:, i, :] += x @ gbar.transpose(0, 2, 1).reshape(no * nv, nv)
            bbar += (b[:, i, :] @ gbar.transpose(1, 0, 2).reshape(nv, no * nv)).reshape(b.shape)
    return dict(foo=np.zeros_like(inputs['foo']), fvv=np.zeros_like(inputs['fvv']), B=bbar)
