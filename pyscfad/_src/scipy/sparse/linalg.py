# Copyright 2021-2025 Xing Zhang
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from functools import reduce
import time
import jax
import numpy
import scipy
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.sparse.linalg import gmres as scipy_gmres
from jax.tree_util import tree_flatten
from pyscfad import ops
from pyscfad.lib import _solver_memory
from pyscfad.lib._threading import fixed_threads
from pyscfad.backend._jax.scipy.sparse.linalg import gmres as jax_gmres


def _has_tracer(*xs):
    leaves = []
    for x in xs:
        if x is None or callable(x):
            continue
        x_leaves, _ = tree_flatten(x)
        leaves.extend(x_leaves)
    return any(isinstance(x, jax.core.Tracer) for x in leaves)

def _matvec_to_scipy(matvec, b):
    def _matvec(x):
        Ax = matvec(x.reshape(b.shape)).ravel()
        # NOTE result may not be writable
        # (required by scipy>=1.12), so make a copy
        return numpy.array(ops.to_numpy(Ax))
    A = LinearOperator((b.size, b.size), matvec=_matvec, dtype=b.dtype)
    return A

def gmres(A_or_matvec, b, x0=None, *,
          tol=1e-05, atol=None, restart=None, maxiter=None, M=None,
          callback=None, callback_type=None, warm_start=None, log=None,
          iterate_callback=None, return_residual_norm=False):
    """Optionally expose the true residual already computed by the inner-iterate solver."""
    if return_residual_norm and iterate_callback is None:
        raise ValueError('return_residual_norm requires the inner-iterate GMRES solver')
    if warm_start is not None and x0 is None:
        x0 = warm_start(A_or_matvec, b, tol=tol, atol=atol, M=M,
                        restart=restart, maxiter=maxiter)
    if _has_tracer(A_or_matvec, b, x0):
        if iterate_callback is not None:
            raise NotImplementedError('inner GMRES iterate callbacks require eager execution')
        del callback, callback_type
        if atol is None:
            atol = 0.0
        if restart is None:
            restart = 20
        return jax_gmres(A_or_matvec, b, x0=x0, tol=tol, atol=atol,
                         restart=restart, maxiter=maxiter, M=M,
                         solve_method='incremental')

    if x0 is not None:
        x0 = x0.ravel()

    if callable(A_or_matvec):
        A = _matvec_to_scipy(A_or_matvec, b)
    else:
        A = numpy.array(ops.to_numpy(A_or_matvec))

    # Preserve caller callbacks. GMRES invokes 'x' callbacks after each
    # restart block's true-residual matvec, so subtract those
    # checks and the optional initial residual to count Krylov steps exactly.
    # Observing existing calls adds no operator or residual evaluations.
    counts = dict(matvecs=0, iterations=0, restart_cycles=0)
    started = time.perf_counter()
    if log is not None:
        operator = scipy.sparse.linalg.aslinearoperator(A)
        def observed_matvec(x):
            counts['matvecs'] += 1
            return operator.matvec(x)
        A = LinearOperator(operator.shape, matvec=observed_matvec, dtype=operator.dtype)
        original_callback = callback
        callback_type = ('x' if callback is None else (callback_type or 'legacy'))
        initial_residual = int(x0 is not None and numpy.any(x0))
        def observed_callback(value):
            if callback_type == 'x':
                counts['restart_cycles'] += 1
                counts['iterations'] = (counts['matvecs'] - initial_residual
                                        - counts['restart_cycles'])
            else:
                counts['iterations'] += 1
            if original_callback is not None:
                original_callback(value)
        callback = observed_callback

    # SciPy promotes non-floating inputs to double. Use the effective dtype
    # and actual RHS size, independent of molecule/basis or solver defaults.
    dtype = numpy.result_type(*[d if numpy.dtype(d).char in 'fdFD' else numpy.float64
                                for d in (A.dtype, b.dtype)])
    with (fixed_threads(),
          _solver_memory.reserve_gmres(b.size, dtype, restart, M is not None,
                                       extra_vectors=3 if iterate_callback is not None else 0)):
        if iterate_callback is not None:
            from ._gmres_iterates import gmres_with_iterates
            u, info, rnorm = gmres_with_iterates(
                A, b.ravel(), x0=x0, rtol=tol, atol=atol, restart=restart,
                maxiter=maxiter, M=M, callback=callback, callback_type=callback_type,
                iterate_callback=iterate_callback)
        elif scipy.__version__ < '1.12':
            u, info = scipy_gmres(A, b.ravel(), x0=x0, tol=tol, atol=atol,
                                  restart=restart, maxiter=maxiter, M=M,
                                  callback=callback, callback_type=callback_type)
        else:
            u, info = scipy_gmres(A, b.ravel(), x0=x0, rtol=tol, atol=atol,
                                  restart=restart, maxiter=maxiter, M=M,
                                  callback=callback, callback_type=callback_type)
    if log is not None:
        # With an exact initial guess or zero RHS there are no Krylov steps.
        counts['restart_cycles'] = (counts['matvecs'] - counts['iterations']
                                    - min(initial_residual, counts['matvecs']))
        log.info('SCF lambda GMRES: iterations=%d restart_cycles=%d '
                 'operator_evaluations=%d wall_seconds=%.3f info=%d',
                 counts['iterations'], counts['restart_cycles'],
                 counts['matvecs'], time.perf_counter() - started, info)
    if info > 0:
        raise RuntimeError(f'scipy gmres failed to converge in {info} iterations.')
    elif info < 0:
        raise RuntimeError('scipy gmres failed.')
    # SciPy checks the true (unpreconditioned) residual before returning
    # success, including for a nonzero warm-start vector. Do not repeat the
    # expensive operator application here.
    if not numpy.isfinite(u).all():
        raise RuntimeError('scipy gmres returned a nonfinite solution.')
    if return_residual_norm:
        return u.reshape(b.shape), info, rnorm
    return u.reshape(b.shape), info


def gmres_safe(A_or_matvec, b, x0=None, *,
               tol=1e-05, atol=None, restart=None, maxiter=None, M=None,
               callback=None, callback_type=None, cond=1e-6):
    if _has_tracer(A_or_matvec, b, x0):
        return gmres(A_or_matvec, b, x0=x0, tol=tol, atol=atol,
                     restart=restart, maxiter=maxiter, M=M,
                     callback=callback, callback_type=callback_type)

    if callable(A_or_matvec):
        A = _matvec_to_scipy(A_or_matvec, b)
    else:
        A = numpy.array(ops.to_numpy(A_or_matvec))

    k = 3
    v_null = None
    while True:
        if k > b.size:
            raise RuntimeError
        w, v = eigsh(A, k=k, which='SM')
        if numpy.all(abs(w) >= cond) and w[-1] > 0:
            break
        elif numpy.any(abs(w) < cond) and w[-1] >= cond:
            v_null = v[:,abs(w)<cond]
            break
        else:
            k += 3
            continue

    if v_null is None:
        return gmres(A_or_matvec, b, x0=x0,
                     tol=tol, atol=atol, restart=restart, maxiter=maxiter, M=M,
                     callback=callback, callback_type=callback_type)

    # pylint: disable=unnecessary-lambda-assignment
    _proj_to_null = lambda u: v_null @ (v_null.T @ u)
    _proj_to_range = lambda u: u - _proj_to_null(u)
    if callable(A_or_matvec):
        # pylint: disable=function-redefined
        def _matvec(u):
            u_range = _proj_to_range(u)
            Au = A_or_matvec(u_range.reshape(b.shape)).ravel()
            Au = numpy.array(ops.to_numpy(Au))
            return _proj_to_range(Au) + _proj_to_null(u)
        A = LinearOperator((b.size, b.size), matvec=_matvec)
    else:
        P_null = numpy.dot(v_null, v_null.T)
        P_range = numpy.eye(A_or_matvec.shape[0]) - P_null
        A = reduce(numpy.dot, (P_range, A_or_matvec, P_range)) + P_null

    if x0 is not None:
        x0 = x0.ravel()
    u, info = scipy_gmres(A, b.ravel(), x0=x0, tol=tol,
                          restart=restart, maxiter=maxiter, M=M, atol=atol,
                          callback=callback, callback_type=callback_type)

    if info > 0:
        raise RuntimeError(f'scipy gmres failed to converge in {info} iterations.')
    elif info < 0:
        raise RuntimeError('scipy gmres failed.')

    u = _proj_to_range(u)
    return u.reshape(b.shape), info
