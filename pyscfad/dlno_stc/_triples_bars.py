"""Accumulate Laplace-point derivatives in the solver's input coordinates."""

import numpy as np
from pyscf import lib
from scipy.linalg.blas import dgemm

from pyscfad.lib._threading import dense_blas_threads


_TILE_BYTES = 256 * 1024**2


def _fold_vv(block):
    """Adjoint of symmetric unpacking, with one copy of each diagonal."""
    folded = lib.hermi_sum(block, axes=(0, 2, 1))
    diag = np.arange(block.shape[1])
    folded[:, diag, diag] = block[:, diag, diag]
    return lib.pack_tril(folded)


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
