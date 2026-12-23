"""One direct AO integral stream per direction for all LIS in a domain."""

import numpy
from pyscf.ao2mo import _ao2mo as pyscf_ao2mo
import scipy.linalg

from pyscfad.ao2mo import _ao2mo
from pyscfad.df import _cderi_vjp
from pyscfad.lib._threading import dense_blas_threads
from . import _df_direct, _df_symmetric


class BatchedLIS:
    """Retain separate MO-pair factors, then reuse the shared geometry seeds.

    Only the raw integral block is shared across fragments. No cross-fragment
    MO pairs or auxiliary-indexed half transforms are constructed.
    """

    def __init__(self, scope, coefficients):
        self.scope = scope
        self.coeffs = {i: numpy.asfortranarray(c) for i, c in coefficients.items()}
        self.factors = {}
        self.seeds = {}
        for i, c in self.coeffs.items():
            if c.ndim != 2 or c.shape[0] != scope.mol.nao or c.dtype != numpy.float64:
                raise ValueError('Expected real float64 LIS orbitals in local AO order')
            self.factors[i] = numpy.empty((scope.auxmol.nao, c.shape[1]**2), order='F')
        scope.receipt['lis_batch_bytes'] = sum(x.nbytes for x in self.factors.values())
        scope.receipt['lis_batch_size'] = len(self.coeffs)
        if not self.coeffs:
            return
        low = scope.metric_factor()
        for p0, p1, raw in self._blocks():
            for i, c in self.coeffs.items():
                self.factors[i][p0:p1] = pyscf_ao2mo.nr_e2(
                    raw, c, self._slices(i), aosym='s2', mosym='s1')
            del raw
        with dense_blas_threads():
            for i, factor in self.factors.items():
                self.factors[i] = scipy.linalg.solve_triangular(
                    low, factor, lower=True, overwrite_b=True, check_finite=False)

    def _slices(self, i):
        n = self.coeffs[i].shape[1]
        return (0, n, 0, n)

    def _blocks(self):
        # The direct producer already limits the raw buffers to the DF budget.
        # Each invocation of nr_e2 produces only one fragment's MO block.
        for p0, p1, raw in _df_direct._local_direct_raw_int3c_blocks(
                self.scope.mol, self.scope.auxmol):
            yield p0, p1, numpy.ascontiguousarray(raw)
            del raw

    def consume(self, i, factor_bar):
        """Release one solver's factors and retain its unwhitened seed once."""
        factor = self.factors.pop(i)
        if not self.scope.with_grad:
            return
        z, low_bar = _df_symmetric.factor_pullback(
            self.scope.metric_factor(), factor, numpy.asarray(factor_bar),
            symmetric=True, receipt=self.scope.receipt)
        _cderi_vjp._zero_strict_upper_inplace(low_bar)
        self.seeds[i] = self.scope.add(
            self.coeffs[i], z, low_bar, self._slices(i), symmetric_packed=True)

    def coefficient_pullback(self):
        """Accumulate each LIS coefficient response during one raw replay."""
        if self.factors or self.coeffs.keys() != self.seeds.keys():
            raise RuntimeError('Incomplete batched LIS response')
        if not self.seeds:
            return {}
        bars = {i: numpy.zeros_like(c, order='C') for i, c in self.coeffs.items()}
        for p0, p1, raw in self._blocks():
            for i, c in self.coeffs.items():
                z = self.seeds[i][p0:p1].reshape(p1-p0, -1)
                bars[i] += numpy.asarray(_ao2mo.nr_e2_mo_coeff_vjp(
                    raw, c, z, self._slices(i), aosym='s2', mosym='s1'))
            del raw
        self.seeds.clear()
        return bars
