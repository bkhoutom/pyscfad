# Deterministic DLNO kernels

The [CCSD build](../../cc/cpp/CMakeLists.txt) compiles these sources into
`pyscfad.cc._ccsd_kernels` alongside the [RCCSD kernels](../../cc/cpp/README.md).
Both the deterministic DLNO drivers and the deterministic paths in
`dlno_stc` use that extension. The stochastic extension builds separately.

| Source | Calculation | Python interface |
| --- | --- | --- |
| [domain_mp2.cpp](domain_mp2.cpp) | Selected MP2 energies, D and W matrices, sequential virtual selection and input derivatives | [_native_mp2.py](../_native_mp2.py) |
| [ccsd_t.cpp](ccsd_t.cpp) | Triples energy and adjoints at each quadrature point | [_native_triples.py](../_native_triples.py) |
| [ccsd_t_dressing.cpp](ccsd_t_dressing.cpp) | Transform the external tensor indices and propagate derivatives through the transforms | [_native_triples.py](../_native_triples.py) |

## Domain MP2 and LIS densities

The scalar MP2 calculation processes targets in batches to bound amplitude
storage. D and W use the same propagator. The Python adapter obtains symmetric
eigensystems from SciPy LAPACK. The reverse pass differentiates the matrix
exponential, including off-diagonal Fock response and degenerate eigenspaces.

Column-major matrix views carry leading dimensions. The kernels retain the
virtual eigenbasis and tile occupied partners. They use the CCSD
`parallel_gemm` helper outside worker regions and serial GEMM within them.
An ordinary delayed pullback retains only replay metadata between calls.

Sequential W retains amplitudes and integral Gram matrices until the occupied
projection is available. The reverse pass rebuilds these tensors once and
projects both legs. It passes the accumulated rotation derivative through the
fixed-rank occupied selection and combines the resulting W derivative with
the direct derivative before reversing the factors and propagators.

Sequential D replaces the integral Gram matrix in the density with the
spin-adapted amplitude. Both amplitude derivatives contribute to the full
extended domain. The MP2 energy retains its separate bare-integral term.

## Triples

For the [half-Laplace partition](../../../doc/source/user_guide/smooth_lis_triples.md),
each external occupied or virtual index carries its factor at half the
quadrature time. Internal contraction indices stay bare. The selected
occupied index carries `U^T O` with `O = exp[(t/2)(F_oo - mu I)]`.

1. [triples_prepared.h](triples_prepared.h) defines the 26 tensor slots,
   their C-order shapes and the selected axes. The eight base slots share
   six sources because both connected terms use the same doubles amplitudes.
2. In [ccsd_t_dressing.cpp](ccsd_t_dressing.cpp), `StableDressing` shares
   intermediate axis transforms. Its pullback reuses retained parents when
   they fit the cache budget and otherwise reconstructs them.
3. In [ccsd_t.cpp](ccsd_t.cpp), `evaluate_point` visits occupied blocks
   `(s,j,k)` with `k <= j`. For each block, `build_connected` forms the six
   pair permutations of the connected numerator W. The spin sum gives
   K = A W. The disconnected term L/2 comes directly from singles slices.
   The block contributes `f <K, W + L/2>` with
   `f = -weight * (2 - delta_jk) / 3`.
4. The reverse pass uses `A (2 f W + f L/2)` for the connected derivative.
   `plan_adjoint` groups updates by destination slice. Only the current
   occupied batch keeps virtual cubes, each of size `nv**3`.

The dressing code uses column-major buffers and borrowed views from
[dense_matrix.h](../../cc/cpp/dense_matrix.h). Both stages use the same
SciPy LP64 BLAS interface as CCSD. The Python adapter limits BLAS to one
thread per call while C++ distributes work with OpenMP.

## Building

Follow the [installation instructions](../../../README.md#building-this-checkout)
from the repository root. The CMake entry point remains `pyscfad/cc/cpp`.
When rebuilding manually, keep both source directories in the package tree.
The deterministic extension requires no Armadillo library.

The Python binding names and checkpoint identifiers remain stable. Completed
contributions can be restored after the usual compatibility checks.
Temporary replay objects remain local to their provider.
