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

The two triples translation units share the layout in
[triples_prepared.h](triples_prepared.h). The included files implement
individual stages within those translation units.

* [triples_types.h](triples_types.h) defines the contraction data and workspace.
  [triples_deterministic.inc](triples_deterministic.inc) and
  [triples_quadrature.inc](triples_quadrature.inc) implement occupied-block
  contractions, spin combinations and their derivatives.
* [triples_streaming.inc](triples_streaming.inc) processes bounded batches.
  It includes [triples_one_permutation.inc](triples_one_permutation.inc) for
  the connected numerator and [triples_grouped_adjoint.inc](triples_grouped_adjoint.inc)
  for the reverse contractions.
* [triples_stable.inc](triples_stable.inc) and [triples_graph.inc](triples_graph.inc)
  implement dressing, sharing intermediate transforms and accumulating their
  derivatives.

The dressing code uses column-major buffers and borrowed views from
[dense_matrix.h](../../cc/cpp/dense_matrix.h). Both stages use the same
SciPy LP64 BLAS interface as CCSD. The Python adapter limits BLAS to one
thread per call while C++ distributes work with OpenMP.

## Building

Follow the [installation instructions](../../../README.md#building-this-checkout)
from the repository root. The CMake entry point remains `pyscfad/cc/cpp`.
When rebuilding manually, keep both source directories in the package tree.
The deterministic extension requires no Armadillo library.

The Python binding names and checkpoint identifiers stay the same across
the source move. Completed contributions can be restored after the usual
compatibility checks. Temporary replay objects remain local to their provider.
