# Density fitting and SCF response

This guide covers disk-backed density fitting (DF), memory budgets and the
SCF reverse pass. See the [DLNO-STC user guide](pyscfad/dlno_stc/README.md)
for solver controls and correlation storage options.

## Optional direct-to-final-layout DF construction

The serial benchmark and water drivers accept
`--df-storage outcore --df-builder direct --df-memory-mb 500000`.
`standard` remains the default builder. This setting is independent of
`--fragment-df-mode`: it changes construction of the global SCF factors only.

The direct builder generates and Cholesky-whitens AO-pair panels, writing them
straight into one contiguous `j3c` dataset. Existing row readers and DF/SCF
pullbacks use the same layout and Cholesky gauge. It eliminates the full
temporary block tensor and subsequent assembly pass. Allow extra space for
calculation scratch and any existing destination file until the final rename.

`--df-memory-mb` is a decimal-MB workspace allowance. The direct planner budgets
the metric, two prefetched integral buffers, whitening/layout copies and a
bounded HDF5 conversion tile together, leaving 20% for native-library overhead.
The write tile is at most 64 MiB or 8% of the allowance, whichever is smaller.
A budget too small for the metric and an indivisible shell panel raises
`MemoryError` before generating integrals. This does not impose an OS RSS limit
or count unrelated SCF/correlation state as builder workspace.

For Python callers, build factors eagerly and attach them before tracing:

```python
from pyscfad.df import direct_outcore

direct_outcore.cholesky_eri(
    reference_mol, "scf_cderi.h5", auxmol=reference_auxmol,
    max_memory=500000,
)
# Inside the differentiable SCF builder, at that same geometry:
mf.with_df.attach_outcore_cderi("scf_cderi.h5")
```

Alternatively, an eager PySCFAD `DF` object supports
`df.incore = False; df.outcore_builder = "direct"; df.build()`.
That object's `max_memory` retains its existing PySCF convention: current RSS
is subtracted before passing the remaining allowance to the builder. The
explicit low-level call and driver `--df-memory-mb` pass the workspace directly.
As with other disk-backed factors, prebuild before JAX tracing and reuse only
at the matching geometry/basis. The direct path requires a full-rank positive
definite auxiliary metric; rank-truncated eigenvalue factors are unsupported.

Construction uses a hidden `.<filename>.direct-*.h5` file in the output
directory, already in the final layout. Completion atomically renames it over
the destination, with no data copy. The destination is a standalone DF file;
unrelated datasets in an old destination are not retained. Ordinary exceptions
remove the partial file and preserve the old destination. An uncatchable kill
can leave the hidden partial file for later cleanup.

## Buffer and cache lifetimes

Compatible SCF consumers accumulate into one shared CDERI cotangent. The DF
producer consumes it once, together with any explicit cotangent. Each reverse
pass needs its own buffer. Contributions from different auxiliary models stay
separate.

The optional occupied-factor cache lasts for one SCF response solve. Its
budget covers factors only. Allow additional memory for metrics and scratch.

## Serial and root-owned MPI STC gradients

`dlno_stc.value_and_grad` scopes its final complete SCF pullback with the
existing resident-buffer, occupied-factor-cache and BLAS-controller helpers
when SCF runs on root. Both system and domain calls use this boundary. The
separate `pyscfad.dlno_stc.ccsd.value_and_grad` entry point also uses it for
CCSD and CCSD(T) response. This includes serial calls and MPI calls with the
explicit `parallel_scf_jk=False`: fragments remain distributed, their completed
cotangents are reduced to root, and root closes shared response once.
An existing caller-owned reverse
scope is reused, including a deliberately disabled one. Work is synchronized
before an owned scope is closed. The default `parallel_scf_jk=True` uses the
distributed DF J/K service and its existing response ownership.

Eligible out-of-core DF sources built or attached inside the traced SCF
builder also combine global AO-Fock and implicit SCF geometry seeds at their
shared producer. Root performs one compatible geometry/metric reverse after
the fragment cotangents arrive. Set `PYSCFAD_STC_COMBINE_SCF_DF=0` before
tracing to use separate geometry responses.

Enable buffer registration **before tracing** `build_mf`. The following
example uses eight CPU threads and a 1024 MiB response cache.

```bash
export OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 OMP_MAX_ACTIVE_LEVELS=1
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYSCFAD_DENSE_BLAS_THREADS=8
export PYSCFAD_DF_SHARED_COTANGENT=1
export PYSCFAD_SCF_OCCUPIED_CACHE=1
export PYSCFAD_SCF_RESPONSE_FACTOR_CACHE_MB=1024
```

Keep the native molecular-integral and preconditioner settings in scope
throughout the reverse pass, including calls outside `build_mf`.

```python
from pyscfad import config_update, dlno_stc

with (config_update("pyscfad_moleintor_opt", True),
      config_update("pyscfad_scf_df_precond", False)):
    energy, mol_bar = dlno_stc.value_and_grad(
        mol, build_mf, static, controls=controls, include_hf=True,
    )
```

The default `pyscfad_scf_df_precond=False` skips Coulomb preconditioning.
Set it to `True` to enable it.

**Ownership requirement:** a shared-buffer scope must reach the DF producer
pullback. A `build_mf` callback that builds DF from its molecule naturally does
so. Unregistered prebuilt factors retain explicit cotangents. If registered
factors were produced on a separate retained tape, either enclose the complete
consumer→SCF→DF chain in the existing
`pyscfad.lib._cotangent_buffer.reverse_scope()` or disable sharing with
`PYSCFAD_DF_SHARED_COTANGENT=0`. An SCF-only partial VJP must not consume a
shared buffer intended for a later DF reverse. Standalone public VJPs outside
an explicit scope still return explicit cotangents.

## Staged out-of-core gradients

For a separate SCF and DF reverse pass, enter
`pyscfad.df._ooc_cotangent.geometry_scope(df_input)`, run the SCF reverse,
then pass `scope.finish(df_input_bar)` to the DF producer reverse.
Set `PYSCFAD_DF_OOC_CAPTURE_FACTORS=1` and `PYSCFAD_DF_OOC_COMPACT=1`
for this path. The scope tells the DF producer when all geometry
contributions are available.
