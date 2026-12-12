# Deterministic DLNO numerical Hessian implementation plan

> **For agentic workers:** Use test-driven implementation and independent review. The user has approved implementation in the existing checkout and water4 test directory.

**Goal:** Compute Cartesian DLNO-CCSD(T) Hessians from analytical gradients at +/-0.005 and +/-0.0025 bohr, with Richardson extrapolation and resumable displacement calculations.

**Architecture:** An importable `dlno_stc/numerical_hessian.py` separates finite-difference assembly from the DLNO gradient adapter. A reference-selection materializer fixes discrete labels, ranks, frame anchors, and quadratures; geometry-dependent orbitals and responses remain live. The water4 driver supplies scientific inputs and saves the resulting arrays.

**Tech stack:** NumPy, existing PySCFAD deterministic gradient API and HDF5 restart storage; pytest.

**Spec:** User-approved design in this conversation: package wrapper, separate concise water4 driver, supplied energy/gradient style, timing utility removable.

## Global constraints

- Work in the requested paths on the existing `dlno-stc` branch; preserve unrelated work and `water4.xyz`.
- No changes to CC/MP2/triples equations. Use total nuclear gradients, including HF exactly once.
- Only deterministic stages; no additional dependencies.
- Cartesian order is atom-major x,y,z; matrices have shape (3N,3N), units Eh/bohr^2.
- Keep both raw finite-difference Hessians, raw extrapolation, and optional symmetric final matrix.
- Reuse only fixed reference selections across geometries. ED and LIS auxiliary compression are disabled explicitly until rank replay is supported.
- Each completed gradient is checkpointed atomically; changed geometry/settings reject resume. Caller supplies serializable callback configuration as checkpoint metadata.
- First version computes Cartesian Hessians; frequencies are separate future postprocessing.

## Review focus

- Factor-of-two/sign/index errors: polynomial potential with an independently known non-diagonal Hessian.
- Non-smooth/noisy derivatives: preserve and report unsymmetrized antisymmetry and extrapolation correction.
- Interrupted or mismatched restarts: completed gradients reused only with matching settings and selections.
- Deferred selection accidentally repeated at every displacement: materialize domains and LIS once, test fixed labels and unchanged input.
- Production water4 settings exceed local memory: validate locally with explicit affordable settings and report the actual tested basis.

## Task 1: Fixed reference selections

Files: `dlno_stc/ccsd.py`, `dlno_stc/test/test_materialize_cc_selections.py`.

Interface: `materialize_static_selections(mf, static, *, baseline_controls=None, matrix_controls=None, mp2_aux_svd_tol=1e-3, correlation_auxbasis=None, merge_identical=True) -> CCSDSelections`.

- [x] Add and run failing tests for reference materialization, including sequential D selection.
- [x] Build domain/LIS selections through existing preparation and matrix routines without unnecessary CC solves.
- [x] Verify full selection replay and already-materialized behavior.

## Task 2: Hessian driver

Files: `dlno_stc/numerical_hessian.py`, `dlno_stc/test/test_numerical_hessian.py`, package README.

Interfaces: `finite_difference(gradient, coords, *, step=0.005, richardson=True, symmetrize=True) -> HessianResult`; `kernel(mol, build_mf, static=None, *, build_static=None, step=0.005, richardson=True, symmetrize=True, checkpoint_dir=None, resume=False, checkpoint_metadata=None, callback=None, **cc_options) -> HessianResult`.

Result fields: `hessian`, `raw_hessian`, `hessian_coarse`, `hessian_fine`, `step`; properties `antisymmetry_max`, `extrapolation_correction_max`.

- [x] Write failing polynomial, invalid-input, adapter, interruption/resume tests.
- [x] Implement central differences and Richardson assembly, fixed-selection gradient adapter, and per-displacement restart storage.
- [x] Run focused tests plus affected selection/restart regressions.

## Task 3: Concise water4 example and molecular validation

Files: `TEST_general/dlno_stc_test/numerical_hessian/water4_test/driver.py`, `input.par`, `run.sh`, `README.md`; remove unused `util.py`.

- [x] Preserve physical settings while tightening derivative convergence; provide basis/memory/thread overrides.
- [x] Replace timing/benchmark machinery with a direct Hessian call, progress, and NPZ outputs.
- [ ] Verify syntax and check-only mode, run the requested cc-pVTZ water4 Hessian, inspect symmetry/finiteness and resume behavior.
- [x] Independently review implementation and report actual validation and any limitations.

## Execution notes

- Initial checkout was clean. The requested installed editable checkout is used in place so the supplied drivers exercise the new module.
- Validation uses Python 3.11 with the native deterministic kernels built and the checkout installed in editable mode.
- User steering: use `geometric_opt/water4/results/optimized.xyz` with cc-pVTZ. The stored optimization was converged at cc-pVDZ; use those coordinates directly, without reoptimization. The requested run uses atom-singleton sequential D selection, 8 threads, and 6000 MB.
- The preliminary STO-3G run was interrupted after two completed displaced gradients when switching to the requested optimized geometry/basis. Its checkpoint is diagnostic only and is not reused for production.
- Review exposed permissive existing CC/Lambda convergence handling. Added an opt-in strict convergence context in the CC layer; Hessian points require converged SCF, CC amplitudes, and Lambda before checkpointing. The checkpoint identity includes this policy and effective CC settings.
- Review fixes: reference callbacks inherit the correlation fit; physical nuclear and shell values are included in restart identity; MP2 grid overrides must be set in reference selection. Focused Hessian suite now has 33 passing cases.
- Cross-process molecular validation exposed randomized basis storage offsets in the first restart fingerprint. Replaced raw integral offsets with ordered physical shell values and nuclear charge models. Equivalent-storage regression passes, and three Python hash seeds produce the same cc-pVTZ water4 fingerprint. The initial validated gradient is preserved in `water4_optimized_ccpvtz_initial`; current production uses a new compatible checkpoint.
- First strict cc-pVTZ displaced gradient: total energy -305.3806381070466 Eh, finite (12,3) gradient, translation residual 3.7147e-11 Eh/bohr. Fresh-process identity matches the current production checkpoint. Evidence is in the water4 `results/validation.json`.
- The full 144-displacement cc-pVTZ calculation was launched as a resumable background job. Full Hessian numerical inspection remained pending at commit time. The external water4 driver and run artifacts are outside this repository.
- Pre-commit verification: the combined Hessian, selection-materialization, and strict-convergence suite passed 41 tests. Existing native CC and affected fragment/gradient regression tests also passed during implementation.
