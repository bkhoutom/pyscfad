# Deterministic DLNO

Use `pyscfad.dlno` for domain MP2 and `pyscfad.dlno.ccsd` for DLNO-CCSD
and DLNO-CCSD(T). Both use Boys-localized occupied orbitals. The CPU
implementation builds the [DLNO kernels](cpp/README.md) into the same
C++17 extension as `pyscfad.cc`. Follow the
[build instructions](../../README.md#building-this-checkout) in the source tree.
Serial calculations require neither MPI nor a stochastic solver.

## Total energy and nuclear gradient

This small example uses two separated hydrogen molecules. The selection
callback receives the converged reference during the gradient calculation.

```python
from pyscfad import config_update, dlno, gto, scf
from pyscfad.dlno import ccsd

mol = gto.Mole(atom='H 0 0 0; H 0 0 .75; H 0 0 6; H 0 0 6.75',
               basis='sto-3g', verbose=0)
mol.build(trace_exp=False, trace_ctr_coeff=False)

def build_mf(mol):
    mf = scf.RHF(mol).density_fit()
    mf.conv_tol = 1e-12
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('RHF did not converge')
    return mf

def select(mf):
    domains = dlno.build_domain_selections(mf, frozen=0)
    return ccsd.build_static_selections(mf, domains, thresh_occ=1e-4, thresh_vir=1e-5)

with config_update('pyscfad_scf_implicit_diff', True):
    energy, gradient = ccsd.value_and_grad(
        mol, build_mf, build_static=select, ccsd_t=True, include_hf=True)
    print(energy, gradient.coords)
```

The energy is in hartree and `gradient.coords` is in hartree/bohr.
Forces have the opposite sign. The default returns the correlation
contribution. Set `include_hf=True` for the total or `return_components=True`
to append the MP2 and fragment contributions. Omit `ccsd_t=True` for CCSD.

For an energy alone, call `mf = build_mf(mol)` and then
`ccsd.kernel(mf, select(mf), ccsd_t=True, include_hf=True)`.
For domain MP2 alone, build `domains = dlno.build_domain_selections(mf, frozen=0)`
and use `dlno.kernel(mf, domains, controls={})` or
`dlno.value_and_grad(mol, build_mf, domains, controls={}, include_hf=True)`.

## Reusing selections and calculations

* W selection and a domain MP2 baseline are the defaults. D selection also
  supports sequential virtual selection. V requires a global MP2 baseline.
  Keep the same correlation fitting basis and compression settings across
  selection and evaluation.
* For finite differences, resolve ranks, orbital anchors and quadratures
  once with `static = ccsd.materialize_static_selections(mf, select(mf))`.
  Pass `static` as the selection to both `kernel` and `value_and_grad`.
  Recompute the mean field at each displaced geometry. These derivatives
  hold discrete decisions fixed while differentiating the continuous data.
* For a serial CC restart, supply `checkpoint_dir` on the first call
  and add `resume=True` when continuing it. Use a separate directory for
  each package. Rebuild selections when switching from `pyscfad.dlno_stc`.
* CC solver controls can be omitted. Sampling options and stochastic
  solver requests raise an error. For large jobs, see the `ccsd.kernel`
  docstring for auxiliary compression, the virtual ladder cache and the
  triples workspace limit. The workspace limit covers only triples buffers.

Run `python -m pytest -q pyscfad/dlno/test` from the built checkout.
The molecular regression blocks stochastic imports and checks MP2, D/W/V
selection, fragment CC energies, coordinate gradients and serial restart.

## Deterministic results and compatibility

A fragment contributes its projected CCSD and optional triples energies
minus its LIS MP2 energy. For a domain baseline, the weak-pair energy is
already included in MP2. For a global baseline, the full active-space MP2
energy is evaluated once. The public component records retain zero sample
counts and standard errors for existing readers.

Use the default triples partition for the symmetric half-Laplace calculation.
Older input files and serial checkpoints keep their partition identifier.
The Python solver uses the shared native extension through a private adapter.

For localized occupied targets, use `boys_coeff` on the domain data and
`boys_indices` on each fragment selection. Historical field names are retained in saved selections
and JAX trees so that earlier deterministic checkpoints can be resumed.

## Calculation stages

The public entry points are `dlno.kernel`, `dlno.value_and_grad` and their
counterparts in `dlno.ccsd`. The modules below share one SCF reference
and reuse saved domain and local interacting space (LIS) selections.

| Stage | Implementation |
| --- | --- |
| SCF initialization and final gradient | `scf_response.py` collects cotangents and applies the SCF pullback once. |
| Localization and domains | `localization.py` assigns Boys orbitals. `domains.py` builds and screens domains. `domain_orbitals.py` reconstructs their orbitals. |
| Local density fitting | `local_df.py` projects Fock blocks and fitted factors, compresses the auxiliary space and applies the corresponding derivatives. |
| MP2 baseline | `domain_mp2.py` runs domain or global MP2. `weak_pairs.py` evaluates the weak-pair contribution for domain MP2. |
| LIS construction | `lis_densities.py` builds D, W or V and their derivatives. `lis.py` selects the orbitals. `smooth.py` transports fixed-rank frames and evaluates noncanonical MP2. |
| CCSD and triples | `ccsd.py` combines fragment corrections with the baseline. `ccsd_t.py` evaluates triples and their derivatives. |
| Shared quadrature | `_mp2_triples_quadrature.py` fits the global MP2 grid and the separate fragment triples grids. |
| Finite differences | `numerical_hessian.py` assembles a Hessian from analytical gradients. |

The public drivers and checkpoint format are unchanged. Code importing
internal modules directly must use the new paths. For example, the scalar
solver is now `domain_mp2.solve` and the density solver is
`lis_densities.solve_matrices`.
