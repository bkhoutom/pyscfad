"""Cartesian Hessians from deterministic DLNO-CCSD(T) nuclear gradients.

Coordinates and displacements are in bohr; Hessians are in Eh/bohr**2.
Matrices use atom-major Cartesian ordering: (0x, 0y, 0z, 1x, ...).
The local energy surface is defined by fixed reference domain/LIS choices,
with continuous orbitals, integrals, amplitudes, and responses rebuilt at
every geometry. No geometry optimization or mass weighting is performed.
"""
from dataclasses import dataclass
from copy import copy
import os

import numpy as np


@dataclass(frozen=True)
class HessianResult:
    """Final and unsymmetrized finite-difference matrices, each (3N, 3N)."""

    hessian: np.ndarray
    raw_hessian: np.ndarray
    hessian_coarse: np.ndarray
    hessian_fine: np.ndarray | None
    step: float

    @property
    def antisymmetry_max(self):
        """Maximum |H_ij - H_ji| before symmetrizing, in Eh/bohr**2."""
        return float(np.max(np.abs(self.raw_hessian - self.raw_hessian.T)))

    @property
    def extrapolation_correction_max(self):
        """Maximum change from the smaller-step Hessian; not an error bound."""
        if self.hessian_fine is None:
            return 0.
        return float(np.max(np.abs(self.raw_hessian - self.hessian_fine)))


def _inputs(coords, step):
    if np.iscomplexobj(coords):
        raise ValueError('coordinates must be real')
    coords = np.array(coords, dtype=float, copy=True)
    if coords.ndim != 2 or coords.shape[1] != 3 or not coords.shape[0]:
        raise ValueError('coordinates must have shape (natm, 3), with natm > 0')
    if not np.isfinite(coords).all():
        raise ValueError('coordinates must be finite')
    step = float(step)
    if not np.isfinite(step) or step <= 0:
        raise ValueError('step must be finite and positive, in bohr')
    return coords, step


def _gradient(value, shape):
    if np.iscomplexobj(value):
        raise ValueError('gradient must be real')
    value = np.asarray(value, dtype=float)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f'gradient must be finite with shape {shape}, got {value.shape}')
    return value


def _assemble(evaluate, coords, step, richardson, symmetrize):
    steps = (step, step / 2) if richardson else (step,)
    matrices = [np.empty((coords.size, coords.size)) for _ in steps]
    # Complete all four displacements of one column together, so restart
    # progress and individual Cartesian derivatives are easy to inspect.
    for column in range(coords.size):
        for level, displacement in enumerate(steps):
            gradients = []
            for sign, label in ((1, 'plus'), (-1, 'minus')):
                shifted = coords.copy()
                shifted.flat[column] += sign * displacement
                if (shifted.flat[column] == coords.flat[column]
                        or not np.isfinite(shifted.flat[column])):
                    raise ValueError('step cannot produce a finite nonzero coordinate displacement')
                key = f'coord_{column:04d}_{"coarse" if level == 0 else "fine"}_{label}'
                gradients.append(_gradient(evaluate(shifted, key), coords.shape).copy())
            matrices[level][:, column] = ((gradients[0] - gradients[1]) /
                                         (2 * displacement)).ravel()
    coarse = matrices[0]
    fine = matrices[1] if richardson else None
    raw = (4 * fine - coarse) / 3 if richardson else coarse.copy()
    final = (raw + raw.T) / 2 if symmetrize else raw.copy()
    return HessianResult(final, raw, coarse, fine, step)


def finite_difference(gradient, coords, *, step=0.005, richardson=True,
                      symmetrize=True):
    """Differentiate ``gradient(coords_bohr) -> (natm, 3)`` numerically.

    Central differences at ``step`` and ``step/2`` require 12N gradient
    evaluations. Richardson extrapolation gives ``(4*H(step/2)-H(step))/3``.
    With ``richardson=False``, use only ``step`` and 6N evaluations. The
    expected fourth-order convergence assumes smooth, converged gradients.
    Input coordinates are never modified. Raw matrices are always retained.
    """
    coords, step = _inputs(coords, step)
    return _assemble(lambda current, key: gradient(current), coords, step,
                     richardson, symmetrize)


def _options(options):
    options = dict(options)
    for name in ('baseline_controls', 'matrix_controls', 'triples_controls'):
        controls = options.get(name)
        if controls is not None and controls.get('mode', 'deterministic') != 'deterministic':
            raise ValueError(f'numerical Hessians require deterministic {name}')
    if options.get('cc_solver', 'deterministic') != 'deterministic':
        raise ValueError('numerical Hessians require a deterministic CC solver')
    for name in ('include_hf', 'ccsd_t'):
        if not options.get(name, True):
            raise ValueError(f'DLNO-CCSD(T) total Hessians require {name}=True')
        options[name] = True
    options['cc_solver'] = 'deterministic'
    if options.get('stc_cc_controls') is not None:
        raise ValueError('numerical Hessians require deterministic CC controls')
    for name in ('mp2_aux_svd_tol', 'lis_aux_svd_tol'):
        if options.get(name) not in (None, 0):
            raise ValueError('auxiliary compression must be disabled for a fixed-rank Hessian stencil')
        options[name] = None
    if options.get('comm') is not None:
        raise ValueError('the numerical Hessian driver currently supports serial gradient calls')
    if options.get('mp2_grid') is not None:
        raise ValueError('set mp2_grid in the reference selections, not on the Hessian call')
    return options


def _solver_settings():
    from pyscfad import config
    from pyscfad.lno.ccsd import RCCSD
    return dict(
        convergence=(RCCSD.conv_tol, RCCSD.conv_tol_normt, RCCSD.max_cycle),
        diis_space=int(os.environ.get('PYSCFAD_LNO_CCSD_DIIS_SPACE', '3')),
        configuration={name: getattr(config, name[8:]) for name in config.values},
    )


def _molecule_settings(mol):
    from pyscf.gto.mole import NUC_MOD_OF, PTR_ZETA
    from ._ccsd_restart_reference import _molecular_inputs
    values = _molecular_inputs(mol)
    values['nuclear_charges'] = np.asarray(mol.atom_charges())
    values['nuclear_models'] = tuple(
        (int(atom[NUC_MOD_OF]), float(mol._env[atom[PTR_ZETA]]))
        for atom in mol._atm)
    # Environment offsets depend on basis dictionary iteration order across
    # Python processes. Compare physical shell data, not those offsets or the
    # scratch origin slots at the beginning of libcint's environment array.
    values['integral_shells'] = tuple(
        (mol.bas_atom(i), mol.bas_angular(i), mol.bas_kappa(i),
         np.asarray(mol.bas_exp(i)), np.asarray(mol.bas_ctr_coeff(i)))
        for i in range(mol.nbas))
    return values


def kernel(mol, build_mf, static=None, *, build_static=None, step=0.005,
           richardson=True, symmetrize=True, checkpoint_dir=None, resume=False,
           checkpoint_metadata=None, callback=None, **cc_options):
    """Compute a deterministic total DLNO-CCSD(T) Cartesian Hessian.

    ``build_mf(current_mol)`` must return a converged restricted reference,
    using fresh geometry-dependent integral storage. Supply either a CC
    selection plan as ``static`` or ``build_static(reference_mf)``. A single
    reference SCF and selection pass materializes domains, LIS ranks/anchors,
    and quadratures; all displaced gradients use those choices. Each call
    still includes the full continuous orbital and subspace response.

    Other keywords are forwarded to ``ccsd.value_and_grad``. HF and triples
    are included, all stages must be deterministic, and ED/LIS auxiliary
    compression is disabled because its rank replay is not yet supported.
    SCF, CC, and localization convergence should be tighter than for energies.
    Unconverged SCF, CC amplitudes, or CC lambda responses raise before saving
    a gradient. This requires ``pyscfad_dfccsd_custom_response=True``.

    With ``checkpoint_dir``, persist reference selections and each completed
    gradient using the existing atomic HDF5 checkpoint format. Set
    ``resume=True`` to reuse them. ``checkpoint_metadata`` must be a nonempty
    dictionary describing the scientific configuration hidden in callbacks
    and global settings (basis fitting, SCF/CC tolerances, selection cutoffs,
    etc.). The caller must keep it synchronized with those settings. Molecule,
    step, explicit CC options, effective CC settings, input selection, and this
    metadata are validated on resume. A failed gradient is recomputed in full; completed gradients
    are not repeated. No gradient or integral checkpoint is reused at a
    different geometry.

    ``callback(key, energy, gradient, cached)`` reports each completed point.
    The final result includes both step sizes and the unsymmetrized Hessian,
    even when ``symmetrize=True``. No frequencies are computed.
    """
    from . import ccsd
    from pyscfad import config
    from pyscfad.cc._convergence import strict_convergence
    from ._restart import RestartManager, RestartCorruptionError, scientific_digest

    coords, step = _inputs(mol.atom_coords(), step)
    options = _options(cc_options)
    if not config.dfccsd_custom_response:
        raise ValueError('numerical Hessians require pyscfad_dfccsd_custom_response=True')
    if static is not None and build_static is not None:
        raise ValueError('supply either static or build_static, not both')
    if static is None and build_static is None and not resume:
        raise ValueError('supply static or build_static to prepare reference selections')
    if checkpoint_dir is not None and (
            not isinstance(checkpoint_metadata, dict) or not checkpoint_metadata):
        raise ValueError('checkpoint_metadata must describe the SCF and selection callback settings')
    payload = dict(molecule=_molecule_settings(mol), step=step,
                   richardson=bool(richardson), options=options,
                   solver_settings=_solver_settings(), strict_convergence=True,
                   input_selection=None if static is None else scientific_digest(static),
                   callback_settings=checkpoint_metadata)
    manager = RestartManager(checkpoint_dir, resume=resume,
        method='dlno-numerical-hessian-v1', scientific_payload=payload)
    def converged_mf(current):
        mf = build_mf(current)
        if not mf.converged:
            raise RuntimeError('SCF did not converge at a Hessian geometry')
        return mf

    try:
        selected = manager.load_static(expected_type=ccsd.CCSDSelections) if resume else None
        if selected is None:
            if manager.static_digest is not None:
                raise RestartCorruptionError('reference selections are missing from the Hessian checkpoint')
            if static is None and build_static is None:
                raise ValueError('unfinished reference preparation requires static or build_static')
            mf = converged_mf(mol)
            if static is None:
                reference = copy(mf)
                reference._stc_correlation_auxbasis = options.get('correlation_auxbasis')
                plan = build_static(reference)
                del reference
            else:
                plan = static
            selected = ccsd.materialize_static_selections(
                mf, plan, baseline_controls=options.get('baseline_controls'),
                matrix_controls=options.get('matrix_controls'), mp2_aux_svd_tol=None,
                correlation_auxbasis=options.get('correlation_auxbasis'),
                merge_identical=options.get('merge_identical', True))
            manager.save_static(selected)
            del mf

        def evaluate(current, key):
            record = manager.load_record('gradients', key=key) if resume else None
            cached = record is not None
            if cached:
                values = record.scalars
                if not np.array_equal(values['coords'], current):
                    raise RestartCorruptionError(f'displaced coordinates differ for {key}')
                energy, gradient = values['energy'], values['gradient']
            else:
                displaced = mol.set_geom_(current, unit='Bohr', inplace=False)
                with strict_convergence():
                    result = ccsd.value_and_grad(displaced, converged_mf, selected, **options)
                energy = float(result[0])
                gradient = _gradient(result[1].coords, coords.shape).copy()
                if not np.isfinite(energy):
                    raise ValueError(f'nonfinite total energy at {key}')
                manager.save_record('gradients', key=key,
                    scalars=dict(coords=current, energy=energy, gradient=gradient))
            gradient = _gradient(gradient, coords.shape)
            if callback is not None:
                callback(key, energy, gradient.copy(), cached)
            return gradient

        return _assemble(evaluate, coords, step, richardson, symmetrize)
    finally:
        manager.close()
