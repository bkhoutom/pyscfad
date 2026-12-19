"""Deterministic DLNO-CCSD and DLNO-CCSD(T) energies and nuclear gradients.

Each physical fragment F replaces the MP2 contribution in its local
interacting space (LIS) with a projected coupled-cluster energy.

.. code-block:: text

    E_corr = E_MP2(base) + sum_F [E_CCSD(F) + E_triples(F) - E_MP2(LIS, F)]

The triples increment vanishes for CCSD. The projection uses the normalized
Boys targets in the extended domain (ED). Fragments may share an ED while
retaining separate LIS corrections. With ``boys_grouping='atom_singleton'``,
the Boys orbitals of an atom share a domain and each has its own correction.

:func:`build_static_selections` specifies the spaces for :func:`kernel`
and :func:`value_and_grad`. Gradients hold domain membership, ranks, anchors
and quadratures fixed. They include the response of the orbitals, density
matrices and projectors within those choices.
"""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import gc
import os

import jax
import numpy
from pyscf import lib

from pyscfad import numpy as np
from pyscfad.lno.ccsd import _impurity_solve_core
from pyscfad.tools import resource_profile

from . import domain_mp2, lis_densities, scf_response
from ._memory import memory_calculation, release_memory as _release_memory
from ._mp2_triples_quadrature import build_mp2_grid, build_triples_grid, resolve_mp2_grid
from ._selection import (
    DEFAULT_MP2_NAF_TOL, _cc_groups, build_domain_groups,
    physical_fragments_in_group as _group_cc_fragments,
)
from ._solver_inputs import (
    normalize_matrix_controls, normalize_mp2_controls, normalize_triples_controls,
    validate_input_cotangents,
)
from .domain_orbitals import build_boys_ed_frame
from .local_df import (
    apply_input_pullback, basis_identity, basis_kwargs, configure_cache,
    make_compressor, normalize_tolerance, selection_auxbasis, validate_selection_basis,
)
from .timings import response as profile_response
from .weak_pairs import weak_pair_energy_sum


CC_SELECTIONS_SCHEMA_VERSION = 19


def _clear_jax_caches(stage, *live_results, **metadata):
    """Optionally trade recompilation for lower residency between eager stages.

    Clearing JAX's compilation caches leaves saved VJP residuals live.
    This does not impose a hard memory limit or change the selected spaces.
    """
    if os.environ.get('PYSCFAD_STC_CLEAR_JAX_CACHES', '0').lower() not in (
            '1', 'true', 'yes', 'on'):
        return
    _release_memory(stage, *live_results, clear_caches=True,
                    profile_prefix='dlno.cc', **metadata)


@dataclass(frozen=True)
class CCSDSelections:
    """Reference settings and per-fragment LIS choices.

    A new selection has a pending ``selection_options`` mapping. The solver
    can choose orbitals one fragment at a time. For reuse across geometries,
    :func:`materialize_static_selections` fills all slots and clears the mapping.
    """
    lis_static: object
    controls_identity: tuple
    schema_version: int = CC_SELECTIONS_SCHEMA_VERSION
    mp2_fragment_energies: tuple | None = None
    selection_options: dict | None = None
    correlation_basis_identity: str | None = None
    mp2_grid: tuple | None = None
    mp2_grid_diagnostics: dict | None = None
    baseline_kind: str = 'domain'
    # Unset for a deferred plan or legacy record. Zero explicitly disables NAF.
    mp2_aux_svd_tol: float | None = None

    @property
    def mp2_static(self):
        return self.lis_static.mp2_static

    @property
    def fragments(self):
        return self.lis_static.fragments


@dataclass(frozen=True)
class FragmentComponents:
    """Projected correlation energies (hartree) for one physical fragment.

    ``e_triples`` is the (T) increment alone. ``matrix_energy_diagnostic``
    is the full-ED MP2 energy for D or W, distinct from the LIS subtraction
    ``e_mp2_lis``. V supplies no domain energy.
    """

    fragment_index: int
    e_mp2_lis: float
    e_ccsd: float
    e_triples: float
    matrix_energy_diagnostic: float | None
    nocc_lis: int | None = None
    nvir_lis: int | None = None
    direct_host_bar_norm: float | None = None
    native_host_bar_norm: float | None = None
    matrix_diagnostics: dict | None = None
    triples_method: str = 'none'
    triples_standard_error: float = 0.
    triples_samples: int = 0
    triples_timings: dict | None = None
    triples_diagnostics: dict | None = None
    ccsd_method: str = 'deterministic'
    ccsd_diagnostics: dict | None = None
    auxiliary_compression: dict | None = None

    @property
    def e_ccsd_t(self):
        return self.e_triples


@dataclass(frozen=True)
class CCSDComponents:
    """Correlation energies in hartree for a domain or global MP2 baseline.

    ``e_mp2_base`` already includes ``e_mp2_weak`` for the domain baseline.
    For global MP2 all active pairs enter directly and ``e_mp2_weak`` is zero.
    """

    e_mp2_base: float
    e_mp2_weak: float
    fragments: tuple
    matrix_kind: str
    baseline_standard_error: float
    baseline_kind: str = 'domain'

    @property
    def e_ccsd(self):
        return sum(f.e_ccsd for f in self.fragments)

    @property
    def e_mp2_lis(self):
        return sum(f.e_mp2_lis for f in self.fragments)

    @property
    def e_triples(self):
        return sum(f.e_triples for f in self.fragments)

    @property
    def e_ccsd_t(self):
        return self.e_triples

    @property
    def e_corr(self):
        return self.e_mp2_base + self.e_ccsd + self.e_triples - self.e_mp2_lis

    @property
    def triples_standard_error(self):
        """Return the zero uncertainty recorded for deterministic triples."""
        return sum(f.triples_standard_error**2 for f in self.fragments)**.5


# Selection settings and compatibility with saved calculations

def _cc_solver_options(cc_solver, lis_aux_svd_tol=None):
    """Validate solver choice and normalize the optional local DF cutoff."""
    if cc_solver != 'deterministic':
        raise ValueError("cc_solver must be 'deterministic'")
    tolerance = normalize_tolerance(lis_aux_svd_tol)
    return {} if tolerance is None else {'lis_aux_svd_tol': tolerance}


def _normalize_controls(baseline_controls, matrix_controls, mp2_grid=None,
                        matrix_kind='W'):
    """Resolve one MP2/density quadrature, independently of the triples grid."""
    grid = resolve_mp2_grid(mp2_grid)

    def with_grid(controls):
        if controls is None:
            controls = {}
        if not isinstance(controls, dict):
            raise TypeError('controls must be a dictionary')
        if {'laplace_roots', 'laplace_weights'} & controls.keys():
            raise ValueError('CC MP2/density quadrature belongs in mp2_grid=(roots, weights), '
                             'not baseline_controls or matrix_controls')
        return dict(controls, **grid)

    baseline = normalize_mp2_controls(with_grid(baseline_controls))
    baseline.setdefault('mode', 'deterministic')
    baseline.setdefault('global_seed', 0)
    matrix = normalize_matrix_controls(
        ({} if matrix_controls is None else matrix_controls) if matrix_kind == 'V'
        else with_grid(matrix_controls), matrix_kind)
    return baseline, matrix


def _validate_baseline(baseline_kind, matrix_kind, baseline_controls):
    if baseline_controls is not None and not isinstance(baseline_controls, dict):
        raise TypeError('baseline_controls must be a dictionary')
    if baseline_kind not in ('domain', 'global'):
        raise ValueError("baseline_kind must be 'domain' or 'global'")
    if matrix_kind == 'V' and baseline_kind != 'global':
        raise ValueError("matrix_kind='V' requires baseline_kind='global'")


def _scientific_identity(baseline, matrix):
    # Thread and memory limits do not alter the physical selection.
    # Keep the quadrature and numerical controls in the checkpoint identity.
    operational = {'threads', 'memory_limit_mb', 'virtual_block_size'}

    def freeze(value):
        if isinstance(value, dict):
            return tuple((key, freeze(item)) for key, item in sorted(value.items())
                         if key not in operational)
        if isinstance(value, (list, tuple, numpy.ndarray)):
            return tuple(freeze(item) for item in value)
        return value.item() if isinstance(value, numpy.generic) else value

    grid_keys = {'laplace_roots', 'laplace_weights'}
    return (freeze({key: baseline[key] for key in grid_keys}),
            freeze({key: value for key, value in baseline.items() if key not in grid_keys}),
            freeze({key: value for key, value in matrix.items() if key not in grid_keys}))


def _validate_run(static, baseline_controls, matrix_controls, mp2_grid=None):
    if not isinstance(static, CCSDSelections):
        raise TypeError('static must be CCSDSelections from build_static_selections')
    if vars(static).get('schema_version') != CC_SELECTIONS_SCHEMA_VERSION:
        raise ValueError(
            'incompatible CC selection schema. Rebuild domain-space LIS selections')
    if static.lis_static.smooth_frames is None or static.lis_static.triples_grid is None:
        raise ValueError('only smooth LIS treatment is supported. Rebuild smooth selections')
    if static.mp2_grid is None:
        raise ValueError('CC selections have no saved MP2 grid. Rebuild selections')
    _validate_baseline(static.baseline_kind, static.lis_static.matrix_kind, baseline_controls)
    if static.lis_static.sequential_virtual and static.lis_static.matrix_kind not in ('W', 'D'):
        raise NotImplementedError('sequential_virtual supports W and D matrices only')
    baseline, matrix = _normalize_controls(
        baseline_controls, matrix_controls, static.mp2_grid if mp2_grid is None else mp2_grid,
        static.lis_static.matrix_kind)
    if static.selection_options is None and any(f is None for f in static.fragments):
        raise ValueError(
            'CC selections must include every physical fragment. Rebuild selections')
    if _scientific_identity(baseline, matrix) != static.controls_identity:
        raise ValueError('scientific controls differ from the saved LIS selection')
    return baseline, matrix


def _fragment_dimensions(static, index):
    if not isinstance(static, CCSDSelections):
        return None, None
    item = static.fragments[index]
    if item is None:
        return None, None
    parent = item.parent_dimensions
    occ = (parent[0] if item.full_occupied_space else
           len(item.internal_occ_keep) + len(item.occupied_lno_keep))
    vir = (parent[1] if item.full_virtual_space else
           len(item.internal_vir_keep) + len(item.virtual_lno_keep))
    return occ, vir


def _bar_norm(*trees):
    squares = [np.sum(np.abs(leaf)**2) for leaf in jax.tree_util.tree_leaves(trees)
               if hasattr(leaf, 'dtype') and leaf.dtype != jax.dtypes.float0]
    return float(np.sqrt(sum(squares)))


# Reference selections and fixed-rank replay

def build_static_selections(mf, mp2_static, *, lno_thresh_occ=None, lno_thresh_vir=None,
                            thresh_occ=None, thresh_vir=None,
                            baseline_controls=None, matrix_controls=None, mp2_grid=None,
                            internal_rank_threshold=1e-6, merge_identical=True,
                            triples_laplace_points=4,
                            correlation_auxbasis=None, sequential_virtual=None,
                            scale_lis_by_target_count=False, matrix_kind='D',
                            baseline_kind='domain'):
    """Set up fragment LIS selection from a converged mean field and Boys domains.

    Pass ``DomainSelections`` as ``mp2_static``. The returned :class:`CCSDSelections`
    defers density construction until each fragment is solved. To reuse ranks,
    anchors and grids for finite differences, call :func:`materialize_static_selections`
    once at the reference geometry.

    Selection matrices
        ``matrix_kind='D'`` (default) uses MP2 amplitude densities and contracts
        the amplitudes with bare integrals for the energy. ``'W'`` uses
        energy-weighted matrices. Half the sum of their occupied and virtual
        traces gives the domain MP2 energy. D and W require different cutoff scales.

        ``'V'`` uses direct Coulomb Gram matrices without amplitudes, exchange
        or denominators. The occupied Gram has unit weight and the virtual
        Gram averages the two virtual legs. Cutoffs are in hartree squared.
        V supplies no MP2 energy and requires ``baseline_kind='global'``.

    Ranks and orbitals
        Keep eigenvalues whose absolute values exceed ``lno_thresh_occ`` and
        ``lno_thresh_vir`` in the corresponding orthonormal ED spaces.
        Each omitted cutoff inherits the domain preset (Normal uses 1e-5
        and 1e-6). The older ``thresh_occ`` and ``thresh_vir`` names also work. A zero
        cutoff retains the full space. The normalized Boys targets are
        always retained. ``scale_lis_by_target_count=True`` multiplies both
        thresholds by the fragment's original number of targets.

        D and W default to ``sequential_virtual=True``. V requires independent
        selection. Sequential selection chooses the occupied space first.
        Its projector acts on both amplitudes for D and on the
        amplitude and integral for W when forming the virtual matrix.
        The occupied matrix and full-ED MP2 energy stay unchanged. Gradients
        include the projector response at fixed rank.

    Baseline and quadrature
        ``baseline_kind='domain'`` combines strong-domain energies and weak
        pairs. ``'global'`` evaluates MP2 once in the entire active space.
        In that case D and W domain energies serve only as diagnostics.

        MP2 and the D/W matrices share the saved MP2 grid. To override it,
        pass ``mp2_grid=(roots, weights)`` independently of
        ``baseline_controls`` and ``matrix_controls``. Each LIS has a
        separate (T) grid fitted to triple-excitation denominators with
        ``triples_laplace_points`` points (default four).

    Density fitting
        Use the same ``correlation_auxbasis`` for selection and solution.
        ``None`` uses the SCF fit or inherits the driver's correlation fit
        inside a selection callback. To regenerate local factors instead of
        retaining them, set ``PYSCFAD_LNO_SHARED_LOCAL_DF_CACHE_MODE=direct``.
    """
    if matrix_kind not in ('D', 'W', 'V'):
        raise ValueError("matrix_kind must be 'D', 'W' or 'V'")
    _validate_baseline(baseline_kind, matrix_kind, baseline_controls)
    if sequential_virtual is None:
        sequential_virtual = matrix_kind != 'V'
    if not isinstance(sequential_virtual, bool):
        raise TypeError('sequential_virtual must be a bool')
    if sequential_virtual and matrix_kind not in ('W', 'D'):
        raise NotImplementedError('sequential_virtual supports W and D matrices only')
    if not isinstance(scale_lis_by_target_count, bool):
        raise TypeError('scale_lis_by_target_count must be a bool')
    correlation_auxbasis = selection_auxbasis(mf, correlation_auxbasis)
    validate_selection_basis(mf, mp2_static, correlation_auxbasis)
    identity = (None if correlation_auxbasis is None else
                basis_identity(mf, correlation_auxbasis))
    from .lis import LISSelections, _lno_cutoffs, _validate_thresholds
    thresh_occ, thresh_vir = _lno_cutoffs(
        mp2_static, lno_thresh_occ, lno_thresh_vir, thresh_occ, thresh_vir)
    _validate_thresholds(thresh_occ, thresh_vir, internal_rank_threshold)
    if mp2_grid is None:
        saved_grid = getattr(mp2_static, 'mp2_grid', None)
        grid_diagnostics = getattr(mp2_static, 'mp2_grid_diagnostics', None)
        if saved_grid is None:
            raise ValueError('domain selections have no saved MP2 grid. Rebuild selections')
    else:
        spectrum = numpy.asarray(jax.lax.stop_gradient(mf.mo_energy))
        saved_grid, grid_diagnostics = build_mp2_grid(
            spectrum[mp2_static.active_occ_indices], spectrum[mp2_static.active_vir_indices],
            grid=mp2_grid)
    baseline, matrix = _normalize_controls(baseline_controls, matrix_controls, saved_grid,
                                           matrix_kind)
    saved_grid = (baseline['laplace_roots'].copy(), baseline['laplace_weights'].copy())
    indices = tuple(range(len(_cc_groups(mp2_static))))
    physical = _cc_groups(mp2_static)
    selections = [None] * len(physical)
    frames, grids = [None] * len(physical), [None] * len(physical)
    lis = LISSelections(
        mp2_static, thresh_occ, thresh_vir, internal_rank_threshold,
        tuple(selections), tuple(frames), tuple(grids),
        sequential_virtual=sequential_virtual,
        scale_lis_by_target_count=scale_lis_by_target_count, matrix_kind=matrix_kind,
    )
    return CCSDSelections(
        lis, _scientific_identity(baseline, matrix),
        selection_options=dict(indices=tuple(indices),
                               triples_laplace_points=triples_laplace_points),
        correlation_basis_identity=identity,
        mp2_grid=saved_grid, mp2_grid_diagnostics=grid_diagnostics,
        baseline_kind=baseline_kind,
    )


def _mp2_aux_cutoff(static, requested):
    """Inherit a fixed ED cutoff. Explicit None and zero both disable compression."""
    saved = static.mp2_aux_svd_tol
    if requested is ...:
        return DEFAULT_MP2_NAF_TOL if saved is None else saved
    cutoff = normalize_tolerance(requested, name='mp2_aux_svd_tol') or 0.
    if saved is not None and cutoff != saved:
        raise ValueError('mp2_aux_svd_tol differs from the saved selection. '
                         'Rebuild the selection to change the auxiliary cutoff.')
    return cutoff


def materialize_static_selections(mf, static, *, baseline_controls=None, matrix_controls=None,
                                  mp2_aux_svd_tol=..., correlation_auxbasis=None,
                                  merge_identical=True):
    """Resolve reference ED/LIS labels, smooth anchors and quadratures for replay.

    Use a converged reference MF and the same controls and correlation fit
    as the subsequent energy or gradient calls. The selection records the ED
    auxiliary cutoff (default 1e-3, zero or None disables it). This builds
    the selection matrices and available fragment MP2 proxies without solving
    CCSD or (T). Displaced calculations rebuild the continuous orbitals from
    the reference labels. A completed selection is returned unchanged.
    """
    baseline, matrix = _validate_run(static, baseline_controls, matrix_controls)
    if any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(mf)):
        raise TypeError('DLNO CC selection materialization requires a concrete reference MF')
    correlation_auxbasis = selection_auxbasis(mf, correlation_auxbasis)
    validate_selection_basis(mf, static, correlation_auxbasis)
    if mp2_aux_svd_tol is ...:
        mp2_aux_svd_tol = getattr(mf, '_dlno_mp2_aux_svd_tol', ...)
    cutoff = _mp2_aux_cutoff(static, mp2_aux_svd_tol)
    domains = static.mp2_static
    if static.selection_options is None and not domains.ed_selection_pending:
        return static
    static = replace(static, mp2_aux_svd_tol=cutoff)
    state = domain_mp2._initialize(mf, domains, baseline, with_grad=False,
                                   mp2_aux_svd_tol=cutoff,
                                   **basis_kwargs(correlation_auxbasis))
    if static.selection_options is None:
        from .domain_orbitals import materialize_domain_selections
        domains = materialize_domain_selections(mf, domains, common=state['common'])
        return replace(static, lis_static=replace(static.lis_static, mp2_static=domains))

    options = static.selection_options
    energies = [None] * len(static.fragments)
    for group in build_domain_groups(domains, merge_identical=merge_identical):
        with _group_df_scope(state, static, group, with_grad=False) as shared:
            static, (_, host, _, frame) = _prepare_cc_group(
                state, static, group, baseline, with_grad=False)
            fragments = _group_cc_fragments(static, group)
            batch = _orbital_matrix_batch(
                static, fragments, frame, host, matrix, with_grad=False)
            for slot, (index, targets) in enumerate(fragments):
                forward = batch.forwards[slot] if batch is not None else None
                forward, _ = _fragment_matrix_forward(
                    state, static, frame, host, index, targets, matrix,
                    with_grad=False, forward=forward)
                if 'energy' in forward:
                    energies[index] = float(forward['energy'])
                chosen = _select_current_fragment(state, static, index, group, frame, forward)
                # Keep the selection settings available for the remaining fragments.
                static = replace(chosen, selection_options=options)
                del forward
            shared.finish()
        del batch, host, frame
    energies = tuple(energies) if all(energy is not None for energy in energies) else None
    return replace(static, selection_options=None, mp2_fragment_energies=energies)


def load_static_selections(checkpoint_dir, mol, *, domain_options=None,
                           selection_options=None):
    """Load saved Boys/domain/LIS choices without constructing new selections.

    Geometry, elements, charge, spin and basis must match the checkpoint.
    Pass requested domain settings (e.g. frozen, preset, thresholds, boys_grouping,
    lo_kwargs) and LIS settings (lno_thresh_occ, lno_thresh_vir, mp2_aux_svd_tol,
    internal_rank_threshold, triples_laplace_points) in the two mappings to
    validate them explicitly. Omitted options use the saved configuration.
    The calculation still validates SCF/DF/SGX, solver and implementation
    identity before restoring contributions, and rebuilds continuous response.
    """
    from ._ccsd_checkpoint import load_selections
    return load_selections(checkpoint_dir, mol, domain_options=domain_options,
                           selection_options=selection_options)


def _resume_boys_options(checkpoint_dir, mf, static):
    from ._ccsd_checkpoint import load_boys_reference
    coeff, exact = load_boys_reference(checkpoint_dir, mf, static.mp2_static,
                                       with_identity=True)
    # A restored SCF keeps the saved root without any optimizer. A caller
    # that explicitly reconverges SCF may need continuous Boys refinement
    # at that slightly different root with fixed discrete selections.
    return dict(stationary_boys=exact, boys_reference_coeff=coeff)


def _select_fragment_lis(mf, common, domains, index, group, frame, forward, *,
                         thresh_occ, thresh_vir, internal_rank_threshold,
                         triples_laplace_points, prepared_lis=None, with_grad=False):
    """Select labels and build the solver LIS, optionally retaining its VJP.

    Anchors and grids are frozen. Numerical orbitals and their response are
    returned in the call-local ``prepared_lis`` holder for solver reuse.
    """
    from .lis import LISSelections, build_fragment_lis_selection, build_fragment_lis
    matrices = {name: np.asarray(forward[name]) for name in ('occupied', 'virtual')}
    with resource_profile.section('dlno.lis.select_ranks', frag=index+1):
        selection = build_fragment_lis_selection(
            mf, domains, index, matrices=matrices,
            common=common, frame=frame, frame_fragment_index=group.representative_index,
            thresh_occ=thresh_occ, thresh_vir=thresh_vir,
            internal_rank_threshold=internal_rank_threshold)
    frames = grid = None
    from .smooth import select_frame
    selections = [None] * len(_cc_groups(domains))
    selections[index] = selection
    partial_lis = LISSelections(domains, thresh_occ, thresh_vir,
                               internal_rank_threshold, tuple(selections))
    chosen_frames = []

    def choose_frame(coeff, fock):
        anchor = select_frame(jax.lax.stop_gradient(coeff), jax.lax.stop_gradient(fock))
        chosen_frames.append(anchor)
        return anchor

    def build(current, data, blocks, coeff):
        current_frame = frame._replace(occupied_coeff=coeff[0], virtual_coeff=coeff[1])
        selected = build_fragment_lis(
            current, data, partial_lis, index, matrices=blocks, frame=current_frame,
            frame_fragment_index=group.representative_index, frame_selector=choose_frame)
        return _SolverLIS.from_lis(selected)

    with resource_profile.section('dlno.lis.build', frag=index+1):
        arguments = (mf, common, matrices, (frame.occupied_coeff, frame.virtual_coeff))
        if with_grad and prepared_lis is not None:
            selected, pullback = jax.vjp(build, *arguments)
            prepared_lis['pullback'] = pullback
        else:
            selected = build(*arguments)
        if prepared_lis is not None:
            prepared_lis['value'] = selected
        coefficients = (selected.active_occupied_coeff, selected.active_virtual_coeff)
        jax.block_until_ready(coefficients)
        if all(coeff.shape[1] for coeff in coefficients):
            frames = tuple(chosen_frames)
            # Only the quadrature fit uses eigenvalues. The solver keeps
            # both Fock blocks in the smoothly transported LIS basis.
            spectra = [
                numpy.linalg.eigvalsh(item.anchor.T @ numpy.asarray(common.fock) @ item.anchor)
                for item in frames
            ]
    if frames is not None:
        with resource_profile.section('dlno.lis.fit_grid', frag=index+1):
            grid = build_triples_grid(*spectra, points=triples_laplace_points)
    return selection, frames, grid


def _fragment_lis_cutoffs(static, index):
    lis = static.lis_static
    factor = (len(_cc_groups(static.mp2_static)[index])
              if getattr(lis, 'scale_lis_by_target_count', False) else 1)
    return factor * lis.thresh_occ, factor * lis.thresh_vir


def _select_current_fragment(state, static, index, group, frame, forward, *,
                             prepared_lis=None, with_grad=False):
    """Reuse the saved LIS or select it while this fragment's inputs are live."""
    if static.fragments[index] is not None:
        return static
    options = static.selection_options
    thresh_occ, thresh_vir = _fragment_lis_cutoffs(static, index)
    with resource_profile.section('dlno.cc.lis_selection', frag=index+1):
        selection, frames, grid = _select_fragment_lis(
            state['mf'], state['common'], static.mp2_static, index, group, frame, forward,
            thresh_occ=thresh_occ, thresh_vir=thresh_vir,
            internal_rank_threshold=static.lis_static.internal_rank_threshold,
            triples_laplace_points=options['triples_laplace_points'],
            prepared_lis=prepared_lis, with_grad=with_grad)
    fragments = list(static.fragments)
    fragments[index] = selection
    lis = replace(static.lis_static, fragments=tuple(fragments))
    all_frames, all_grids = list(lis.smooth_frames), list(lis.triples_grid)
    all_frames[index], all_grids[index] = frames, grid
    lis = replace(lis, smooth_frames=tuple(all_frames), triples_grid=tuple(all_grids))
    return replace(static, lis_static=lis, selection_options=None)


# Projected CCSD(T) solver for one physical fragment

@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _SolverLIS:
    """Differentiable solver inputs with fixed orbital labels.

    Each coefficient matrix has one row per molecular AO. The columns of
    ``mo_coeff`` are the occupied LIS followed by the virtual LIS.
    ``fragment_boys_coeff`` has one column per normalized target.
    ``frozen`` is static metadata in the JAX tree.
    """
    mo_coeff: object
    fragment_boys_coeff: object
    active_occupied_coeff: object
    active_virtual_coeff: object
    frozen: tuple

    @classmethod
    def from_lis(cls, lis):
        return cls(lis.mo_coeff, lis.fragment_boys_coeff, lis.active_occupied_coeff,
                   lis.active_virtual_coeff, tuple(int(i) for i in lis.frozen))

    def tree_flatten(self):
        return ((self.mo_coeff, self.fragment_boys_coeff,
                 self.active_occupied_coeff, self.active_virtual_coeff), self.frozen)

    @classmethod
    def tree_unflatten(cls, frozen, arrays):
        return cls(*arrays, frozen)


def _build_solver_lis(mf, common, static, fragment_index, matrices, frame, representative):
    from .lis import build_fragment_lis
    if not resource_profile.enabled():
        return build_fragment_lis(
            mf, common, static, fragment_index, matrices=matrices,
            frame=frame, frame_fragment_index=representative)

    # Differentiate only numerical outputs used by the solver. Frozen labels
    # come from the existing constructor and remain static pytree metadata.
    frame_metadata = frame._replace(occupied_coeff=None, virtual_coeff=None)

    def build(current, data, blocks, occupied, virtual):
        current_frame = frame_metadata._replace(occupied_coeff=occupied, virtual_coeff=virtual)
        lis = build_fragment_lis(
            current, data, static, fragment_index, matrices=blocks,
            frame=current_frame, frame_fragment_index=representative)
        return _SolverLIS.from_lis(lis)

    with resource_profile.section('dlno.lis.build', frag=fragment_index+1):
        lis = profile_response(
            'dlno.lis.pullback', build, mf, common, matrices,
            frame.occupied_coeff, frame.virtual_coeff, frag=fragment_index+1)
        jax.block_until_ready(lis)
    return lis


def _solve_fragment(mf, common, static, fragment_index, matrices, group, *,
                    verbose_imp, ccsd_t, triples_controls=None, with_grad=False,
                    vvvv_direct=False, frame=None, correlation_auxbasis=None,
                    df_compressor=None, prepared_lis=None):
    """Return projected LIS MP2, CCSD and (T) energies for one fragment.

    The projection ``C_target.T @ S @ C_occ`` has one row per normalized
    Boys target and one column per occupied LIS orbital. All three terms
    use this projection and the same LIS, including the MP2 subtraction.
    """
    representative = group.representative_index
    if frame is None:
        frame = build_boys_ed_frame(common, static.mp2_static, representative)
    lis = prepared_lis
    if lis is None:
        lis = _build_solver_lis(mf, common, static.lis_static, fragment_index,
                                matrices, frame, representative)
    if not lis.active_occupied_coeff.shape[1] or not lis.active_virtual_coeff.shape[1]:
        zero = np.zeros((), dtype=common.s1e.dtype)
        values = (zero, zero, zero)
        return (values, {}) if df_compressor is not None or ccsd_t else values
    fragment = static.mp2_static.fragments[representative]
    metadata = dict(
        fragment_index=int(fragment_index),
        extended_primary_domain=numpy.asarray(fragment.extended_atoms, dtype=numpy.int32),
        auxiliary_domain=numpy.asarray(fragment.pao_center_atoms, dtype=numpy.int32),
    )
    options = basis_kwargs(correlation_auxbasis)
    options['active_nocc'] = lis.active_occupied_coeff.shape[1]
    if df_compressor is not None:
        options['df_compressor'] = df_compressor
    from .smooth import noncanonical_mp2
    from .ccsd_t import make_solver
    options['mp2_solver'] = noncanonical_mp2
    if resource_profile.enabled():
        options['mp2_solver'] = lambda eris, projection: profile_response(
            'solver.mp2_reference_pullback', noncanonical_mp2, eris, projection,
            frag=fragment_index+1)
    if ccsd_t:
        options['triples_solver'] = make_solver(
            triples_controls, static.lis_static.triples_grid[fragment_index],
            with_grad=with_grad)
    result = _impurity_solve_core(
        mf, lis.mo_coeff, lis.fragment_boys_coeff, common.fock, common.s1e,
        frozen=lis.frozen, frag_prescreen=metadata, verbose_imp=verbose_imp,
        ccsd_t=ccsd_t, dcsd=False, profile_info=None,
        vvvv_direct=vvvv_direct, **options)
    # Without triples the CC solver returns energies alone.
    return (result, {}) if df_compressor is not None and not ccsd_t else result


# Shared ED preparation, fragment corrections and response

@contextmanager
def _group_df_scope(state, static, group, *, with_grad):
    from pyscfad.lno import _df_shared
    representative = static.mp2_static.fragments[group.representative_index]
    with _df_shared.reverse_scope(
            state['mf'], representative.extended_atoms, with_grad=with_grad,
            aux_atoms=representative.pao_center_atoms,
            **basis_kwargs(state.get('correlation_auxbasis'))) as shared:
        if state.get('common') is not None:
            configure_cache(shared)
        yield shared


def _run_group(state, static, group, baseline_controls, matrix_controls, *,
               with_grad, verbose_imp, ccsd_t, triples_controls=None,
               vvvv_direct=False, lis_aux_svd_tol=None):
    """Accumulate the domain's density-fitting (DF) response once.

    Each fragment contributes to the same local three-center integrals
    and auxiliary metric. Finish their coordinate derivative only after
    the final fragment has contributed its integral derivatives.
    """
    options = dict(with_grad=with_grad, verbose_imp=verbose_imp, ccsd_t=ccsd_t,
                   triples_controls=triples_controls, vvvv_direct=vvvv_direct)
    if lis_aux_svd_tol:
        options['lis_aux_svd_tol'] = lis_aux_svd_tol
    if not hasattr(state['mf'], 'mol'):
        return _run_group_responses(state, static, group, baseline_controls,
                                    matrix_controls, **options)
    with _group_df_scope(state, static, group, with_grad=with_grad) as shared:
        records = _run_group_responses(state, static, group, baseline_controls,
                                       matrix_controls, **options)
        with resource_profile.section('dlno.cc.shared_df_integral_pullback',
                                      domain_representative=group.representative_index+1):
            coords = shared.finish()
            if with_grad:
                state['mf_bar'].mol.coords = state['mf_bar'].mol.coords + np.asarray(coords)
                jax.block_until_ready(state['mf_bar'].mol.coords)
        lib.logger.info(state['mf'], 'Shared local DF reverse: %s', shared.receipt)
    return records


def _prepare_cc_group(state, static, group, baseline_controls, *, with_grad):
    """Propagate any newly resolved ED labels to the group's LIS selections."""
    with resource_profile.section('dlno.cc.prepare'):
        prepared = domain_mp2._prepare(
            state, static.mp2_static, group, baseline_controls, with_grad, return_frame=True)
    domains = state.pop('_prepared_domain_static', static.mp2_static)
    if domains is not static.mp2_static:
        static = replace(static, lis_static=replace(static.lis_static, mp2_static=domains))
    return static, prepared


def _orbital_matrix_batch(static, fragments, frame, host, matrix_controls, *, with_grad):
    """Batch independent W matrices for single targets sharing an atom domain."""
    lis = getattr(static, 'lis_static', None)
    if (getattr(static.mp2_static, 'boys_grouping', None) != 'atom_singleton'
            or getattr(lis, 'sequential_virtual', False) or not fragments):
        return None
    if with_grad:
        from pyscfad.lno._df_shared import accumulate_in_basis
        accumulate_in_basis(numpy.concatenate((numpy.asarray(frame.occupied_coeff),
                                               numpy.asarray(frame.virtual_coeff)), axis=1))
    if getattr(lis, 'matrix_kind', 'W') == 'W':
        with resource_profile.section('dlno.cc.orbital_matrix_forward'):
            return lis_densities.solve_orbital_matrices(host, fragments, matrix_controls)
    return None


def _fragment_matrix_forward(state, static, frame, host, index, targets, matrix_controls, *,
                             with_grad, forward):
    """Build the two square ED blocks, optionally reusing a batched result.

    In sequential selection, the rotation maps retained occupied coordinates
    into the ED occupied basis. Save its pullback for the dependence of the
    virtual block on the occupied subspace.
    """
    lis = getattr(static, 'lis_static', None)
    sequential = getattr(lis, 'sequential_virtual', False)
    matrix_kind = getattr(lis, 'matrix_kind', 'W')
    with resource_profile.section('dlno.cc.matrix_forward', frag=index+1):
        if forward is None:
            solver = (lis_densities.begin_sequential_matrices if sequential
                      else lis_densities.solve_matrices)
            forward = solver(host, {'fragment_id': index, 'target_indices': targets},
                             matrix_controls, matrix_kind=matrix_kind)
    rotation_tape = None
    if sequential:
        from .lis import occupied_selection_rotation
        with resource_profile.section('dlno.cc.sequential_virtual', frag=index+1):
            rotation = occupied_selection_rotation(
                state['mf'], static.mp2_static, index, frame, forward['occupied'],
                common=state['common'], threshold=_fragment_lis_cutoffs(static, index)[0],
                selection=static.fragments[index], with_grad=with_grad)
            if with_grad:
                rotation, rotation_tape = rotation
            forward['virtual'] = lis_densities.finish_sequential_virtual(forward, rotation)
    return forward, rotation_tape


def _fragment_correction(state, static, group, index, frame, matrices, frame_coeff,
                         prepared_lis, *, with_grad, verbose_imp, ccsd_t,
                         triples_controls, vvvv_direct, lis_aux_svd_tol):
    """Evaluate the projected CCSD(T) minus MP2 energy and its derivatives.

    For a newly selected LIS, return a separate derivative with respect
    to its orbitals. For saved selections, rebuild orbitals inside the
    differentiated function so their response is already included.
    """
    compressor = make_compressor(lis_aux_svd_tol) if lis_aux_svd_tol else None

    def correction(mf, common, blocks, coeff, lis):
        current = frame._replace(occupied_coeff=coeff[0], virtual_coeff=coeff[1])
        result = _solve_fragment(
            mf, common, static, index, blocks, group, frame=current, prepared_lis=lis,
            with_grad=with_grad, verbose_imp=verbose_imp, ccsd_t=ccsd_t,
            triples_controls=triples_controls, vvvv_direct=vvvv_direct,
            df_compressor=compressor, **basis_kwargs(state.get('correlation_auxbasis')))
        values, diagnostics = result if compressor is not None or ccsd_t else (result, {})
        emp2, ecc, et = values
        return ecc + et - emp2, (values, diagnostics)

    args = (state['mf'], state['common'], matrices, frame_coeff, prepared_lis)
    if with_grad:
        with resource_profile.section('dlno.cc.correction_forward', frag=index+1):
            energy, pullback, auxiliary = jax.vjp(correction, *args, has_aux=True)
            jax.block_until_ready((energy, auxiliary))
        _clear_jax_caches('before_correction_pullback', energy, auxiliary, frag=index+1)
        with resource_profile.section('dlno.cc.correction_pullback', frag=index+1):
            bars = pullback(np.ones_like(energy))
            jax.block_until_ready(bars)
    else:
        energy, auxiliary = correction(*args)
        bars = None
    if compressor is not None:
        auxiliary[1]['auxiliary_compression'] = dict(compressor.diagnostics)
    return energy, auxiliary, bars


def _fragment_components(index, static, forward, auxiliary, direct_norm, ccsd_t):
    """Store scalar energies and host diagnostics without retaining solver arrays."""

    def host_value(value):
        value = numpy.asarray(value)
        return value.item() if value.ndim == 0 else value.tolist()

    values, diagnostics = auxiliary
    diagnostics = jax.tree_util.tree_map(host_value, diagnostics)
    cc = diagnostics.pop('ccsd', None)
    compression = diagnostics.pop('auxiliary_compression', None)
    density = {k: v for k, v in forward['diagnostics'].items()
               if k not in ('occupied_standard_error', 'virtual_standard_error')}
    return FragmentComponents(
        index, *(float(value) for value in values),
        float(forward['energy']) if 'energy' in forward else None,
        *_fragment_dimensions(static, index), direct_host_bar_norm=direct_norm,
        matrix_diagnostics=density, triples_method='deterministic' if ccsd_t else 'none',
        triples_timings={
            k: v for k, v in diagnostics.items() if k.endswith('_seconds')
        } or None,
        triples_diagnostics=diagnostics or None, ccsd_diagnostics=cc,
        auxiliary_compression=compression)


def _run_group_responses(state, static, group, baseline_controls, matrix_controls, *,
                         with_grad, verbose_imp, ccsd_t, triples_controls=None,
                         vvvv_direct=False, lis_aux_svd_tol=None):
    """Evaluate all physical fragments sharing one ordered ED frame.

    The group supplies occupied and virtual AO coefficients, the two Fock
    blocks and the DF factors ``B[P, i, a]`` (auxiliary, occupied, virtual).
    Each fragment selects an LIS and projects the correlation energy onto
    its own Boys targets. Only a domain baseline adds the ED MP2 energy.

    A bar denotes the derivative of the energy with respect to an array.
    Accumulate the direct mean-field and common-data derivatives in
    ``state``. Sum the derivatives of the solver inputs and the frame
    coefficients separately, then apply the shared preparation pullback
    once. Fragment solver arrays can be released before the next solve.
    """
    from pyscfad.lno._df_shared import release_consumed_inputs
    sequential = getattr(getattr(static, "lis_static", None), "sequential_virtual", False)
    matrix_kind = getattr(getattr(static, 'lis_static', None), 'matrix_kind', 'W')
    if sequential and matrix_kind not in ('W', 'D'):
        raise NotImplementedError('sequential_virtual supports W and D matrices only')
    if sequential and matrix_controls.get('mode', 'deterministic') != 'deterministic':
        raise NotImplementedError('sequential_virtual requires deterministic matrix controls')
    static, (inputs, host, prepare_pullback, frame) = _prepare_cc_group(
        state, static, group, baseline_controls, with_grad=with_grad)
    frame_coeff = (frame.occupied_coeff, frame.virtual_coeff)
    frame_bars = tuple(np.zeros_like(coeff) for coeff in frame_coeff) if with_grad else None
    input_bars = None
    records = []
    fragments = _group_cc_fragments(static, group)
    orbital_batch = _orbital_matrix_batch(static, fragments, frame, host, matrix_controls,
                                          with_grad=with_grad)
    orbital_bars = []

    # slot indexes the batch, index identifies the physical fragment,
    # and targets are occupied columns in this group's ED frame.
    for slot, (index, targets) in enumerate(fragments):
        forward = orbital_batch.forwards[slot] if orbital_batch is not None else None
        forward, rotation_tape = _fragment_matrix_forward(
            state, static, frame, host, index, targets, matrix_controls,
            with_grad=with_grad, forward=forward)
        domain_baseline = getattr(static, 'baseline_kind', 'domain') == 'domain'
        if domain_baseline:
            state['energy'] = state['energy'] + forward['energy']
            state['baseline_energy'] = (
                state.get('baseline_energy', 0.) + float(forward['energy']))

        matrices = {name: np.asarray(forward[name]) for name in ('occupied', 'virtual')}
        prepared_lis = {}
        fragment_static = _select_current_fragment(
            state, static, index, group, frame, forward,
            prepared_lis=prepared_lis, with_grad=with_grad)
        _clear_jax_caches('before_correction', matrices, frame_coeff, frag=index+1)

        energy, auxiliary, correction_bars = _fragment_correction(
            state, fragment_static, group, index, frame, matrices, frame_coeff,
            prepared_lis.get('value'), with_grad=with_grad, verbose_imp=verbose_imp,
            ccsd_t=ccsd_t, triples_controls=triples_controls, vvvv_direct=vvvv_direct,
            lis_aux_svd_tol=lis_aux_svd_tol)
        if with_grad:
            direct_bars, lis_bar = correction_bars[:4], correction_bars[4]
            if lis_bar is not None:
                # Add the orbital response to the explicit dependence on
                # the mean field, common data, density blocks and ED frame.
                with resource_profile.section('dlno.lis.pullback', frag=index+1):
                    lis_bars = prepared_lis['pullback'](lis_bar)
                    direct_bars = jax.tree.map(lambda a, b: a + b, direct_bars, lis_bars)
                    jax.block_until_ready(direct_bars)
                del lis_bars
            mf_bar, common_bar, matrix_bars, coeff_bars = direct_bars
            del direct_bars, lis_bar
            prepared_lis.clear()
            frame_bars = tuple(left + right for left, right in zip(frame_bars, coeff_bars))
            jax.block_until_ready((mf_bar, common_bar, matrix_bars, frame_bars))

            # Defer the shared frame derivative until all fragments are done.
            direct_norm = _bar_norm(mf_bar, common_bar)
            scf_response._add_bars(state, mf_bar, common_bar)

            # Free the CC derivatives before allocating the ED factor derivatives.
            del correction_bars, mf_bar, common_bar, coeff_bars
            _clear_jax_caches('before_matrix_pullback', state['mf_bar'],
                              state['common_bar'], frame_bars, matrix_bars,
                              frag=index+1)
            if orbital_batch is not None:
                # All W blocks in the batch share one density pullback.
                orbital_bars.append({
                    name: numpy.asarray(value) for name, value in matrix_bars.items()
                })
                del matrix_bars
            else:
                with resource_profile.section('dlno.cc.matrix_pullback', frag=index+1):
                    # A global baseline supplies its own MP2 derivative.
                    # In both modes the LIS depends on the density blocks.
                    selection_bars = []
                    if sequential:
                        # The virtual block depends on the selected occupied
                        # rotation. Feed its occupied-block derivative back
                        # to the density solver. Accumulate the common-data
                        # and occupied-frame derivatives separately.
                        def rotation_pullback(bar):
                            block_bar, common_bar, coeff_bar = rotation_tape(np.asarray(bar))
                            jax.block_until_ready((block_bar, common_bar, coeff_bar))
                            selection_bars.append((common_bar, coeff_bar))
                            return numpy.asarray(block_bar)

                        bars = lis_densities.pullback_sequential_matrices(
                            host, forward, energy_bar=float(domain_baseline),
                            occupied_bar=matrix_bars['occupied'],
                            virtual_bar=matrix_bars['virtual'],
                            rotation_pullback=rotation_pullback)
                        common_bar, coeff_bar = selection_bars.pop()
                        state['common_bar'] = jax.tree.map(
                            scf_response.add_cotangent, state['common_bar'], common_bar)
                        frame_bars = (frame_bars[0] + coeff_bar, frame_bars[1])
                        del rotation_tape, rotation_pullback, common_bar, coeff_bar
                    else:
                        bars = lis_densities.pullback_matrices(
                            host, forward, energy_bar=float(domain_baseline),
                            occupied_bar=matrix_bars['occupied'],
                            virtual_bar=matrix_bars['virtual'])
                validate_input_cotangents(bars, inputs)
                if input_bars is None:
                    # Reuse the first writable B derivative as the accumulator.
                    # Diagnostic wrappers can supply read-only arrays.
                    input_bars = {
                        name: value if value.flags.writeable else value.copy()
                        for name, value in bars.items()
                    }
                else:
                    for name in inputs:
                        input_bars[name] += bars[name]
                del matrix_bars, bars
        else:
            direct_norm = None

        state['energy'] = state['energy'] + energy
        jax.block_until_ready((state['energy'], state['mf_bar'], state['common_bar']))
        records.append(_fragment_components(
            index, fragment_static, forward, auxiliary, direct_norm, ccsd_t))
        del forward, matrices, energy, auxiliary, fragment_static
        del prepared_lis
        release_consumed_inputs(forward_only=not with_grad)
        gc.collect()

    if orbital_batch is not None and with_grad:
        with resource_profile.section('dlno.cc.orbital_matrix_pullback'):
            input_bars = lis_densities.pullback_orbital_matrices(
                host, orbital_batch, orbital_bars,
                **({'energy_bar': 0.}
                   if getattr(static, 'baseline_kind', 'domain') == 'global' else {}))
        orbital_bars.clear()
    del orbital_batch

    if input_bars is not None:
        with resource_profile.section('dlno.cc.input_pullback'):
            # The ED coefficients affect both the DF/Fock inputs and the LIS.
            # Combine both paths before differentiating the ED orbitals.
            combined_pullback = lambda bars: prepare_pullback((bars, frame_bars))
            scf_response._add_bars(
                state, *apply_input_pullback(combined_pullback, inputs, input_bars))
            del input_bars
            jax.block_until_ready((state['mf_bar'], state['common_bar']))
        release_consumed_inputs()
    return records


# MP2 baseline and serial or distributed execution

def _run_weak(state, static, *, with_grad, pairs=None):
    """Accumulate the weak pairs assigned to this process once."""
    if getattr(static, 'baseline_kind', 'domain') == 'global':
        return
    pairs = state['weak_pairs'] if pairs is None else pairs
    if not pairs:
        return
    if with_grad:
        energy, bars = domain_mp2._weak_energy_and_grad(state, static.mp2_static, pairs)
        scf_response._add_bars(state, *bars)
    else:
        energy = weak_pair_energy_sum(
            state['mf'], state['common'], static.mp2_static, pairs=pairs)
    state['energy'] = state['energy'] + energy
    state['baseline_energy'] = state.get('baseline_energy', 0.) + float(energy)
    state['weak_energy'] = state.get('weak_energy', 0.) + float(energy)


def _run_baseline(state, static, baseline, *, with_grad):
    """Evaluate the part of the baseline that is independent of local groups.

    This is the entire MP2 energy in global mode. For a domain baseline,
    each group supplies its strong terms during LIS density construction.
    """
    if getattr(static, 'baseline_kind', 'domain') == 'global':
        # Screening fixed the pair graph. Its cached energy and response
        # are excluded from the global-baseline functional.
        state.pop('_prepared_weak', None)
        state.pop('_prepared_weak_energy', None)
        domain_mp2.accumulate_global_mp2(state, static, baseline, with_grad=with_grad)
    else:
        _run_weak(state, static, with_grad=with_grad)


def _run_serial(state, static, baseline, matrix, *, with_grad, include_hf,
                merge_identical, verbose_imp, ccsd_t, return_components,
                triples_controls=None, checkpoint_dir=None, resume=False,
                vvvv_direct=False, lis_aux_svd_tol=None):
    """Checkpoint the independent baseline and each completed domain group."""
    from ._ccsd_checkpoint import open_checkpoint, restore_progress, save_progress
    groups = build_domain_groups(static.mp2_static, merge_identical=merge_identical)
    options = dict(with_grad=with_grad, include_hf=include_hf, ccsd_t=ccsd_t,
                   triples_controls=triples_controls, vvvv_direct=vvvv_direct,
                   merge_identical=merge_identical)
    solver_options = {}
    if lis_aux_svd_tol:
        solver_options['lis_aux_svd_tol'] = lis_aux_svd_tol
    options.update(solver_options)
    checkpoint = open_checkpoint(state, static, groups, checkpoint_dir=checkpoint_dir,
                                 resume=resume, options=options)
    try:
        # The saved weak_done flag also covers a completed global baseline.
        start, weak_done, records = restore_progress(checkpoint, state, with_grad=with_grad)
        if weak_done:
            state.pop('_prepared_weak', None)
        if not 0 <= start <= len(groups):
            raise ValueError('CC checkpoint progress is outside the saved group worklist')
        if not weak_done:
            _run_baseline(state, static, baseline, with_grad=with_grad)
            save_progress(checkpoint, state, records, start, True, with_grad=with_grad)
        for position in range(start, len(groups)):
            group = groups[position]
            records.extend(_run_group(
                state, static, group, baseline, matrix, with_grad=with_grad,
                verbose_imp=verbose_imp, ccsd_t=ccsd_t,
                triples_controls=triples_controls, vvvv_direct=vvvv_direct,
                **solver_options))
            _clear_jax_caches('after_group', state['energy'], state['mf_bar'],
                              state['common_bar'], frag=group.representative_index+1)
            save_progress(checkpoint, state, records, position + 1, True, with_grad=with_grad)
            gc.collect()
        from pyscfad.tools._response_checkpoint import scope
        with scope(checkpoint):
            return _finish(state, static, records, with_grad=with_grad, include_hf=include_hf,
                           return_components=return_components)
    finally:
        if checkpoint is not None:
            checkpoint.close()


def _finish(state, static, records, *, with_grad, include_hf, return_components):
    components = CCSDComponents(
        state.get('baseline_energy', 0.), state.get('weak_energy', 0.),
        tuple(sorted(records, key=lambda item: item.fragment_index)),
        static.lis_static.matrix_kind, baseline_standard_error=0.,
        baseline_kind=getattr(static, 'baseline_kind', 'domain'),
    )
    result = scf_response._finish(state, with_grad=with_grad, include_hf=include_hf)
    if not with_grad and include_hf:
        result = result + state['mf'].e_tot
    if return_components:
        return (*result, components) if with_grad else (result, components)
    return result


def _run(initializer, worker_initializer, comm, *, checkpoint_dir, resume,
         parallel_scf_jk=True, scf_worker_initializer=None, **options):
    if comm is not None and comm.Get_size() > 1:
        from ._mpi import _run_cc_mpi

        def check_options():
            if checkpoint_dir is not None or resume:
                raise NotImplementedError(
                    'CC progress checkpoints currently require serial execution')

        domain_mp2._root_call(
            comm, comm.Get_rank(), check_options, 'CC checkpoint option validation')
        return _run_cc_mpi(initializer, worker_initializer, comm,
                           parallel_scf_jk=parallel_scf_jk,
                           scf_worker_initializer=scf_worker_initializer, **options)
    if not isinstance(options.get('vvvv_direct', False), bool):
        raise TypeError('vvvv_direct must be a bool')
    state, static, baseline, matrix = initializer()
    _clear_jax_caches('initialization', state.get('mf'), state.get('common'))
    options['triples_controls'] = state.pop('cc_triples_controls')
    options.update(state.pop('cc_solver_options', {}))
    return _run_serial(state, static, baseline, matrix,
                       checkpoint_dir=checkpoint_dir, resume=resume, **options)


# Public energy and gradient drivers

@memory_calculation
def kernel(mf, static=None, *, baseline_controls=None, matrix_controls=None, mp2_grid=None,
           ccsd_t=False, triples_controls=None, verbose_imp=0, include_hf=False,
           return_components=False, merge_identical=True, comm=None,
           checkpoint_dir=None, resume=False, parallel_scf_jk=True, vvvv_direct=False,
           cc_solver='deterministic', correlation_auxbasis=None,
           lis_aux_svd_tol=None, mp2_aux_svd_tol=...):
    """Return the DLNO-CCSD correlation energy in hartree.

    Supply a converged mean field ``mf`` and the ``static`` selections from
    :func:`build_static_selections`. Set ``ccsd_t=True`` to add (T) and
    ``include_hf=True`` for the total energy. With ``return_components=True``
    the result is ``(energy, CCSDComponents)``. The components always describe
    the correlation energy. Use :func:`value_and_grad` for derivatives.

    The saved selections determine the MP2 baseline and the LIS matrices.
    Use the same ``baseline_controls``, ``matrix_controls`` and
    ``correlation_auxbasis`` as for selection. The reference and Fock matrix
    retain the SCF fit. An explicit ``mp2_grid=(roots, weights)`` must match
    the saved grid. Each fragment uses its own (T) quadrature.

    Density fitting (DF) uses independent auxiliary compression in the ED
    and the LIS. For either threshold, ``None`` or zero disables compression.

    * ``mp2_aux_svd_tol`` compresses occupied-virtual DF factors for domain
      MP2 and D/W/V selection. Omit it to use the saved cutoff, or 1e-3 for
      a new plan. Global MP2 uses uncompressed factors.
    * ``lis_aux_svd_tol=None`` leaves LIS factors uncompressed by default.
      A positive cutoff retains singular values with ``s**2 > tol``.
      Each fragment reports the result in ``auxiliary_compression``.

    The default RCCSD solver runs on the CPU. Set ``pyscfad_dfccsd_native=False``
    for the JAX reference implementation. Both paths cache the virtual ladder
    if it fits in 60% of the remaining memory. With ``vvvv_direct=True``
    they instead contract resident DF factors in blocks. The native path
    stores the cache in PySCF's packed layout for the duration of each solve.

    The symmetric half-Laplace (T) solver shares the connected numerator
    and its adjoint at each grid point. Set ``workspace_gib`` in
    ``triples_controls`` to limit triples work buffers.

    For a serial restart, set ``checkpoint_dir`` on the initial run and add
    ``resume=True`` on continuation. The driver can restore ``static`` if omitted.
    With multiple MPI ranks, provide a matching mean-field object on every
    rank. Each rank owns complete domain groups and their LIS selections.
    ``parallel_scf_jk=True`` also distributes the shared DF J/K build.
    """
    if resume and (comm is None or comm.Get_size() == 1):
        from ._ccsd_checkpoint import prepare_resume
        resume = prepare_resume(checkpoint_dir, resume)
        if resume and static is None:
            static = load_static_selections(checkpoint_dir, mf.mol)

    def initialize():
        solver_options = _cc_solver_options(cc_solver, lis_aux_svd_tol)
        triples = normalize_triples_controls(triples_controls, ccsd_t=ccsd_t)
        selected = static
        if resume and checkpoint_dir is not None:
            from ._ccsd_checkpoint import resume_selections
            selected = resume_selections(checkpoint_dir, selected)
        baseline, matrix = _validate_run(selected, baseline_controls, matrix_controls, mp2_grid)
        if any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(mf)):
            raise TypeError('DLNO CC kernel is forward-only. Use value_and_grad')
        validate_selection_basis(mf, selected, correlation_auxbasis)
        cutoff = _mp2_aux_cutoff(selected, mp2_aux_svd_tol)
        boys_options = _resume_boys_options(checkpoint_dir, mf, selected) if resume else {}
        state = domain_mp2._initialize(mf, selected.mp2_static, baseline, with_grad=False,
                                       mp2_aux_svd_tol=cutoff,
                                       **boys_options,
                                       **basis_kwargs(correlation_auxbasis))
        state['cc_triples_controls'] = triples
        if solver_options:
            state['cc_solver_options'] = solver_options
        return state, selected, baseline, matrix

    def initialize_worker(canonical):
        if mf is None:
            raise ValueError('CC MPI kernel requires a matching MF skeleton on every rank')
        for name, value in canonical.items():
            setattr(mf, name, np.asarray(value))
        mf.converged = True
        return mf

    return _run(initialize, initialize_worker, comm, with_grad=False, include_hf=include_hf,
                merge_identical=merge_identical, verbose_imp=verbose_imp,
                ccsd_t=ccsd_t, return_components=return_components,
                vvvv_direct=vvvv_direct,
                checkpoint_dir=checkpoint_dir, resume=resume,
                parallel_scf_jk=parallel_scf_jk, scf_worker_initializer=lambda: mf)


@memory_calculation
def value_and_grad(mol, build_mf, static=None, *, baseline_controls=None, matrix_controls=None,
                   mp2_grid=None, ccsd_t=False, triples_controls=None,
                   verbose_imp=0, include_hf=False,
                   return_components=False, merge_identical=True, comm=None, build_static=None,
                   checkpoint_dir=None, resume=False,
                   parallel_scf_jk=True, vvvv_direct=False,
                   cc_solver='deterministic', correlation_auxbasis=None,
                   lis_aux_svd_tol=None, mp2_aux_svd_tol=...):
    """Return ``(energy, mol_bar)`` with the gradient in ``mol_bar.coords``.

    Energies are in hartree and coordinate gradients in hartree/bohr.
    Forces have the opposite sign. Set ``include_hf=True`` to include the
    reference energy and gradient. With ``return_components=True`` the result
    is ``(energy, mol_bar, CCSDComponents)``.

    Build ``mol`` with only nuclear coordinates traced. ``build_mf(mol)``
    must return a converged mean field. Pass either saved ``static`` selections
    or a ``build_static(mf)`` callback. The callback receives a detached copy
    of the SCF reference and inherits ``correlation_auxbasis`` and any explicit
    ``mp2_aux_svd_tol`` for materialization. The original
    SCF density fit stays unchanged. A serial restart can load saved
    selections when both arguments are omitted.

    As in :func:`kernel`, set ``ccsd_t=True`` to include triples. The solver,
    grid, basis and memory controls have the same meanings in both drivers.
    Gradients include the domain, LIS and fragment projector responses
    at fixed selection ranks. If auxiliary compression is active, its
    retained subspace also responds at fixed rank. The MP2 and density
    derivatives share one ED pullback. All fragments contribute to one
    final common-data and implicit SCF response.

    With multiple MPI ranks, each worker's ``build_mf`` must accept
    ``mo_coeff_init``, ``mo_energy_init``, ``mo_occ_init`` and ``e_tot_init``.
    It must adopt these values without running SCF again. Any out-of-core
    three-center integral file must be accessible on every rank.
    ``parallel_scf_jk=True`` distributes DF J/K work during SCF, common
    preparation and their coordinate pullbacks. Set it to ``False`` to
    keep SCF and the shared response on the root rank.

    The SCF pullback must reach the original DF integral calculation.
    See ``README_SERIAL_DF_SCF.md`` for the use of prebuilt factors.
    """
    if resume and (comm is None or comm.Get_size() == 1):
        from ._ccsd_checkpoint import load_mp2_aux_cutoff, prepare_resume
        resume = prepare_resume(checkpoint_dir, resume)
        if resume and static is None and build_static is None:
            static = load_static_selections(checkpoint_dir, mol)
        elif resume and build_static is not None and mp2_aux_svd_tol is ...:
            mp2_aux_svd_tol = load_mp2_aux_cutoff(checkpoint_dir)

    def initialize():
        solver_options = _cc_solver_options(cc_solver, lis_aux_svd_tol)
        triples = normalize_triples_controls(triples_controls, ccsd_t=ccsd_t)
        scf_response._coordinate_only(mol)
        if build_static is not None:
            if static is not None:
                raise ValueError('supply either static or build_static, not both')
            if not callable(build_static):
                raise TypeError('build_static must be callable')
        else:
            _validate_run(static, baseline_controls, matrix_controls, mp2_grid)
        mf, scf_pullback = scf_response.initialize_scf(
            mol, build_mf, comm, parallel_scf_jk, sync_profile=True)
        selected = static
        scf_data = getattr(scf_pullback, 'scf_data', None)
        scf_data_pullback = prepared_domain = None
        if build_static is not None:
            (selected, scf_data, scf_data_pullback,
             prepared_domain) = domain_mp2._select_domain_reference(
                 mf, build_static, reuse_weak=not resume, scf_data=scf_data,
                 mp2_aux_svd_tol=mp2_aux_svd_tol,
                 **basis_kwargs(correlation_auxbasis))
        if resume and checkpoint_dir is not None:
            from ._ccsd_checkpoint import resume_selections
            selected = resume_selections(checkpoint_dir, selected)
            # Rebuild against the saved Boys anchors and quadratures. Never
            # apply stored cotangents to a newly selected orbital frame.
            prepared_domain = None
        validate_selection_basis(mf, selected, correlation_auxbasis)
        baseline, matrix = _validate_run(selected, baseline_controls, matrix_controls, mp2_grid)
        cutoff = _mp2_aux_cutoff(selected, mp2_aux_svd_tol)
        boys_options = _resume_boys_options(checkpoint_dir, mf, selected) if resume else {}
        state = domain_mp2._initialize(mf, selected.mp2_static, baseline, with_grad=True,
                                       mp2_aux_svd_tol=cutoff,
                                       scf_pullback=scf_pullback, scf_data=scf_data,
                                       scf_data_pullback=scf_data_pullback,
                                       prepared_domain=prepared_domain,
                                       **boys_options,
                                       **basis_kwargs(correlation_auxbasis))
        state['cc_triples_controls'] = triples
        if solver_options:
            state['cc_solver_options'] = solver_options
        return state, selected, baseline, matrix

    def initialize_worker(canonical):
        scf_response._coordinate_only(mol)
        return build_mf(mol, **{name + '_init': value for name, value in canonical.items()})

    def initialize_scf_worker():
        return initialize_worker(scf_response.worker_reference(mol))

    return _run(initialize, initialize_worker, comm, with_grad=True, include_hf=include_hf,
                merge_identical=merge_identical, verbose_imp=verbose_imp,
                ccsd_t=ccsd_t, return_components=return_components,
                vvvv_direct=vvvv_direct,
                checkpoint_dir=checkpoint_dir, resume=resume,
                parallel_scf_jk=parallel_scf_jk,
                scf_worker_initializer=initialize_scf_worker)
