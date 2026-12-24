"""Physical Boys-fragment CCSD(T) corrections with shared MP2 energy/response.

Discrete domains and LIS ranks are fixed. D, W or V chooses each LIS in its
STC frame. The solver uses normalized domain projections of the original
physical Boys targets.
"""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import gc
import os

import jax
import numpy
from pyscfad.tools import resource_profile
from pyscfad import numpy as np
from pyscfad.lno.ccsd import _impurity_solve_core

from . import backend, driver, _stc_precision
from ._profile import response as profile_response
from ._memory import memory_calculation
from ._cleanup import release_memory as _release_memory
from ._selection import (
    _cc_groups,
    build_domain_groups,
    physical_fragments_in_group as _group_cc_fragments,
)
from ._df_basis import (basis_kwargs, basis_identity, selection_auxbasis,
                        validate_selection_basis)
from .adjoint import apply_input_pullback
from .controls import (normalize_matrix_controls, normalize_triples_controls,
                       DEFAULT_TRIPLES_TRACE_EXPONENT)
from .domain import build_boys_ed_frame
from .protocol import validate_input_cotangents


CC_SELECTIONS_SCHEMA_VERSION = 19


def _clear_jax_caches(stage, *live_results, **metadata):
    """Optionally trade recompilation for lower residency between eager stages.

    Saved VJP residuals remain live: only JAX's compilation caches are cleared.
    This does not impose a hard memory limit or change the selected spaces.
    """
    if os.environ.get('PYSCFAD_STC_CLEAR_JAX_CACHES', '0').lower() not in (
            '1', 'true', 'yes', 'on'):
        return
    _release_memory(stage, *live_results, clear_caches=True,
                    profile_prefix='stc.cc', **metadata)


@dataclass(frozen=True)
class CCSDSelections:
    """Fixed LIS choices and the scientific settings used to select them."""
    lis_static: object
    controls_identity: tuple
    schema_version: int = CC_SELECTIONS_SCHEMA_VERSION
    mp2_fragment_energies: tuple | None = None
    selection_options: dict | None = None
    correlation_basis_identity: str | None = None
    mp2_grid: tuple | None = None
    mp2_grid_diagnostics: dict | None = None
    baseline_kind: str = 'domain'

    @property
    def mp2_static(self):
        return self.lis_static.mp2_static

    @property
    def fragments(self):
        return self.lis_static.fragments


@dataclass(frozen=True)
class FragmentComponents:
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
    """Correlation accounting with a domain or global MP2 baseline."""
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
        """Energy SE for independently sampled LIS triples, excluding D error."""
        return sum(f.triples_standard_error**2 for f in self.fragments)**.5

    @property
    def stc_standard_error(self):
        """Empirical SE of independent final projected replica means, or None."""
        statistics = [(f.ccsd_diagnostics or {}).get('precision') for f in self.fragments]
        if not statistics or any(item is None for item in statistics):
            return None
        return sum(item['standard_error']**2 for item in statistics)**.5

    @property
    def stc_target_standard_error(self):
        """Requested SE over selected physical fragments, in Hartree, or None."""
        statistics = [(f.ccsd_diagnostics or {}).get('precision') for f in self.fragments]
        if not statistics or any(item is None for item in statistics):
            return None
        return sum(item['fragment_target_standard_error']**2 for item in statistics)**.5

    @property
    def stc_target_met(self):
        """Whether the empirical global SE meets its target; no bias guarantee."""
        error, target = self.stc_standard_error, self.stc_target_standard_error
        return None if error is None else error <= target


def _cc_solver_options(cc_solver, stc_cc_controls, lis_aux_svd_tol=None):
    """Validate the optional backend without importing external STC packages."""
    from ._aux_compress import normalize_tolerance
    tolerance = normalize_tolerance(lis_aux_svd_tol)
    options = {} if tolerance is None else {'lis_aux_svd_tol': tolerance}
    if cc_solver not in ('deterministic', 'stc'):
        raise ValueError("cc_solver must be 'deterministic' or 'stc'")
    if cc_solver == 'deterministic':
        if stc_cc_controls is not None:
            raise ValueError("stc_cc_controls requires cc_solver='stc'")
        return options
    from .stc_ccsd import normalize_controls
    return dict(options, cc_solver='stc', stc_cc_controls=normalize_controls(stc_cc_controls))


def _normalize_controls(baseline_controls, matrix_controls, mp2_grid=None,
                        matrix_kind='W'):
    """Resolve one MP2/density quadrature, independently of the triples grid."""
    from .controls import resolve_mp2_grid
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
    baseline = driver._driver_controls(with_grid(baseline_controls))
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
    # Memory/thread knobs do not alter the scientific selection. Sampling
    # allocation, seeds, batching and the Laplace grid do and remain recorded.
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
        raise ValueError('incompatible CC selection schema; rebuild domain-space LIS selections')
    if static.lis_static.smooth_frames is None or static.lis_static.triples_grid is None:
        raise ValueError('only smooth LIS treatment is supported; rebuild smooth selections')
    if static.mp2_grid is None:
        raise ValueError('CC selections have no saved MP2 grid; rebuild selections')
    _validate_baseline(static.baseline_kind, static.lis_static.matrix_kind, baseline_controls)
    if static.lis_static.sequential_virtual and static.lis_static.matrix_kind not in ('W', 'D'):
        raise NotImplementedError('sequential_virtual supports W and D matrices only')
    baseline, matrix = _normalize_controls(
        baseline_controls, matrix_controls, static.mp2_grid if mp2_grid is None else mp2_grid,
        static.lis_static.matrix_kind)
    if static.selection_options is None and any(f is None for f in static.fragments):
        raise ValueError('CC selections must include every physical fragment; rebuild selections')
    if _scientific_identity(baseline, matrix) != static.controls_identity:
        raise ValueError('scientific controls differ from the saved LIS selection')
    return baseline, matrix


def _all_fragment_indices(static):
    """Every physical fragment contributes one CC correction."""
    return tuple(range(len(static.fragments)))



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


def build_static_selections(mf, mp2_static, *, thresh_occ, thresh_vir,
                            baseline_controls=None, matrix_controls=None, mp2_grid=None,
                            internal_rank_threshold=1e-6, merge_identical=True,
                            triples_laplace_points=4,
                            correlation_auxbasis=None, sequential_virtual=None,
                            scale_lis_by_target_count=False, matrix_kind='D',
                            baseline_kind='domain'):
    """Record physical-fragment LIS cutoffs and controls for D, W or V selection.

    ``baseline_kind='global'`` evaluates full-active-space MP2
    once using ``baseline_controls`` and the saved MP2 Laplace grid. Pair
    screening still defines domains, but no weak-pair energy is added.
    The baseline defaults to deterministic; ``baseline_controls['mode'] =
    'stochastic'`` enables the scalar sampler, with ``energy_tolerance`` or
    explicit ``production_samples``. Matrix controls remain independent.
    ``matrix_kind='V'`` requires this baseline and builds closed-shell
    Coulomb/exchange matrices (2*J*J - J*K), without amplitudes or denominators.
    V uses the existing LIS cutoffs in Eh**2, with unit occupied and
    half-summed virtual normalization; it supplies no domain MP2 energy. V supports
    deterministic construction only. D/W can also use the global baseline;
    their domain energies are then diagnostic only.

    ``matrix_kind='D'`` is the default and selects the MP2 amplitude-density
    matrices and evaluates the domain MP2 scalar explicitly from amplitudes and
    bare integrals. Both providers return energy and densities together and
    combine their responses in one delayed pullback. D and W cutoffs are used
    as supplied and are not numerically interchangeable.

    ``sequential_virtual=None`` defaults to True for D and False for explicit
    W or V selection. Pass False to use independent D selection, or True to
    enable sequential W. Sequential selection uses a deterministic construction:
    select the occupied matrix first, then rebuild the virtual matrix with the
    retained partner occupied projector. Full-ED MP2 energy and the occupied
    matrix remain unchanged. D projects the full-ED amplitudes on both density
    legs; W projects the amplitude and bare-integral legs.
    Gradients include the retained occupied projector, targets and ED frame
    response at fixed selection ranks.

    ``scale_lis_by_target_count=True`` multiplies both cutoffs by the original
    physical target LMO count, including before sequential virtual construction.

    Use the run's ``correlation_auxbasis`` for density factors. ``None`` uses the
    SCF fit, or inherits the fit inside a driver-owned selection callback.
    ``mp2_static`` is a concrete Boys ``DomainSelections``. Absolute density
    eigenvalue cutoffs select the occupied and virtual spaces.

    Smooth anchored frames with full occupied and virtual Fock matrices are
    the only supported treatment.
    Density subspace and AO overlap response are retained; there are no internal
    Fock cluster projectors. Ranks, anchors and quadratures are held fixed
    during differentiation.
    ``mp2_grid=(roots, weights)`` overrides the global fitted MP2/density grid
    saved by domain selection. ``None`` reuses that saved grid. Control dictionaries contain no
    quadrature keys. ``triples_laplace_points`` independently fits four points
    per LIS by default, using triple-excitation denominators.
    This function records selection settings without building matrices. Each
    fragment builds its matrices once in production, selects its LIS and fits its
    independent (T) grid, then reuses that result in CCSD(T) and the pullback.
    Discrete labels and both grids remain fixed during that fragment's response.
    Occupied and virtual LNO eigenproblems always
    use compact extended-domain coordinates, preserving the projected target
    occupied span and all domain-frame/target-projector responses.

    LIS orbitals are selected directly in the orthonormal ED, retaining
    normalized domain projections of the physical Boys targets. Domain space
    is the only supported definition. Zero cutoffs retain the full ED.
    Energies and gradients share raw integral blocks across LIS transforms
    by default. Set PYSCFAD_LNO_SHARED_LOCAL_DF_CACHE_MODE to direct for
    per-fragment regeneration or half for resident H_ED reuse.
    """
    if matrix_kind not in ('D', 'W', 'V'):
        raise ValueError("matrix_kind must be 'D', 'W' or 'V'")
    _validate_baseline(baseline_kind, matrix_kind, baseline_controls)
    if sequential_virtual is None:
        sequential_virtual = matrix_kind == 'D'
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
    from .lis import LISSelections, _validate_thresholds
    _validate_thresholds(thresh_occ, thresh_vir, internal_rank_threshold)
    if mp2_grid is None:
        saved_grid = getattr(mp2_static, 'mp2_grid', None)
        grid_diagnostics = getattr(mp2_static, 'mp2_grid_diagnostics', None)
        if saved_grid is None:
            raise ValueError('domain selections have no saved MP2 grid; rebuild selections')
    else:
        from .laplace import select_mp2_grid
        spectrum = numpy.asarray(jax.lax.stop_gradient(mf.mo_energy))
        saved_grid, grid_diagnostics = select_mp2_grid(
            spectrum[mp2_static.active_occ_indices], spectrum[mp2_static.active_vir_indices],
            grid=mp2_grid)
    baseline, matrix = _normalize_controls(baseline_controls, matrix_controls, saved_grid,
                                           matrix_kind)
    saved_grid = (baseline['laplace_roots'].copy(), baseline['laplace_weights'].copy())
    indices = tuple(range(len(_cc_groups(mp2_static))))
    physical = _cc_groups(mp2_static)
    selections = [None] * len(physical)
    frames, grids = [None] * len(physical), [None] * len(physical)
    lis = LISSelections(mp2_static, thresh_occ, thresh_vir,
        internal_rank_threshold, tuple(selections),
        tuple(frames), tuple(grids), sequential_virtual=sequential_virtual,
        scale_lis_by_target_count=scale_lis_by_target_count, matrix_kind=matrix_kind)
    return CCSDSelections(lis, _scientific_identity(baseline, matrix),
        selection_options=dict(indices=tuple(indices),
            triples_laplace_points=triples_laplace_points),
        correlation_basis_identity=identity,
        mp2_grid=saved_grid, mp2_grid_diagnostics=grid_diagnostics,
        baseline_kind=baseline_kind)


def materialize_static_selections(mf, static, *, baseline_controls=None, matrix_controls=None,
                                  mp2_aux_svd_tol=1e-3, correlation_auxbasis=None,
                                  merge_identical=True):
    """Resolve reference ED/LIS labels, smooth anchors and quadratures for replay.

    Use a converged reference MF and the same controls, ED auxiliary compression
    and correlation fit as the subsequent energy or gradient calls. This builds
    the selection matrices and available fragment MP2 proxies without solving
    CCSD or (T). Displaced calculations rebuild the continuous orbitals from
    the reference labels. A completed selection is returned unchanged.
    """
    baseline, matrix = _validate_run(static, baseline_controls, matrix_controls)
    if any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(mf)):
        raise TypeError('STC CC selection materialization requires a concrete reference MF')
    correlation_auxbasis = selection_auxbasis(mf, correlation_auxbasis)
    validate_selection_basis(mf, static, correlation_auxbasis)
    domains = static.mp2_static
    if static.selection_options is None and not domains.ed_selection_pending:
        return static
    state = driver._initialize(mf, domains, baseline, with_grad=False,
                               mp2_aux_svd_tol=mp2_aux_svd_tol,
                               **basis_kwargs(correlation_auxbasis))
    if static.selection_options is None:
        from ._ed_selection import materialize_domain_selections
        domains = materialize_domain_selections(mf, domains, common=state['common'])
        return replace(static, lis_static=replace(static.lis_static, mp2_static=domains))

    options = static.selection_options
    energies = [None] * len(static.fragments)
    for group in build_domain_groups(domains, merge_identical=merge_identical):
        with _group_df_scope(state, static, group, with_grad=False) as shared:
            static, (_, host, _, frame) = _prepare_cc_group(
                state, static, group, baseline, with_grad=False)
            fragments = _group_cc_fragments(static, group)
            batch = _orbital_matrix_batch(static, fragments, frame, host, matrix, with_grad=False)
            for slot, (index, targets) in enumerate(fragments):
                forward = batch.forwards[slot] if batch is not None else None
                forward, _ = _fragment_matrix_forward(
                    state, static, frame, host, index, targets, matrix,
                    with_grad=False, forward=forward)
                if 'energy' in forward:
                    energies[index] = float(forward['energy'])
                chosen = _select_current_fragment(state, static, index, group, frame, forward)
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
    Pass requested domain settings (e.g. frozen, thresholds, boys_grouping,
    lo_kwargs) and LIS settings (thresh_occ, thresh_vir,
    internal_rank_threshold, triples_laplace_points) in the two mappings to
    validate them explicitly. Omitted options use the saved configuration.
    The calculation still validates SCF/DF/SGX, solver and implementation
    identity before restoring contributions, and rebuilds continuous response.
    """
    from ._ccsd_restart_reference import load_selections
    return load_selections(checkpoint_dir, mol, domain_options=domain_options,
                           selection_options=selection_options)


def _resume_boys_options(checkpoint_dir, mf, static):
    from ._ccsd_restart_reference import load_boys_reference
    coeff, exact = load_boys_reference(checkpoint_dir, mf, static.mp2_static,
                                       with_identity=True)
    # A restored SCF keeps the saved root without any optimizer. A caller
    # that explicitly reconverges SCF may need continuous Boys refinement
    # at that slightly different root; its discrete selections stay fixed.
    return dict(stationary_boys=exact, boys_reference_coeff=coeff)


def _select_fragment_lis(mf, common, domains, index, group, frame, forward, *,
                         thresh_occ, thresh_vir, internal_rank_threshold,
                         triples_laplace_points, prepared_lis=None, with_grad=False):
    """Select labels and build the solver LIS, optionally retaining its VJP.

    Anchors/grid are frozen choices; numerical orbitals and their response are
    returned in the call-local ``prepared_lis`` holder for solver reuse.
    """
    from .lis import LISSelections, build_fragment_lis_selection, build_fragment_lis
    matrices = {name: np.asarray(forward[name]) for name in ('occupied', 'virtual')}
    with resource_profile.section('stc.lis.select_ranks', frag=index+1):
        selection = build_fragment_lis_selection(
            mf, domains, index, matrices=matrices,
            common=common, frame=frame, frame_fragment_index=group.representative_index,
            thresh_occ=thresh_occ, thresh_vir=thresh_vir,
            internal_rank_threshold=internal_rank_threshold)
    frames = grid = None
    from .smooth import select_frame
    from .smooth_triples import make_grid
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
        selected = build_fragment_lis(current, data, partial_lis, index,
            matrices=blocks, frame=current_frame, frame_fragment_index=group.representative_index,
            frame_selector=choose_frame)
        return _SolverLIS(selected.mo_coeff, selected.fragment_iao_coeff,
            selected.active_occupied_coeff, selected.active_virtual_coeff,
            tuple(int(i) for i in selected.frozen))

    with resource_profile.section('stc.lis.build', frag=index+1):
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
            spectra = [numpy.linalg.eigvalsh(item.anchor.T @
                numpy.asarray(common.fock) @ item.anchor) for item in frames]
    if frames is not None:
        with resource_profile.section('stc.lis.fit_grid', frag=index+1):
            grid = make_grid(*spectra, points=triples_laplace_points)
    return selection, frames, grid


def _fragment_lis_cutoffs(static, index):
    lis = static.lis_static
    factor = (len(_cc_groups(static.mp2_static)[index])
              if getattr(lis, 'scale_lis_by_target_count', False) else 1)
    return factor * lis.thresh_occ, factor * lis.thresh_vir


def _select_current_fragment(state, static, index, group, frame, forward, *,
                             prepared_lis=None, with_grad=False):
    """Create this fragment's immutable selection while its input VJP is live."""
    if static.fragments[index] is not None:
        return static
    options = static.selection_options
    thresh_occ, thresh_vir = _fragment_lis_cutoffs(static, index)
    with resource_profile.section('stc.cc.lis_selection', frag=index+1):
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


def _allocate_triples_controls(controls, nfragments, *, static=None, indices=None):
    """Allocate a total triples SE budget over globally requested physical fragments."""
    smooth = getattr(getattr(static, 'lis_static', None), 'smooth_frames', None) is not None
    if controls is not None and controls.get('mode') == 'stochastic':
        if not smooth:
            raise ValueError('stochastic triples requires full-LIS smooth frames; '
                             'canonical triples sampling has been removed')
        controls = dict(controls)
        controls.setdefault('trace_exponent', DEFAULT_TRIPLES_TRACE_EXPONENT)
    if controls is None or 'energy_tolerance' not in controls:
        return controls
    plan = getattr(static, 'selection_options', None)
    allocation = controls.get('variance_allocation', 'occupied_count' if plan else 'mp2_energy')
    if plan and allocation != 'occupied_count':
        raise ValueError('the deferred LIS pipeline requires occupied_count variance allocation')
    if allocation == 'occupied_count':
        if static is None or 'fragment_energies' in controls:
            raise ValueError('occupied_count allocation requires domains and no energy proxies')
        domains = static.mp2_static
        groups = _cc_groups(domains)
        counts = [sum(len(domains.frag_lolist[i]) for i in members) for members in groups]
        total = len(domains.active_occ_indices)
        if total <= 0 or min(counts) <= 0 or sum(counts) != total:
            raise ValueError('physical occupied targets must partition the active occupied space')
        indices = tuple(range(len(groups))) if indices is None else tuple(indices)
        fractions = {i: counts[i] / total for i in indices}
        return dict(controls, variance_allocation='occupied_count',
            fragment_variance_fractions=fractions,
            fragment_standard_errors={i: controls['energy_tolerance'] * value**.5
                                      for i, value in fractions.items()},
            fragment_occupied_counts={i: counts[i] for i in indices}, total_active_occupied=total)
    energies = controls.get('fragment_energies', getattr(static, 'mp2_fragment_energies', None))
    if energies is not None:
        if static is None or len(energies) != len(static.fragments):
            raise ValueError('fragment_energies must contain one energy per physical S')
        indices = tuple(range(len(energies))) if indices is None else tuple(indices)
        if not indices:
            return dict(controls, fragment_standard_errors={}, fragment_variance_fractions={})
        selected = numpy.asarray(energies, dtype=float)[list(indices)]
        if not numpy.isfinite(selected).all():
            raise ValueError('fragment energy proxies must be finite')
        weights = numpy.abs(selected)
        largest = weights.max()
        # A tiny floor keeps support if an MP2 contribution happens to vanish.
        weights = numpy.maximum(weights / largest, 1e-12) if largest else numpy.ones_like(weights)
        fractions = weights / weights.sum()
        targets = controls['energy_tolerance'] * numpy.sqrt(fractions)
        if numpy.any(targets == 0.):
            raise ValueError('energy_tolerance is too small for a nonzero per-fragment target')
        return dict(controls,
                    fragment_standard_errors=dict(zip(indices, map(float, targets))),
                    fragment_variance_fractions=dict(zip(indices, map(float, fractions))),
                    fragment_reference_energies=dict(zip(indices, map(float, selected))))
    target = controls['energy_tolerance'] / numpy.sqrt(nfragments) if nfragments else 0.
    if nfragments and target == 0.:
        raise ValueError('energy_tolerance is too small for a nonzero per-fragment target')
    return dict(controls, target_standard_error=float(target))


def _fragment_triples_controls(controls, index):
    if controls is None or 'fragment_standard_errors' not in controls:
        return controls
    local = dict(controls, target_standard_error=controls['fragment_standard_errors'][index],
                 fragment_variance_fraction=controls['fragment_variance_fractions'][index])
    if 'fragment_reference_energies' in controls:
        local['fragment_reference_energy'] = controls['fragment_reference_energies'][index]
    if 'fragment_occupied_counts' in controls:
        local['fragment_occupied_count'] = controls['fragment_occupied_counts'][index]
    return local


def _triples_fragment_seed(global_seed, fragment_index):
    """Derive a triples stream from fragment identity, independent of ownership."""
    sequence = numpy.random.SeedSequence([global_seed, 0x54524950, fragment_index])
    return int(sequence.generate_state(1, dtype=numpy.uint64)[0])


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _SolverLIS:
    """Compact occupied/virtual LIS inputs with frozen labels kept static."""
    mo_coeff: object
    fragment_iao_coeff: object
    active_occupied_coeff: object
    active_virtual_coeff: object
    frozen: tuple

    def tree_flatten(self):
        return ((self.mo_coeff, self.fragment_iao_coeff,
                 self.active_occupied_coeff, self.active_virtual_coeff), self.frozen)

    @classmethod
    def tree_unflatten(cls, frozen, arrays):
        return cls(*arrays, frozen)


def _build_solver_lis(mf, common, static, fragment_index, matrices, frame, representative):
    from .lis import build_fragment_lis
    if not resource_profile.enabled():
        return build_fragment_lis(mf, common, static, fragment_index,
            matrices=matrices, frame=frame, frame_fragment_index=representative)
    # Differentiate only numerical outputs used by the solver. Frozen labels
    # come from the existing constructor and remain static pytree metadata.
    frame_metadata = frame._replace(occupied_coeff=None, virtual_coeff=None)
    def build(current, data, blocks, occupied, virtual):
        current_frame = frame_metadata._replace(occupied_coeff=occupied, virtual_coeff=virtual)
        lis = build_fragment_lis(current, data, static, fragment_index,
            matrices=blocks, frame=current_frame, frame_fragment_index=representative)
        return _SolverLIS(lis.mo_coeff, lis.fragment_iao_coeff,
            lis.active_occupied_coeff, lis.active_virtual_coeff,
            tuple(int(index) for index in lis.frozen))
    with resource_profile.section('stc.lis.build', frag=fragment_index+1):
        lis = profile_response('stc.lis.pullback', build, mf, common, matrices,
            frame.occupied_coeff, frame.virtual_coeff, frag=fragment_index+1)
        jax.block_until_ready(lis)
    return lis


def _solve_fragment(mf, common, static, fragment_index, matrices, group, *,
                    verbose_imp, ccsd_t, triples_controls=None, with_grad=False,
                    vvvv_direct=False, cc_solver='deterministic', stc_cc_controls=None,
                    frame=None, correlation_auxbasis=None, df_compressor=None,
                    sampling_frame=None, prepared_lis=None, df_factors=None):
    """Return MP2-LIS, CCSD and triples; stochastic calls also return diagnostics."""
    representative = group.representative_index
    if frame is None:
        frame = build_boys_ed_frame(common, static.mp2_static, representative)
    lis = prepared_lis
    if lis is None:
        lis = _build_solver_lis(mf, common, static.lis_static, fragment_index,
                                matrices, frame, representative)
    stochastic = triples_controls is not None and triples_controls['mode'] == 'stochastic'
    if not lis.active_occupied_coeff.shape[1] or not lis.active_virtual_coeff.shape[1]:
        zero = np.zeros((), dtype=common.s1e.dtype)
        values = (zero, zero, zero)
        return ((values, {}) if df_compressor is not None or cc_solver == 'stc' or stochastic or
                ccsd_t else values)
    metadata = {'fragment_index': int(fragment_index),
                'extended_primary_domain': numpy.asarray(
                    static.mp2_static.fragments[representative].extended_atoms, dtype=numpy.int32),
                'auxiliary_domain': numpy.asarray(
                    static.mp2_static.fragments[representative].pao_center_atoms, dtype=numpy.int32)}
    options = basis_kwargs(correlation_auxbasis)
    options['active_nocc'] = lis.active_occupied_coeff.shape[1]
    if df_factors is not None:
        options['df_factors'] = df_factors
    if df_compressor is not None:
        options['df_compressor'] = df_compressor
    if cc_solver == 'stc':
        from .stc_ccsd import make_solver
        sampling_options = {} if sampling_frame is None else {'sampling_frame': sampling_frame}
        options['amplitude_solver'] = make_solver(
            stc_cc_controls, fragment_index=fragment_index, **sampling_options)
    from .smooth import noncanonical_mp2
    from .smooth_triples import make_solver
    options['mp2_solver'] = noncanonical_mp2
    if resource_profile.enabled():
        options['mp2_solver'] = lambda eris, projection: profile_response(
            'solver.mp2_reference_pullback', noncanonical_mp2, eris, projection,
            frag=fragment_index+1)
    if ccsd_t:
        local_controls = dict(triples_controls)
        local_controls['global_seed'] = _triples_fragment_seed(
            local_controls.get('global_seed', 71), fragment_index)
        options['triples_solver'] = make_solver(local_controls,
            static.lis_static.triples_grid[fragment_index],
            with_grad=with_grad)
    result = _impurity_solve_core(
        mf, lis.mo_coeff, lis.fragment_iao_coeff, common.fock, common.s1e,
        frozen=lis.frozen, frag_prescreen=metadata, verbose_imp=verbose_imp,
        ccsd_t=ccsd_t, dcsd=False, profile_info=None,
        vvvv_direct=vvvv_direct, **options)
    if df_compressor is None:
        return result
    if 'amplitude_solver' in options or 'triples_solver' in options:
        values, diagnostics = result
    else:
        values, diagnostics = result, {}
    return values, diagnostics


@contextmanager
def _group_df_scope(state, static, group, *, with_grad):
    from pyscfad.lno import _df_shared
    representative = static.mp2_static.fragments[group.representative_index]
    with _df_shared.reverse_scope(
            state['mf'], representative.extended_atoms, with_grad=with_grad,
            aux_atoms=representative.pao_center_atoms,
            **basis_kwargs(state.get('correlation_auxbasis'))) as shared:
        if state.get('common') is not None:
            from ._df_inputs import configure_cache
            configure_cache(shared)
        yield shared


def _run_group(state, static, group, baseline_controls, matrix_controls, *,
               with_grad, verbose_imp, ccsd_t, triples_controls=None,
               vvvv_direct=False,
               cc_solver='deterministic', stc_cc_controls=None, lis_aux_svd_tol=None):
    """Optionally join all local DF producer responses for this domain."""
    options = dict(with_grad=with_grad, verbose_imp=verbose_imp, ccsd_t=ccsd_t,
                   triples_controls=triples_controls,
                   vvvv_direct=vvvv_direct,
                   cc_solver=cc_solver, stc_cc_controls=stc_cc_controls)
    if lis_aux_svd_tol:
        options['lis_aux_svd_tol'] = lis_aux_svd_tol
    # Replica averaging scales returned VJP trees. Deferred integral bars in an
    # outer shared scope would escape that scaling, so use ordinary responses.
    replica_precision = cc_solver == 'stc' and _stc_precision.enabled(stc_cc_controls)
    if not hasattr(state['mf'], 'mol') or with_grad and replica_precision:
        return _run_group_responses(state, static, group, baseline_controls,
                                    matrix_controls, **options)
    with _group_df_scope(state, static, group, with_grad=with_grad) as shared:
        if shared.receipt.get('cache_mode') == 'batched':
            options['batch_scope'] = shared
        records = _run_group_responses(state, static, group, baseline_controls,
                                       matrix_controls, **options)
        with resource_profile.section('stc.cc.shared_df_integral_pullback',
                                      domain_representative=group.representative_index+1):
            coords = shared.finish()
            if with_grad:
                state['mf_bar'].mol.coords = state['mf_bar'].mol.coords + np.asarray(coords)
                jax.block_until_ready(state['mf_bar'].mol.coords)
        driver.lib.logger.info(state['mf'], 'Shared local DF reverse: %s', shared.receipt)
    return records


def _prepare_cc_group(state, static, group, baseline_controls, *, with_grad):
    with resource_profile.section('stc.cc.prepare'):
        prepared = driver._prepare(
            state, static.mp2_static, group, baseline_controls, with_grad, return_frame=True)
    domains = state.pop('_prepared_domain_static', static.mp2_static)
    if domains is not static.mp2_static:
        static = replace(static, lis_static=replace(static.lis_static, mp2_static=domains))
    return static, prepared


def _orbital_matrix_batch(static, fragments, frame, host, matrix_controls, *, with_grad):
    lis = getattr(static, 'lis_static', None)
    if (getattr(static.mp2_static, 'boys_grouping', None) != 'atom_singleton'
            or getattr(lis, 'sequential_virtual', False) or not fragments):
        return None
    if with_grad:
        from pyscfad.lno._df_shared import accumulate_in_basis
        accumulate_in_basis(numpy.concatenate((numpy.asarray(frame.occupied_coeff),
                                               numpy.asarray(frame.virtual_coeff)), axis=1))
    if getattr(lis, 'matrix_kind', 'W') == 'W':
        with resource_profile.section('stc.cc.orbital_matrix_forward'):
            return backend.solve_orbital_matrices(host, fragments, matrix_controls)
    return None


def _fragment_matrix_forward(state, static, frame, host, index, targets, matrix_controls, *,
                             with_grad, forward):
    lis = getattr(static, 'lis_static', None)
    sequential = getattr(lis, 'sequential_virtual', False)
    matrix_kind = getattr(lis, 'matrix_kind', 'W')
    with resource_profile.section('stc.cc.matrix_forward', frag=index+1):
        if forward is None:
            solver = backend.begin_sequential_matrices if sequential else backend.solve_matrices
            options = {'matrix_kind': matrix_kind} if matrix_kind != 'W' else {}
            forward = solver(host, {'fragment_id': index, 'target_indices': targets},
                             matrix_controls, **options)
    rotation_tape = None
    if sequential:
        from .lis import occupied_selection_rotation
        with resource_profile.section('stc.cc.sequential_virtual', frag=index+1):
            rotation = occupied_selection_rotation(
                state['mf'], static.mp2_static, index, frame, forward['occupied'],
                common=state['common'], threshold=_fragment_lis_cutoffs(static, index)[0],
                selection=static.fragments[index], with_grad=with_grad)
            if with_grad:
                rotation, rotation_tape = rotation
            forward['virtual'] = backend.finish_sequential_virtual(forward, rotation)
    return forward, rotation_tape


@dataclass
class _FragmentWork:
    index: int
    static: CCSDSelections
    forward: dict
    matrices: dict
    prepared_lis: dict
    rotation_tape: object
    correction: tuple | None = None


def _run_group_responses(state, static, group, baseline_controls, matrix_controls, *,
                        with_grad, verbose_imp, ccsd_t, triples_controls=None,
                        vvvv_direct=False,
                        cc_solver='deterministic', stc_cc_controls=None, lis_aux_svd_tol=None,
                        batch_scope=None):
    """Complete one owned group's preparation, baseline and physical-fragment responses.

    All process-local VJPs and matrix replay records are consumed here. Only
    scalar component records and the accumulated numerical host bars survive.
    One preparation pullback consumes the sum of its input cotangents and
    direct LIS frame cotangents. The domain frame and its reverse are shared
    by domain MP2/density and every physical-fragment correction in this group.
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
    domain_baseline = getattr(static, 'baseline_kind', 'domain') == 'domain'

    def prepare_fragment(slot, index, targets):
        forward = orbital_batch.forwards[slot] if orbital_batch is not None else None
        forward, rotation_tape = _fragment_matrix_forward(
            state, static, frame, host, index, targets, matrix_controls,
            with_grad=with_grad, forward=forward)
        matrices = {name: np.asarray(forward[name]) for name in ('occupied', 'virtual')}
        # Call-local orbitals and tape: share selection's construction with all
        # solver replicas, without freezing the physical LIS response.
        prepared_lis = {}
        fragment_static = _select_current_fragment(state, static, index, group, frame, forward,
            prepared_lis=prepared_lis, with_grad=with_grad)
        if batch_scope is not None and 'value' not in prepared_lis:
            # Saved selections normally rebuild inside the solver VJP. For a
            # batch we need the numerical orbitals before any solver starts.
            def rebuild(mf, common, blocks, coeff):
                current = frame._replace(occupied_coeff=coeff[0], virtual_coeff=coeff[1])
                lis = _build_solver_lis(mf, common, fragment_static.lis_static,
                                        index, blocks, current, group.representative_index)
                return _SolverLIS(lis.mo_coeff, lis.fragment_iao_coeff,
                                  lis.active_occupied_coeff, lis.active_virtual_coeff,
                                  tuple(lis.frozen))
            args = state['mf'], state['common'], matrices, frame_coeff
            if with_grad:
                prepared_lis['value'], prepared_lis['pullback'] = jax.vjp(rebuild, *args)
            else:
                prepared_lis['value'] = rebuild(*args)
        return _FragmentWork(index, fragment_static, forward, matrices, prepared_lis, rotation_tape)

    def solve_fragment(work, batch=None):
        index, fragment_static = work.index, work.static
        matrices, prepared_lis = work.matrices, work.prepared_lis
        factors = None
        if batch is not None and index in batch.factors:
            factors = np.asarray(batch.factors[index])
        _clear_jax_caches('before_correction', matrices, frame_coeff, frag=index+1)
        local_triples = _fragment_triples_controls(triples_controls, index)
        sampling_frame = None
        if cc_solver == 'stc':
            from .stc_ccsd import SamplingFrame
            # Share only numerical gauge rotations across this LIS's replicas.
            # Physical factors and their responses remain live in each VJP;
            # neither another fragment nor another geometry inherits the cache.
            sampling_frame = SamplingFrame()
        pilot_mf = None
        def evaluate(configuration, need_grad):
            nonlocal pilot_mf
            solver_options = (dict(cc_solver=cc_solver, stc_cc_controls=configuration,
                                   sampling_frame=sampling_frame)
                              if cc_solver == 'stc' else {})
            compressor = None
            if lis_aux_svd_tol:
                from ._aux_compress import make_compressor
                compressor = make_compressor(lis_aux_svd_tol)
                solver_options['df_compressor'] = compressor
            def correction(mf, common, blocks, coeff, lis, fitted):
                current_frame = frame._replace(occupied_coeff=coeff[0], virtual_coeff=coeff[1])
                lis_options = {} if lis is None else {'prepared_lis': lis}
                if fitted is not None:
                    lis_options['df_factors'] = fitted
                values = _solve_fragment(mf, common, fragment_static, index, blocks, group,
                                         verbose_imp=verbose_imp, ccsd_t=ccsd_t,
                                         triples_controls=local_triples, with_grad=need_grad,
                                         vvvv_direct=vvvv_direct, frame=current_frame, **solver_options,
                                         **basis_kwargs(state.get('correlation_auxbasis')), **lis_options)
                if lis_aux_svd_tol or cc_solver == 'stc' or ccsd_t:
                    values, diagnostics = values
                else:
                    diagnostics = {}
                emp2, ecc, et = values
                return ecc + et - emp2, (values, diagnostics)
            if not need_grad:
                reference = state['mf']
                if with_grad:
                    # Plain forward pilots populate local-DF caches. Keep those
                    # mutations off the live MF whose response trees are saved.
                    if pilot_mf is None:
                        pilot_mf = jax.tree.map(lambda value: value, reference)
                        df = getattr(pilot_mf, 'with_df', None)
                        cache = getattr(df, '_lno_local_df_cache', None)
                        if cache is not None:
                            df._lno_local_df_cache = dict(cache)
                    reference = pilot_mf
                energy, auxiliary = correction(reference, state['common'], matrices, frame_coeff,
                                                prepared_lis.get('value'), factors)
                if compressor is not None:
                    auxiliary[1]['auxiliary_compression'] = dict(compressor.diagnostics)
                return energy, auxiliary, None
            with resource_profile.section('stc.cc.correction_forward', frag=index+1):
                energy, pullback, auxiliary = jax.vjp(
                    correction, state['mf'], state['common'], matrices, frame_coeff,
                    prepared_lis.get('value'), factors, has_aux=True)
                jax.block_until_ready((energy, auxiliary))
            _clear_jax_caches('before_correction_pullback', energy, auxiliary, frag=index+1)
            with resource_profile.section('stc.cc.correction_pullback', frag=index+1):
                bars = pullback(np.ones_like(energy))
                jax.block_until_ready(bars)
            if compressor is not None:
                auxiliary[1]['auxiliary_compression'] = dict(compressor.diagnostics)
            return energy, auxiliary, bars
        if cc_solver == 'stc' and _stc_precision.enabled(stc_cc_controls):
            nfragments = len(_all_fragment_indices(static))
            energy, auxiliary, correction_bars = _stc_precision.run_replicas(
                evaluate, stc_cc_controls, index, nfragments, with_grad=with_grad)
        else:
            energy, auxiliary, correction_bars = evaluate(stc_cc_controls, with_grad)
        if factors is not None:
            batch.consume(index, correction_bars[5] if with_grad else None)
        work.correction = (energy, auxiliary, local_triples,
                           correction_bars[:5] if with_grad else None)

    def finish_fragment(work, local_bar=None):
        nonlocal input_bars, frame_bars
        index, fragment_static = work.index, work.static
        forward, rotation_tape = work.forward, work.rotation_tape
        prepared_lis = work.prepared_lis
        energy, auxiliary, local_triples, correction_bars = work.correction
        work.correction = None
        if domain_baseline:
            state['energy'] = state['energy'] + forward['energy']
            state['baseline_energy'] = state.get('baseline_energy', 0.) + float(forward['energy'])
            state['variance'] += float(forward['diagnostics']['energy_standard_error']) ** 2
        if with_grad:
            direct_bars, lis_bar = correction_bars[:4], correction_bars[4]
            if local_bar is not None:
                # Reverse the domain AO gather before the single LIS VJP.
                mo_bar = lis_bar.mo_coeff.at[ao_indices].add(np.asarray(local_bar))
                lis_bar = replace(lis_bar, mo_coeff=mo_bar)
            if lis_bar is not None:
                # Sum replica cotangents before applying the retained LIS tape
                # once. This includes W, overlap, targets and domain orbitals.
                with resource_profile.section('stc.lis.pullback', frag=index+1):
                    lis_bars = prepared_lis['pullback'](lis_bar)
                    direct_bars = jax.tree.map(lambda a, b: a + b, direct_bars, lis_bars)
                    jax.block_until_ready(direct_bars)
                del lis_bars
            with resource_profile.section('stc.cc.lis_bar_bookkeeping', frag=index+1):
                mf_bar, common_bar, matrix_bars, coeff_bars = direct_bars
                del direct_bars, lis_bar
                prepared_lis.clear()
                frame_bars = tuple(left + right for left, right in zip(frame_bars, coeff_bars))
                jax.block_until_ready((mf_bar, common_bar, matrix_bars, frame_bars))
                # The direct host response holds the shared frame fixed; apply its
                # accumulated frame contribution once through preparation below.
                direct_norm = _bar_norm(mf_bar, common_bar)
                driver._add_bars(state, mf_bar, common_bar)
                # These bars have been accumulated into state/frame_bars. Release
                # their separate trees and completed CC response executables before
                # the native W reverse allocates domain-sized factor buffers.
                del correction_bars, mf_bar, common_bar, coeff_bars
                _clear_jax_caches('before_matrix_pullback', state['mf_bar'],
                                  state['common_bar'], frame_bars, matrix_bars,
                                  frag=index+1)
            if orbital_batch is not None:
                # Only W seeds survive this solver; CC/LIS tapes and direct RI
                # coefficient responses have already been consumed above.
                orbital_bars.append({name: numpy.asarray(value) for name, value in matrix_bars.items()})
                del matrix_bars
            else:
                with resource_profile.section('stc.cc.matrix_pullback', frag=index+1):
                    selection_bars = []
                    if sequential:
                        def rotation_pullback(bar):
                            block_bar, common_bar, coeff_bar = rotation_tape(np.asarray(bar))
                            jax.block_until_ready((block_bar, common_bar, coeff_bar))
                            selection_bars.append((common_bar, coeff_bar))
                            return numpy.asarray(block_bar)
                        bars = backend.pullback_sequential_matrices(
                            host, forward, energy_bar=float(domain_baseline),
                            occupied_bar=matrix_bars['occupied'], virtual_bar=matrix_bars['virtual'],
                            rotation_pullback=rotation_pullback)
                        common_bar, coeff_bar = selection_bars.pop()
                        state['common_bar'] = jax.tree.map(
                            driver._add_cotangent, state['common_bar'], common_bar)
                        frame_bars = (frame_bars[0] + coeff_bar, frame_bars[1])
                        del rotation_tape, rotation_pullback, common_bar, coeff_bar
                    else:
                        bars = backend.pullback_matrices(
                            host, forward, energy_bar=float(domain_baseline), occupied_bar=matrix_bars['occupied'],
                            virtual_bar=matrix_bars['virtual'])
                with resource_profile.section('stc.cc.matrix_bar_bookkeeping', frag=index+1):
                    validate_input_cotangents(bars, inputs)
                    if input_bars is None:
                        # Native outputs are owned and writable, including the empty
                        # fast path. Adopt them without duplicating the domain-sized
                        # B bar; diagnostic wrappers may return read-only snapshots.
                        input_bars = {name: value if value.flags.writeable else value.copy()
                                      for name, value in bars.items()}
                    else:
                        for name in inputs:
                            input_bars[name] += bars[name]
                    del matrix_bars, bars
        else:
            direct_norm = None
        with resource_profile.section('stc.cc.fragment_bookkeeping', frag=index+1):
            values, diagnostics = auxiliary
            def diagnostic_value(value):
                value = numpy.asarray(value)
                return value.item() if value.ndim == 0 else value.tolist()
            diagnostics = jax.tree_util.tree_map(diagnostic_value, diagnostics)
            cc_diagnostics = diagnostics.pop('ccsd', None)
            compression_diagnostics = diagnostics.pop('auxiliary_compression', None)
            if local_triples is not None:
                diagnostics.update({key: local_triples[key] for key in (
                    'target_standard_error', 'fragment_variance_fraction',
                    'fragment_reference_energy', 'fragment_occupied_count',
                    'total_active_occupied', 'variance_allocation') if key in local_triples})
            state['energy'] = state['energy'] + energy
            jax.block_until_ready((state['energy'], state['mf_bar'], state['common_bar']))
            records.append(FragmentComponents(index, *(float(value) for value in values),
                                               (float(forward['energy']) if 'energy' in forward else None),
                                               *_fragment_dimensions(fragment_static, index),
                                               direct_norm, None,
                                               {key: value for key, value in forward['diagnostics'].items()
                                                if key not in ('occupied_standard_error',
                                                               'virtual_standard_error')},
                                               triples_method=(triples_controls['mode']
                                                   if ccsd_t and triples_controls is not None else
                                                   'deterministic' if ccsd_t else 'none'),
                                               triples_standard_error=float(diagnostics.get('standard_error', 0.)),
                                               triples_samples=int(diagnostics.get('samples', 0)),
                                               triples_timings={key: value for key, value in diagnostics.items()
                                                                if key.endswith('_seconds')} or None,
                                               triples_diagnostics=diagnostics or None,
                                               ccsd_method=cc_solver,
                                               ccsd_diagnostics=cc_diagnostics,
                                               auxiliary_compression=compression_diagnostics))
            release_consumed_inputs(forward_only=not with_grad)

    if batch_scope is None:
        for slot, (index, targets) in enumerate(fragments):
            work = prepare_fragment(slot, index, targets)
            solve_fragment(work)
            finish_fragment(work)
            del work
            with resource_profile.section('stc.cc.fragment_gc', frag=index+1):
                gc.collect()
    else:
        from pyscfad.lno._df_batch import BatchedLIS
        from pyscfad.lno.tools import ao_index_by_atom
        ao_indices = ao_index_by_atom(state['mf'].mol, batch_scope.atoms)
        pending = {i: prepare_fragment(slot, i, targets)
                   for slot, (i, targets) in enumerate(fragments)}
        with resource_profile.section('stc.cc.lis_df_forward'):
            coefficients = {}
            for i, item in pending.items():
                lis = item.prepared_lis['value']
                if lis.active_occupied_coeff.shape[1] and lis.active_virtual_coeff.shape[1]:
                    coefficients[i] = numpy.asarray(lis.mo_coeff)[ao_indices]
            batch = BatchedLIS(batch_scope, coefficients)
            del coefficients
        # Consume the expensive solver tapes immediately. Only the fragment
        # responses and LIS/matrix tapes wait for the shared coefficient pass.
        for index, _ in fragments:
            solve_fragment(pending[index], batch)
            with resource_profile.section('stc.cc.fragment_gc', frag=index+1):
                gc.collect()
        local_bars = {}
        if with_grad:
            with resource_profile.section('stc.cc.lis_df_pullback'):
                local_bars = batch.coefficient_pullback()
        del batch
        for index, _ in fragments:
            finish_fragment(pending.pop(index), local_bars.pop(index, None))
    if orbital_batch is not None and with_grad:
        with resource_profile.section('stc.cc.orbital_matrix_pullback'):
            input_bars = backend.pullback_orbital_matrices(
                host, orbital_batch, orbital_bars,
                **({'energy_bar': 0.} if getattr(static, 'baseline_kind', 'domain') == 'global' else {}))
        orbital_bars.clear()
    del orbital_batch
    if input_bars is not None:
        with resource_profile.section('stc.cc.input_pullback'):
            # AD adds the coefficient bars from DF/Fock construction to the
            # explicit LIS bars before traversing the frame producer once.
            combined_pullback = lambda bars: prepare_pullback((bars, frame_bars))
            driver._add_bars(state, *apply_input_pullback(combined_pullback, inputs, input_bars))
            del input_bars
            jax.block_until_ready((state['mf_bar'], state['common_bar']))
        release_consumed_inputs()
    return records


def _run_weak(state, static, *, with_grad, pairs=None):
    """Complete separately owned baseline weak terms once."""
    if getattr(static, 'baseline_kind', 'domain') == 'global':
        return
    pairs = state['weak_pairs'] if pairs is None else pairs
    if not pairs:
        return
    if with_grad:
        energy, bars = driver._weak_energy_and_grad(state, static.mp2_static, pairs)
        driver._add_bars(state, *bars)
    else:
        energy = driver.weak_pair_energy_sum(
            state['mf'], state['common'], static.mp2_static, pairs=pairs)
    state['energy'] = state['energy'] + energy
    state['baseline_energy'] = state.get('baseline_energy', 0.) + float(energy)
    state['weak_energy'] = state.get('weak_energy', 0.) + float(energy)


def _run_baseline(state, static, baseline, *, with_grad):
    """The independent baseline stage, committed once before local groups."""
    if getattr(static, 'baseline_kind', 'domain') == 'global':
        # Screening already fixed the pair graph; its cached energy/response
        # is not part of the global-baseline functional.
        state.pop('_prepared_weak', None)
        state.pop('_prepared_weak_energy', None)
        from ._global_mp2 import accumulate
        accumulate(state, static, baseline, with_grad=with_grad)
    else:
        _run_weak(state, static, with_grad=with_grad)


def _run_serial(state, static, baseline, matrix, *, with_grad, include_hf,
                merge_identical, verbose_imp, ccsd_t, return_components,
                triples_controls=None,
                checkpoint_dir=None, resume=False, vvvv_direct=False,
                cc_solver='deterministic', stc_cc_controls=None, lis_aux_svd_tol=None):
    from ._ccsd_checkpoint import open_checkpoint, restore_progress, save_progress
    groups = build_domain_groups(static.mp2_static, merge_identical=merge_identical)
    options = dict(with_grad=with_grad, include_hf=include_hf, ccsd_t=ccsd_t,
                   triples_controls=triples_controls, vvvv_direct=vvvv_direct,

                   merge_identical=merge_identical)
    solver_options = (dict(cc_solver=cc_solver, stc_cc_controls=stc_cc_controls)
                      if cc_solver == 'stc' else {})
    if lis_aux_svd_tol:
        solver_options['lis_aux_svd_tol'] = lis_aux_svd_tol
    options.update(solver_options)
    checkpoint = open_checkpoint(state, static, groups, checkpoint_dir=checkpoint_dir,
                                  resume=resume, options=options)
    try:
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
            with resource_profile.section('stc.cc.domain_gc', group=position):
                gc.collect()
        from pyscfad.tools._response_checkpoint import scope
        with scope(checkpoint):
            return _finish(state, static, records, with_grad=with_grad, include_hf=include_hf,
                           return_components=return_components)
    finally:
        if checkpoint is not None:
            checkpoint.close()


def _finish(state, static, records, *, with_grad, include_hf, return_components):
    components = CCSDComponents(state.get('baseline_energy', 0.), state.get('weak_energy', 0.),
                                tuple(sorted(records, key=lambda item: item.fragment_index)),
                                static.lis_static.matrix_kind, state['variance'] ** .5,
                                baseline_kind=getattr(static, 'baseline_kind', 'domain'))
    if components.stc_standard_error is not None:
        driver.lib.logger.info(state['mf'],
            'STC final selected-correction empirical SE %.6g mEh; target %.6g mEh; met %s',
            components.stc_standard_error * 1000., components.stc_target_standard_error * 1000.,
            components.stc_target_met)
    result = driver._finish(
        state, with_grad=with_grad, include_hf=include_hf,
        uncertainty_label='MP2 baseline standard error')
    if not with_grad and include_hf:
        result = result + state['mf'].e_tot
    if return_components:
        return (*result, components) if with_grad else (result, components)
    return result


def _run(initializer, worker_initializer, comm, *, checkpoint_dir, resume,
         parallel_scf_jk=True, scf_worker_initializer=None, **options):
    if comm is not None and comm.Get_size() > 1:
        from ._mpi_ccsd import _run_mpi
        def check_options():
            if checkpoint_dir is not None or resume:
                raise NotImplementedError('CC progress checkpoints currently require serial execution')
        driver._root_call(comm, comm.Get_rank(), check_options, 'CC checkpoint option validation')
        return _run_mpi(initializer, worker_initializer, comm,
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


@memory_calculation
def kernel(mf, static=None, *, baseline_controls=None, matrix_controls=None, mp2_grid=None,
           ccsd_t=False, triples_controls=None, verbose_imp=0, include_hf=False,
           return_components=False,
           merge_identical=True, comm=None,
           checkpoint_dir=None, resume=False, parallel_scf_jk=True, vvvv_direct=False,
           cc_solver='deterministic', stc_cc_controls=None, correlation_auxbasis=None,
           lis_aux_svd_tol=None, mp2_aux_svd_tol=1e-3):
    """Return correlation energy, or total energy with ``include_hf=True``.

    Selections with ``baseline_kind='global'`` use full-active-space MP2 plus
    local CCSD(T)-MP2 corrections, without weak-pair completion. Global MP2 is
    controlled by ``baseline_controls`` and uses the saved Laplace grid.
    Stochastic baseline uncertainty is returned as ``baseline_standard_error``
    in components; gradients replay the sampled products in the scalar solver.
    Its factors are not compressed by ``mp2_aux_svd_tol``. V matrices are
    deterministic, require this baseline, and have no MP2 energy contribution.

    ``correlation_auxbasis`` selects global/local MP2, LIS matrices and CC fitting; HF/Fock
    retain the SCF fit. Use the same basis for selection and execution.
    ``lis_aux_svd_tol`` compresses only LIS auxiliary factors with the strict
    squared-singular-value cutoff ``s**2 > tol``. It defaults to ``None``
    (disabled); pass a positive threshold to enable it. Zero also disables it.
    ``mp2_aux_svd_tol=1e-3`` independently compresses ED OV factors before
    MP2 and D/W/V selection; ``None`` or zero disables it. LIS NAF continues
    to use the original auxiliary basis, independently of the ED NAF basis.
    Weak-pair screening is unchanged; completion applies to domain baselines. LIS compression
    diagnostics are included in each fragment's ``auxiliary_compression``.
    ``return_components=True`` returns ``(energy, CCSDComponents)``. With W,
    strong-domain MP2 energy is read directly from its traces, in deterministic
    and stochastic modes. With D, the matrix provider computes MP2 explicitly
    from amplitudes and bare integrals. Matrix controls set the provider's
    precision; D's ``energy_tolerance`` controls its separate scalar sampling.
    Both combine energy and LIS derivatives in the same delayed reverse.
    ``mp2_grid=(roots, weights)`` supplies MP2/density quadrature and must match
    selection. ``None`` reuses the grid saved in the selections. The separately fitted
    (T) grids come from the saved selections. The domain MP2 baseline includes
    weak completion; the global baseline already covers all active pairs.
    With ``ccsd_t=True``, omitted ``triples_controls`` selects deterministic
    MRCC symmetric half-Laplace triples (2024+ spin expression).
    It shares one connected numerator and its adjoint per quadrature point.
    Individual fragment energies generally differ between partitions; the
    whole-space energy agrees for identical spaces/amplitudes. Stochastic
    evaluation currently supports only the asymmetric partition and requires
    integer ``nsamples >= 2``. A positive
    ``energy_tolerance`` targets the total triples energy SE in Hartree and
    divides variance according to ``variance_allocation``. ``occupied_count``
    uses each physical fragment's occupied targets divided by all active
    occupied orbitals; it is required by
    the deferred LIS pipeline. The legacy ``mp2_energy`` allocation uses saved
    absolute MP2 fragment energies; ``fragment_energies`` overrides those
    proxies. In the smooth path, ``pilot_samples`` defaults to 10000 per
    point and determines independent production counts.
    Omitted/zero tolerance uses fixed production counts.
    Every physical fragment contributes a correction to the selected MP2 baseline.
    Deterministic fragment RCCSD uses the in-memory PySCF/NumPy CPU path by
    default. Set ``pyscfad_dfccsd_native=False`` for the JAX reference path;
    ``vvvv_direct=False`` (default) caches the virtual ladder when it fits
    within 60% of remaining total memory, for both backends. ``True`` skips
    that cache and contracts resident DF factors in blocks. Native caches
    use PySCF's packed layout and live only for each host solve.
    Multi-rank calls distribute complete correlation groups and their
    fragment-local LIS selections. Shared preparation uses distributed DF J/K by default.
    Each rank must supply a matching MF skeleton; preceding SCF is caller-owned.
    ``parallel_scf_jk=True`` also distributes common-preparation DF J/K work. Serial and
    single-rank calls keep their existing behavior.

    ``cc_solver='stc'`` selects the experimental external ``stc_cc_jax``
    amplitude solver; ``stc_cc_controls`` contains its sampling/localization
    settings (unsuffixed energy fields: Hartree; explicit ``*_mEh`` aliases:
    millihartree). All other stages retain their independent controls.
    STC defaults to ``localize=True, df_rotations=True, shared_local_frame=True``: differentiable
    averaged amplitudes, projected CCSD energy and smooth triples use one fixed
    private joint DF frame with consistently transformed integrals and projector.
    ``df_rotations=False`` restores Boys-only localization; ``localize=False``
    keeps the supplied orbital and auxiliary frames.
    Triples then requires a smooth selection. ``shared_local_frame=False``
    restores amplitude backrotation to the original LIS basis. Fragment CC
    diagnostics are separate from triples and baseline uncertainty. The default
    deterministic solver does not import the optional dependency.
    ``stc_cc_controls['energy_tolerance_mEh']`` enables independent complete-solve
    replicas, allocating equal variance across the globally selected physical LIS.
    Independent pilots choose a fixed production count per LIS. Returned energies
    and response cotangents are production means; ``components.stc_standard_error``
    is their empirical combined SE. Baseline, matrices and triples contractions
    must be deterministic. This SE excludes iteration/approximation bias and does
    not bound forces; cap/unmet-target diagnostics remain explicit.
    """
    if resume and (comm is None or comm.Get_size() == 1):
        from ._ccsd_restart_reference import prepare_resume
        resume = prepare_resume(checkpoint_dir, resume)
        if resume and static is None:
            static = load_static_selections(checkpoint_dir, mf.mol)
    def initialize():
        solver_options = _cc_solver_options(cc_solver, stc_cc_controls, lis_aux_svd_tol)
        triples = normalize_triples_controls(triples_controls, ccsd_t=ccsd_t)
        selected = static
        if resume and checkpoint_dir is not None:
            from ._ccsd_restart_reference import resume_selections
            selected = resume_selections(checkpoint_dir, selected)
        baseline, matrix = _validate_run(selected, baseline_controls, matrix_controls, mp2_grid)
        indices = _all_fragment_indices(selected)
        _stc_precision.validate_stages(solver_options.get('stc_cc_controls'), baseline, matrix, triples)
        _stc_precision.validate_seed_independence(solver_options.get('stc_cc_controls'), indices)
        triples = _allocate_triples_controls(triples, len(indices), static=selected, indices=indices)
        if any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(mf)):
            raise TypeError('STC CC kernel is forward-only; use value_and_grad')
        validate_selection_basis(mf, selected, correlation_auxbasis)
        boys_options = _resume_boys_options(checkpoint_dir, mf, selected) if resume else {}
        state = driver._initialize(mf, selected.mp2_static, baseline, with_grad=False,
                                   mp2_aux_svd_tol=mp2_aux_svd_tol,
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
                   cc_solver='deterministic', stc_cc_controls=None, correlation_auxbasis=None,
                   lis_aux_svd_tol=None, mp2_aux_svd_tol=1e-3):
    """Return ``(energy, mol_bar)``; ``mol_bar.coords`` is a nuclear gradient.

    ``mp2_aux_svd_tol=1e-3`` includes the fixed-rank ED NAF subspace response.
    MP2/W seeds are accumulated before this response and the single ED VJP.
    ``correlation_auxbasis`` follows :func:`kernel`; ``build_static`` inherits
    it on its detached reference. The live SCF DF object remains unchanged.
    ``lis_aux_svd_tol`` defaults to ``None`` (disabled) and follows :func:`kernel`,
    including the response of the retained auxiliary subspace at its fixed rank.
    Pass ``None`` or zero to disable compression.
    Include HF once with ``include_hf=True``. Append ``CCSDComponents`` with
    ``return_components=True``. A force is the negated coordinate gradient.
    ``build_static(mf)`` may select ranks once on the detached SCF reference.
    Common-data and implicit SCF response are accumulated once.
    ``triples_controls`` has the same independent sampling semantics as in
    :func:`kernel`; the reported triples SE estimates energy uncertainty only.
    ``vvvv_direct`` has the memory/performance semantics of :func:`kernel`.
    Multi-rank calls distribute complete correlation groups, including fragment-local
    fragment-local LIS selection. The default ``parallel_scf_jk=True``
    also distributes DF J/K work in SCF, common
    preparation and their coordinate pullbacks. Worker ``build_mf`` must accept
    ``mo_coeff_init``, ``mo_energy_init``, ``mo_occ_init`` and ``e_tot_init``,
    adopt these values and skip SCF. An attached out-of-core CDERI source
    must be available on every rank. ``parallel_scf_jk=False`` retains
    root-only SCF and shared response. All root-owned calls use the same
    DF geometry fusion, response caching, opt-in resident DF buffer and
    BLAS-controller scopes as the MP2 driver;
    the complete SCF pullback must reach its DF producer. See
    README_SERIAL_DF_SCF.md for activation and prebuilt-factor ownership.

    ``cc_solver`` and ``stc_cc_controls`` match :func:`kernel`. STC response
    uses its stochastic Lambda solve at the averaged amplitudes; energy-error
    controls do not bound nuclear-gradient errors. Physical domain/LIS response
    remains active, including the original fragment projector.
    """
    if resume and (comm is None or comm.Get_size() == 1):
        from ._ccsd_restart_reference import prepare_resume
        resume = prepare_resume(checkpoint_dir, resume)
        if resume and static is None and build_static is None:
            static = load_static_selections(checkpoint_dir, mol)
    def initialize():
        solver_options = _cc_solver_options(cc_solver, stc_cc_controls, lis_aux_svd_tol)
        triples = normalize_triples_controls(triples_controls, ccsd_t=ccsd_t)
        driver._coordinate_only(mol)
        prechecked_indices = None
        if build_static is not None:
            if static is not None:
                raise ValueError('supply either static or build_static, not both')
            if not callable(build_static):
                raise TypeError('build_static must be callable')
        else:
            early_baseline, early_matrix = _validate_run(static, baseline_controls, matrix_controls, mp2_grid)
            _stc_precision.validate_stages(solver_options.get('stc_cc_controls'), early_baseline, early_matrix, triples)
            if _stc_precision.enabled(solver_options.get('stc_cc_controls')):
                prechecked_indices = _all_fragment_indices(static)
                _stc_precision.validate_seed_independence(solver_options['stc_cc_controls'], prechecked_indices)
        local_response = driver._root_owned_scf_response(comm, parallel_scf_jk)
        with resource_profile.section('stc.domain.scf'):
            mf, scf_pullback = driver._initialize_scf(
                mol, build_mf, combine_df=local_response, share_scf_data=True)
            if resource_profile.enabled():
                jax.block_until_ready(mf)
        if local_response:
            scf_pullback = driver._serial_scf_pullback(scf_pullback)
        selected = static
        scf_data = getattr(scf_pullback, 'scf_data', None)
        scf_data_pullback = prepared_domain = None
        if build_static is not None:
            selected, scf_data, scf_data_pullback, prepared_domain = driver._select_domain_reference(
                mf, build_static, reuse_weak=not resume,
                scf_data=scf_data,
                **basis_kwargs(correlation_auxbasis))
        if resume and checkpoint_dir is not None:
            from ._ccsd_restart_reference import resume_selections
            selected = resume_selections(checkpoint_dir, selected)
            # Rebuild against the saved Boys anchors and quadratures. Never
            # apply stored cotangents to a newly selected orbital frame.
            prepared_domain = None
        validate_selection_basis(mf, selected, correlation_auxbasis)
        baseline, matrix = _validate_run(selected, baseline_controls, matrix_controls, mp2_grid)
        indices = (_all_fragment_indices(selected)
                   if prechecked_indices is None else prechecked_indices)
        _stc_precision.validate_stages(solver_options.get('stc_cc_controls'), baseline, matrix, triples)
        if build_static is not None:
            _stc_precision.validate_seed_independence(solver_options.get('stc_cc_controls'), indices)
        triples = _allocate_triples_controls(triples, len(indices), static=selected, indices=indices)
        boys_options = _resume_boys_options(checkpoint_dir, mf, selected) if resume else {}
        state = driver._initialize(mf, selected.mp2_static, baseline, with_grad=True,
                                   mp2_aux_svd_tol=mp2_aux_svd_tol,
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
        driver._coordinate_only(mol)
        return build_mf(mol, **{name + '_init': value for name, value in canonical.items()})

    def initialize_scf_worker():
        nao = mol.nao
        occupation = numpy.zeros(nao)
        occupation[:mol.nelectron // 2] = 2.0
        return initialize_worker({
            'mo_coeff': numpy.eye(nao), 'mo_energy': numpy.zeros(nao),
            'mo_occ': occupation, 'e_tot': numpy.asarray(0.0),
        })

    return _run(initialize, initialize_worker, comm, with_grad=True, include_hf=include_hf,
                merge_identical=merge_identical, verbose_imp=verbose_imp,
                ccsd_t=ccsd_t, return_components=return_components,
                vvvv_direct=vvvv_direct,

                checkpoint_dir=checkpoint_dir, resume=resume,
                parallel_scf_jk=parallel_scf_jk,
                scf_worker_initializer=initialize_scf_worker)
