"""Scientific interfaces used by the deterministic domain drivers."""

import numpy as np
import pytest


def test_mp2_and_triples_grids_use_their_own_denominators():
    from pyscfad.dlno import _mp2_triples_quadrature as grids

    occ = np.array([-1., -.6])
    vir = np.array([.2, .7])
    (roots, weights), mp2 = grids.build_mp2_grid(occ, vir)
    nodes, factors, triples = grids.build_triples_grid(occ, vir)
    np.testing.assert_allclose(mp2['denominator_bounds'], [1.6, 3.4])
    np.testing.assert_allclose(triples['denominator_bounds'], [2.4, 5.1])
    for x, w, lower, upper in ((roots, weights, 1.6, 3.4), (nodes, factors, 2.4, 5.1)):
        delta = np.linspace(lower, upper, 21)
        np.testing.assert_allclose(np.exp(-np.outer(delta, x)) @ w, 1 / delta, rtol=1e-4)


@pytest.mark.parametrize('kind', ['D', 'W'])
def test_batched_density_energy_agrees_with_domain_mp2(kind):
    from pyscfad.dlno import _native_mp2, domain_mp2, lis_densities

    if not _native_mp2.available():
        pytest.skip('requires deterministic MP2/D/W kernels')
    # Disjoint auxiliary supports give two independent excitations.
    # At zero quadrature time their energies are -weight * B**4.
    factors = np.zeros((2, 2, 2))
    factors[0, 0, 0], factors[1, 1, 1] = .5, .25
    inputs = dict(foo=-np.eye(2), fvv=np.eye(2), B=factors)
    metadata = dict(fragment_id=0, target_indices=(0, 1))
    options = dict(threads=1, laplace_roots=[0.], laplace_weights=[.25])
    scalar = domain_mp2.solve(inputs, metadata, options, with_grad=False)
    selected = lis_densities.solve_matrices(
        inputs, metadata, dict(options, target_batch_size=2), matrix_kind=kind)
    assert scalar['energy'] == selected['energy'] == -.25 * (.5**4 + .25**4)
