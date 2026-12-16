"""Small checks for the per-point triples DF pullback."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pyscfad.dlno_stc import _triples_bars
from pyscfad.dlno_stc.smooth_triples import make_solver
from pyscfad.lno.ccsd import _ChemistsERIs


def _inputs():
    rng = np.random.default_rng(917)
    shapes = ((2, 3), (2, 2, 3, 3), (5, 2, 3), (5, 2, 2), (5, 6),
              (2, 3), (2, 2), (3, 3), (2, 1))
    return tuple(rng.normal(scale=.2, size=shape) for shape in shapes)


def test_tiled_accumulation_uses_only_factor_sized_integral_bars(monkeypatch):
    monkeypatch.setattr(_triples_bars, '_TILE_BYTES', 8 * 15 * 4)
    x = _inputs()
    lov, loo, lvv = x[2:5]
    rng = np.random.default_rng(13)
    gv, go, gg = (rng.normal(size=shape) for shape in
                  ((2, 3, 3, 3), (2, 3, 2, 2), (2, 3, 2, 3)))
    point = (*x[:2], gv, go, gg, *x[5:])
    bars = _triples_bars.TriplesBars(point, x[2:5])
    assert [v.shape for v in bars.values] == [v.shape for v in x]
    bars.add(point)
    bars.add(point)
    i, j = np.tril_indices(3)
    packed = gv[..., i, j] + (i != j) * gv[..., j, i]
    dov = (np.einsum('Pq,iaq->Pia', lvv, packed)
           + np.einsum('Pjk,iajk->Pia', loo, go)
           + np.einsum('Pjb,iajb->Pia', lov, gg)
           + np.einsum('Pjb,jbia->Pia', lov, gg))
    doo = np.einsum('Pia,iajk->Pjk', lov, go)
    dvv = np.einsum('Pia,iaq->Pq', lov, packed)
    for actual, expected in zip(bars.values, (*x[:2], dov, doo, dvv, *x[5:])):
        np.testing.assert_allclose(actual, 2 * expected, atol=1e-13)


@pytest.mark.parametrize('mode', ['deterministic', 'stochastic'])
def test_cached_df_gradient_matches_independent_integral_vjp(mode, monkeypatch):
    if mode == 'stochastic':
        pytest.importorskip('pyscfad.dlno_stc._stc_mp2')
    grid = (np.array([.12, .37]), np.array([.7, -.19]), {})
    controls = dict(mode=mode, nsamples=64, pilot_samples=16, global_seed=17)
    solver = make_solver(controls, grid, with_grad=True)
    routes = []
    original = _triples_bars.TriplesBars.add

    def observe(self, point):
        routes.append(self.factors is not None)
        original(self, point)

    monkeypatch.setattr(_triples_bars.TriplesBars, 'add', observe)

    def objective(x, direct):
        t1, t2, lov, loo, lvv, fov, foo, fvv, u = x
        eris = _ChemistsERIs() if direct else SimpleNamespace()
        eris.Lov, eris.Loo, eris.Lvv = lov, loo, lvv
        eris.fock = jnp.block([[foo - jnp.eye(2), fov], [fov.T, fvv + jnp.eye(3)]])
        eris.ovvv = jnp.einsum('Pia,Pq->iaq', lov, lvv)
        eris.ovoo = jnp.einsum('Pia,Pjk->iajk', lov, loo)
        eris.ovov = jnp.einsum('Pia,Pjb->iajb', lov, lov)
        return -1.7 * solver(None, eris, u.T, t1=t1, t2=t2)[0]

    inputs = tuple(map(jnp.asarray, _inputs()))
    actual = jax.value_and_grad(objective)(inputs, True)
    expected = jax.value_and_grad(objective)(inputs, False)
    assert routes == [True, True, False, False]
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-13)
