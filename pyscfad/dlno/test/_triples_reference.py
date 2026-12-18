"""Small six-index JAX reference for the symmetric triples energy and response."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np


@jax.custom_jvp
def symmetric_exp(matrix):
    values, vectors = jnp.linalg.eigh((matrix + matrix.T) / 2)
    return (vectors * jnp.exp(values)) @ vectors.T


@symmetric_exp.defjvp
def _exp_jvp(primals, tangents):
    (matrix,), (direction,) = primals, tangents
    values, vectors = jnp.linalg.eigh((matrix + matrix.T) / 2)
    distance = jnp.abs(values[:, None] - values[None, :])
    safe = jnp.where(distance > 1e-7, distance, 1.)
    ratio = jnp.where(distance > 1e-7, jnp.expm1(distance) / safe,
                      1 + distance / 2 + distance**2 / 6 + distance**3 / 24)
    divided_difference = jnp.exp(jnp.minimum(values[:, None], values[None, :])) * ratio
    rotated = vectors.T @ ((direction + direction.T) / 2) @ vectors
    result = (vectors * jnp.exp(values)) @ vectors.T
    return result, vectors @ (divided_difference * rotated) @ vectors.T


def transform(tensor, matrices):
    for axis, matrix in enumerate(matrices):
        tensor = jnp.moveaxis(jnp.tensordot(matrix, tensor, axes=(1, axis)), 0, axis)
    return tensor


def fixture(selected=2, *, degenerate=False):
    rng = np.random.default_rng(382)
    no, nv = 3, 4
    shapes = ((no, nv), (no, no, nv, nv), (no, nv, nv, nv),
              (no, nv, no, no), (no, nv, no, nv), (no, nv))
    arrays = tuple(rng.normal(scale=.1, size=shape) for shape in shapes)
    eo = np.array([-1.2, -.8, -.4])
    ev = np.array([.3, .7, 1.1, 1.6])
    if degenerate:
        eo[:], ev[:] = -.7, .8
    qo = np.linalg.qr(rng.normal(size=(no, no)))[0]
    qv = np.linalg.qr(rng.normal(size=(nv, nv)))[0]
    project = np.eye(no) if selected == no else rng.normal(size=(no, selected))
    return arrays + ((qo * eo) @ qo.T, (qv * ev) @ qv.T, project)


def reference(inputs, node):
    """Form the full triples tensors, then dress their external legs."""
    t1, t2, gv, go, gg, fov, foo, fvv, project = inputs
    raw = (jnp.einsum('iabf,kjcf->ijkabc', gv, t2)
           - jnp.einsum('iajm,mkbc->ijkabc', go, t2))
    singles = (jnp.einsum('iajb,kc->ijkabc', gg, t1)
               + jnp.einsum('ijab,kc->ijkabc', t2, fov))
    permutations = [(*p, *(i + 3 for i in p)) for p in itertools.permutations(range(3))]
    w = sum(raw.transpose(p) for p in permutations)
    disconnected = sum(singles.transpose(p) for p in permutations)
    o = symmetric_exp(node * foo / 2)
    v = symmetric_exp(-node * fvv / 2)
    axes = (project.T @ o, o, o, v, v, v)
    z = transform(w + .5 * disconnected, axes)
    w = transform(w, axes)
    # Virtual spin permutations commute with the occupied projection.
    z = (4*z + z.transpose(0, 1, 2, 4, 5, 3) + z.transpose(0, 1, 2, 5, 3, 4)
         - 2*(z.transpose(0, 1, 2, 3, 5, 4) + z.transpose(0, 1, 2, 4, 3, 5)
              + z.transpose(0, 1, 2, 5, 4, 3)))
    return -jnp.sum(w * z) / 3
