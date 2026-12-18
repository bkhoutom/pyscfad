"""Boys targets share storage and retain their checkpoint and response paths."""

from dataclasses import fields

import jax
import numpy as np

from pyscfad.dlno._selection import FragmentDomainSelection
from pyscfad.dlno.domain_orbitals import DomainData, TargetOccupiedData
from pyscfad.dlno.lis import FragmentLIS
from pyscfad.dlno.weak_pairs import _host_products


def test_boys_target_response_preserves_pytree_keys():
    overlap = np.array([[1., .2], [.2, 1.]])
    target = np.array([[.6], [.8]])
    common = DomainData(
        s1e=overlap, fock=None, occupied_coeff=None, virtual_coeff=None,
        occupied_energy=None, virtual_energy=None, iao_coeff=target,
        pao_coeff=np.eye(2),
        fragment_occupied_data=(TargetOccupiedData(iao_coeff=target),),
    )
    assert common.boys_coeff is target
    assert common.fragment_occupied_data[0].boys_coeff is target
    paths = [jax.tree_util.keystr(path) for path, _ in
             jax.tree_util.tree_leaves_with_path(common)]
    assert paths == ['.s1e', '.iao_coeff', '.pao_coeff',
                     '.fragment_occupied_data[0].iao_coeff']

    products, reverse = _host_products(common)
    np.testing.assert_allclose(products.occupied[0], overlap @ target)
    seed = np.array([[.1], [.4]])
    bar = jax.tree.map(np.zeros_like, products)._replace(occupied=(seed,))
    common_bar, = reverse.pullback(bar)
    np.testing.assert_allclose(common_bar.fragment_occupied_data[0].boys_coeff,
                               overlap.T @ seed)


def test_boys_names_read_legacy_fragment_fields():
    indices = np.array([2])
    coeff = np.eye(3)[:, indices]
    # Reconstruct the two records using only their serialized field names.
    selection = dict.fromkeys(field.name for field in fields(FragmentDomainSelection))
    selection['iao_indices'] = indices
    lis = dict.fromkeys(field.name for field in fields(FragmentLIS))
    lis['fragment_iao_coeff'] = coeff
    assert FragmentDomainSelection(**selection).boys_indices is indices
    assert FragmentLIS(**lis).fragment_boys_coeff is coeff
