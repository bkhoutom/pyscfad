"""New-plan defaults and historical checkpoint settings stay independent."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pyscfad.dlno_stc import ccsd, _restart
from pyscfad.dlno_stc.lis import LISSelections


@pytest.mark.parametrize('options, kind, sequential', [
    ({}, 'D', True),
    ({'sequential_virtual': False}, 'D', False),
    ({'matrix_kind': 'W'}, 'W', False),
    ({'matrix_kind': 'W', 'sequential_virtual': True}, 'W', True),
    ({'matrix_kind': 'V', 'baseline_kind': 'global'}, 'V', False),
])
def test_new_selection_defaults_and_explicit_methods(options, kind, sequential):
    # Selection records settings without needing an SCF or matrix evaluation.
    domains = SimpleNamespace(fragments=(None,), physical_groups=((0,),),
                              boys_grouping='singleton',
                              mp2_grid=(np.array([0.1]), np.array([0.2])),
                              mp2_grid_diagnostics={})
    plan = ccsd.build_static_selections(None, domains, thresh_occ=1e-5,
                                       thresh_vir=1e-6, **options)
    assert plan.lis_static.matrix_kind == kind
    assert plan.lis_static.sequential_virtual is sequential
    assert plan.lis_static.thresh_occ == 1e-5
    assert plan.lis_static.thresh_vir == 1e-6


def test_old_checkpoint_defaults_and_new_method_roundtrip():
    old = LISSelections(None, 1e-5, 1e-6, 1e-6, ())
    encoded = _restart._encode_value(old)
    assert not {'matrix_kind', 'sequential_virtual'} & dict(encoded['fields']).keys()
    restored = _restart._decode_value(encoded, None)
    assert restored.matrix_kind == 'W'
    assert restored.sequential_virtual is False
    new = replace(old, matrix_kind='D', sequential_virtual=True)
    restored_new = _restart._decode_value(_restart._encode_value(new), None)
    assert restored_new.matrix_kind == 'D'
    assert restored_new.sequential_virtual is True
    assert _restart.scientific_digest(new) != _restart.scientific_digest(old)
