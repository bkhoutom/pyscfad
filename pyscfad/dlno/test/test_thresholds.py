"""Threshold inputs, selection plans and archived deterministic cutoffs."""
from contextlib import closing
from dataclasses import asdict, replace

import pytest

from pyscfad import dlno, gto, scf
from pyscfad.dlno import _checkpoint, ccsd


@pytest.fixture(scope="module")
def mf():
    mol = gto.Mole(atom="H 0 0 0; H 0 0 .75; H 0 0 6; H 0 0 6.75",
                   basis="sto-3g", verbose=0)
    mol.build(trace_exp=False, trace_ctr_coeff=False)
    reference = scf.RHF(mol).density_fit()
    reference.chkfile = None
    reference.kernel()
    assert reference.converged
    return reference


def test_archived_bp_values_keep_their_checkpoint_identity():
    archived = dlno.BoysDomainThresholds(bp_occ=.985, bp_primary=.999, bp_ed=.9998,
                                         bp_pao=.98, ed_pao=.995, pair_energy=5e-6)
    current = dlno.BoysDomainThresholds(bpcompo=.985, bppdo=.999, bpedo=.9998,
                                        bppdv=.98, bpedv=.995, pair_energy=5e-6)
    assert current == archived == dlno.BoysDomainThresholds(**asdict(archived))
    assert current == dlno.BoysDomainThresholds(.985, .999, .9998, .98, pair_energy=5e-6)
    # Digest of the pre-preset default object, from release 3a27b3b5.
    assert _checkpoint.scientific_digest(current) == (
        "d1b12fdbdd577e0e8d3913ce7ce92c7af664278937c330ed65c149e7c9901d82")


@pytest.mark.parametrize("new, old, value", [
    ("bpcompo", "bp_occ", .96), ("bppdo", "bp_primary", .997),
    ("bpedo", "bp_ed", .9998), ("bppdv", "bp_pao", .94), ("bpedv", "ed_pao", .97),
])
def test_bp_aliases_share_one_value(new, old, value):
    settings = dlno.BoysDomainThresholds(**{new: value})
    assert getattr(settings, old) == getattr(settings, new) == value
    assert settings == dlno.BoysDomainThresholds(**{old: value})
    assert settings == dlno.BoysDomainThresholds(**{old: value, new: value})
    with pytest.raises(ValueError, match=new):
        dlno.BoysDomainThresholds(**{new: value, old: getattr(dlno.BoysDomainThresholds(), old)})


@pytest.mark.parametrize("preset, bpedo, pair_energy, occ, vir", [
    (None, .9999, 1e-5, 1e-5, 1e-6),
    ("Loose", .9999, 3e-5, 3e-5, 3e-6),
    ("Normal", .9999, 1e-5, 1e-5, 1e-6),
    ("Tight", .99995, 3e-6, 3e-6, 3e-7),
    ("vTight", .99999, 1e-6, 1e-6, 1e-7),
])
def test_domain_preset_flows_into_cc_selection(mf, preset, bpedo, pair_energy, occ, vir):
    options = {} if preset is None else {"preset": preset}
    domains = dlno.build_domain_selections(mf, frozen=0, **options)
    assert domains.thresholds == dlno.BoysDomainThresholds(
        bpcompo=.985, bppdo=.999, bpedo=bpedo, bppdv=.98, bpedv=.995,
        pair_energy=pair_energy)
    # Rebuilding a selection record must retain both LNO cutoffs.
    plan = ccsd.build_static_selections(mf, replace(domains), matrix_kind="D",
                                        sequential_virtual=True)
    assert (plan.lis_static.thresh_occ, plan.lis_static.thresh_vir) == (occ, vir)


def test_explicit_overrides_preserve_other_preset_values(mf):
    domains = dlno.build_domain_selections(
        mf, frozen=0, preset="tight", thresholds={"bp_ed": .99992, "pair_energy": 0})
    assert domains.thresholds.bpedo == .99992
    assert domains.thresholds.pair_energy == 0
    plan = ccsd.build_static_selections(mf, domains, lno_thresh_occ=0)
    assert (plan.lis_static.thresh_occ, plan.lis_static.thresh_vir) == (0, 3e-7)
    legacy = ccsd.build_static_selections(mf, domains, thresh_occ=0, thresh_vir=3e-7)
    assert _checkpoint.scientific_digest(plan) == _checkpoint.scientific_digest(legacy)
    with pytest.raises(ValueError, match="lno_thresh_vir"):
        ccsd.build_static_selections(mf, domains, lno_thresh_vir=1e-6, thresh_vir=0)


@pytest.mark.parametrize("keyword", ["bpedo", "bp_ed"])
def test_omitted_cutoff_inherits_preset_on_restart(mf, keyword, tmp_path):
    domains = dlno.build_domain_selections(
        mf, frozen=0, preset="Tight", thresholds={keyword: None})
    with closing(_checkpoint.RestartManager(
            tmp_path, method="dlno-test", scientific_payload={})) as store:
        store.save_static(domains)
        restored = store.load_static()
    assert restored.thresholds.bpedo == .99995
    plan = ccsd.build_static_selections(mf, restored)
    assert (plan.lis_static.lno_thresh_occ, plan.lis_static.lno_thresh_vir) == (3e-6, 3e-7)


def test_reject_unknown_preset_and_unrelated_keyword(mf):
    with pytest.raises(ValueError, match="preset"):
        dlno.build_domain_selections(mf, frozen=0, preset="tighter")
    with pytest.raises(TypeError):
        dlno.BoysDomainThresholds(wpairtol=1e-5)
