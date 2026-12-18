"""Account for fused derivatives once, inside the measured solver call."""
from pyscfad.dlno.timings import summarize


def test_triples_response_is_fused_except_for_pullback_scaling():
    events = [
        dict(phase='solver.perturbative_triples', start_wall_s=1., end_wall_s=4.),
        dict(phase='dlno.triples.pullback_scale', start_wall_s=5., end_wall_s=5.1),
    ]
    report = summarize(events, started=0., ended=6., complete=True)
    totals = {r['direction']: r['wall_seconds'] for r in report['rows']
              if r['stage'] == 'CCSD(T)'}
    assert totals['Forward'] == 3.
    assert abs(totals['Reverse'] - .1) < 1e-12
    assert report['accounted_seconds'] == 6.
    assert 'sampling' not in ' '.join(report['notes'])


def test_matrix_timing_keeps_unsplit_work_when_native_details_are_missing():
    events = [
        dict(phase='dlno.cc.matrix_forward', start_wall_s=0., end_wall_s=3.),
        dict(phase='dlno.matrix.native_forward_timings', end_wall_s=2.),
        dict(phase='dlno.cc.matrix_pullback', start_wall_s=3., end_wall_s=8.),
        dict(phase='dlno.matrix.native_reverse_timings', end_wall_s=7.,
             details=dict(timings=dict(propagation_seconds=.5, amplitude_seconds=1.,
                                       reverse_seconds=2.))),
    ]
    report = summarize(events)
    totals = {(row['direction'], row['stage']): row['wall_seconds'] for row in report['rows']}
    assert report['native_split_unavailable'] == ['dlno.cc.matrix_forward']
    assert totals['Forward', 'MP2'] == 0.
    assert totals['Forward', 'Density matrix (W)'] == 3.
    assert totals['Reverse', 'MP2'] == 3.5
    assert totals['Reverse', 'Density matrix (W)'] == 1.5
    assert report['accounted_seconds'] == 8.
