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
