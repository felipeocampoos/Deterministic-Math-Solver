"""The router figure reads its coordinates from the committed CSVs and nothing else (#180)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL / 'analysis'))
pytest.importorskip('matplotlib')
import build_router_figure as brf  # noqa: E402

EXP = EVAL / 'output' / 'experiments'
pytestmark = pytest.mark.skipif(not (EXP / 'router' / 'router_risk_coverage.csv').exists(), reason='router CSVs not checked out')


def test_points_are_the_csv_values():
    pts = pd.read_csv(EXP / 'router' / 'router_operating_points.csv')
    arms = pd.read_csv(EXP / 'cross_family' / 'gap_decomposition.csv').set_index('family')
    for fam in brf.FAMS:
        d = brf.panel_data(fam, EXP)
        row = pts[(pts.family == fam) & (pts.variant == 'gold')].set_index('point')
        assert set(d['points']) == {'C0', 'C1', 'C2', 'C3'}
        assert d['points']['C1'] == (row.coverage_pct['C1'], row.selective_acc['C1'])
        assert d['curve'][-1] == d['points']['C3'] and d['curve'][0] == d['points']['C0']   # the curve starts at C0 and ends at C3
        assert d['program'] == (round(100 - arms.no_value_pct[fam], 2), arms.e4_acc_on_valid[fam])
        assert d['arithmetic'] == (100.0, arms.a3_acc[fam])


def test_figure_builds(tmp_path):
    out = brf.build(tmp_path / 'router.pdf', EXP)
    assert out.exists() and out.stat().st_size > 5000
