"""Fixture tests for analysis/router_three_way.py: the agreement rule, the tier assignment, the
cumulative operating points, and the identity between C2 (gold variant) and the Gold-first hybrid.
Synthetic frames only; no result files are read."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'analysis'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_three_way as rt  # noqa: E402


def test_agree_decimal_within_five_percent_symmetric():
    a = ['100', '100', '0', '10', '0', '0']
    b = ['104.9', '105.1', '0', None, '0.001', '0.5']
    t = ['decimal'] * 6
    # one side exactly zero: an absolute band applies, so a near-zero pair agrees and a far one does not
    assert rt.agree(a, b, t).tolist() == [True, False, True, False, True, False]
    # symmetric: each must sit inside the other's 5 percent band, so the order of the arms does not matter
    assert rt.agree(b[:2], a[:2], t[:2]).tolist() == rt.agree(a[:2], b[:2], t[:2]).tolist()


def test_agree_integer_exact_and_dates_as_strings():
    a = ['7', '7', '2021-09-08', '4w3d', '4w3d']
    b = ['7.0', '8', '2021-09-08', '4w3d ', '4w2d']
    t = ['integer', 'integer', 'date', 'date', 'date']
    assert rt.agree(a, b, t).tolist() == [True, False, True, True, False]


def _rows(n_cov=2, n_unc=4, seed=42):
    ids = [f'c{i}' for i in range(n_cov)] + [f'u{i}' for i in range(n_unc)]
    calc = ['covered'] * n_cov + ['uncovered'] * n_unc
    base = dict(id=ids, seed=[seed] * len(ids), calculator_name=calc, output_type=['decimal'] * len(ids))
    return ids[:n_cov], base


def test_tiers_follow_the_policy():
    cov, base = _rows()
    # uncovered rows: valid+agree, valid+disagree, invalid, valid+agree-but-wrong
    e4 = pd.DataFrame({**base, 'is_correct': [True, False, True, True, False, False], 'valid': [True, True, True, True, False, True],
                       'normalized_prediction': ['1', '1', '10', '10', None, '5'], 'llm_call_count': [1] * 6})
    a3 = pd.DataFrame({**base, 'is_correct': [True, True, True, False, True, False], 'normalized_prediction': ['1', '1', '10', '20', '3', '5'],
                       'llm_call_count': [1] * 6})
    r = rt.assemble(e4, a3, None, set(cov), 'gold')
    assert r.tier.tolist() == ['T0', 'T0', 'T1', 'T2', 'T3', 'T1']
    # covered rows are the library's, correct by construction, whatever the program did
    assert r.tier_correct.tolist()[:2] == [True, True]
    # T1 and T2 answer with the program; T3 falls back to arithmetic only at C3
    assert r.tier_correct.tolist()[2:] == [True, True, True, False]
    # two calls for every uncovered case, none for the library
    assert r.calls.tolist() == [0, 0, 2, 2, 2, 2]


def test_operating_points_are_cumulative_and_c2_matches_gold_first():
    cov, base = _rows()
    e4 = pd.DataFrame({**base, 'is_correct': [True, False, True, True, False, False], 'valid': [True, True, True, True, False, True],
                       'normalized_prediction': ['1', '1', '10', '10', None, '5'], 'llm_call_count': [1] * 6})
    a3 = pd.DataFrame({**base, 'is_correct': [True, True, True, False, True, False], 'normalized_prediction': ['1', '1', '10', '20', '3', '5'],
                       'llm_call_count': [1] * 6})
    r = rt.assemble(e4, a3, None, set(cov), 'gold')
    pts = pd.DataFrame(rt.operating_points(r, 'fam', 'gold'))
    cov_pct = pts.coverage_pct.tolist()
    assert cov_pct == sorted(cov_pct) and cov_pct[-1] == 100.0
    c2 = pts[pts.point == 'C2'].iloc[0]
    gold_first = (r.covered | r.prog_correct).mean() * 100
    assert c2.full_acc == pytest.approx(round(gold_first, 2), abs=1e-9)
    # abstaining at C2 can only lower full-set accuracy relative to C3 when the fallback is right
    c3 = pts[pts.point == 'C3'].iloc[0]
    assert c3.full_acc >= c2.full_acc


def test_extract_variant_falls_through_where_the_library_abstains():
    cov, base = _rows()
    e4 = pd.DataFrame({**base, 'is_correct': [True] * 6, 'valid': [True] * 6, 'normalized_prediction': ['1'] * 6, 'llm_call_count': [1] * 6})
    a3 = pd.DataFrame({**base, 'is_correct': [True] * 6, 'normalized_prediction': ['1'] * 6, 'llm_call_count': [1] * 6})
    a5 = pd.DataFrame({**base, 'is_correct': [True, False, False, False, False, False], 'valid': [True, False, False, False, False, False],
                       'llm_call_count': [1, 1, 0, 0, 0, 0]})
    r = rt.assemble(e4, a3, a5, set(cov), 'extract')
    assert r.tier.tolist()[:2] == ['T0', 'T1']   # the second covered case was not answered by the library
    assert r.calls.tolist()[:2] == [1, 3]        # library call, then program and arithmetic


def test_cluster_ci_brackets_the_point_estimate_and_is_deterministic():
    rng = np.random.default_rng(1)
    calc = np.repeat([f'k{i}' for i in range(10)], 20)
    answered = np.ones(200, bool); correct = rng.random(200) < 0.8
    lo, hi = rt.cluster_ci(answered, correct, calc, draws=2000)
    assert lo <= correct.mean() <= hi
    assert (lo, hi) == rt.cluster_ci(answered, correct, calc, draws=2000)


def test_seed_consistency_is_leave_one_out():
    e4 = pd.DataFrame(dict(id=['x'] * 3, seed=[1, 2, 3], output_type=['decimal'] * 3,
                           normalized_prediction=['10', '10', '20'], valid=[True, True, True]))
    c = rt.seed_consistency(e4).set_index('seed').n_other_agree
    assert c.tolist() == [1, 1, 0]          # seeds 1 and 2 agree with each other, 3 with nobody
    e4.loc[1, 'valid'] = False
    c = rt.seed_consistency(e4).set_index('seed').n_other_agree
    assert c.tolist() == [0, 0, 0]          # an invalid answer never agrees


def test_risk_coverage_is_cumulative_and_ends_at_full_coverage():
    cov, base = _rows()
    e4 = pd.DataFrame({**base, 'is_correct': [True, False, True, True, False, False], 'valid': [True, True, True, True, False, True],
                       'normalized_prediction': ['1', '1', '10', '10', None, '5'], 'llm_call_count': [1] * 6})
    a3 = pd.DataFrame({**base, 'is_correct': [True, True, True, False, True, False], 'normalized_prediction': ['1', '1', '10', '20', '3', '5'],
                       'llm_call_count': [1] * 6})
    r = rt.assemble(e4, a3, None, set(cov), 'gold')
    curve = pd.DataFrame(rt.risk_coverage(r, rt.seed_consistency(e4), 'fam', 'gold'))
    assert curve.coverage_pct.is_monotonic_increasing and curve.coverage_pct.iloc[-1] == 100.0
    assert curve.rows_added.sum() == len(r)


def test_agree_integer_half_points_never_round_together():
    # Wells' Criteria for PE is labelled integer but steps by 0.5; round-half-to-even would send both
    # 1.5 (low risk) and 2.5 (moderate risk) to 2 and call them agreement
    a = ['2.5', '1.5', '2.4', '2', '4.5', '0']
    b = ['1.5', '2.5', '2', '2.4', '4.5', '0.0']
    assert rt.agree(a, b, ['integer'] * 6).tolist() == [False, False, False, False, True, True]


def test_wells_half_point_disagreement_lands_in_t2():
    ids = ['w1', 'w2']
    base = dict(id=ids, seed=[42, 42], calculator_name=["Wells' Criteria for Pulmonary Embolism"] * 2, output_type=['integer'] * 2)
    e4 = pd.DataFrame({**base, 'is_correct': [False, True], 'valid': [True, True], 'normalized_prediction': ['2.5', '1.5'], 'llm_call_count': [1, 1]})
    a3 = pd.DataFrame({**base, 'is_correct': [True, True], 'normalized_prediction': ['1.5', '1.5'], 'llm_call_count': [1, 1]})
    r = rt.assemble(e4, a3, None, set(), 'gold')
    assert r.tier.tolist() == ['T2', 'T1']


def test_extract_merge_with_missing_rows_raises_no_future_warning():
    import warnings
    cov, base = _rows()
    e4 = pd.DataFrame({**base, 'is_correct': [True] * 6, 'valid': [True] * 6, 'normalized_prediction': ['1'] * 6, 'llm_call_count': [1] * 6})
    a3 = pd.DataFrame({**base, 'is_correct': [True] * 6, 'normalized_prediction': ['1'] * 6, 'llm_call_count': [1] * 6})
    # A5 has a row for the first covered case only, so the left merge leaves NaN in object columns
    a5 = pd.DataFrame(dict(id=[cov[0]], seed=[42], is_correct=[True], valid=[True], llm_call_count=[1]))
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        r = rt.assemble(e4, a3, a5, set(cov), 'extract')
    assert r.lib_answers.dtype == bool and r.lib_answers.tolist() == [True] + [False] * 5
    assert r.tier.tolist()[:2] == ['T0', 'T1']


def test_router_runs_on_every_labelled_checkpoint_with_a5(tmp_path, monkeypatch):
    from formulate_failure_buckets import ARM_METHODS
    monkeypatch.chdir(tmp_path)
    for fam, arms in (('qwen', ('E4', 'A3', 'A5')), ('llama', ('E4', 'A3')), ('gptoss', ('E4', 'A3', 'A5'))):
        for arm in arms:
            d = tmp_path / rt.root(fam) / arm / 'test' / 'p' / 'free_text' / ARM_METHODS[arm] / 'model' / 'all'
            d.mkdir(parents=True)
            (d / 'results_20260101_000000_s42.csv').write_text('id\n')
    assert rt.families_with_a5() == ['qwen']          # llama has no A5, gpt-oss-120b is not in LABELS
    assert set(rt.FAMS) <= set(rt.LABELS) and len(rt.LABELS) == 9
