"""The Test-B router check (#179): the measured library tier and the T1 minus T2 gap."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL / 'analysis'))
import router_testb as rb  # noqa: E402
import router_three_way as rt  # noqa: E402


def _arm(ids, preds, correct, valid=True, calc=None, otype='decimal'):
    n = len(ids)
    return pd.DataFrame(dict(id=ids, seed=42, calculator_name=calc or ['k%d' % (i % 3) for i in range(n)], output_type=otype,
                             normalized_prediction=preds, is_correct=correct, valid=valid, llm_call_count=1.0))


def test_library_tier_is_measured_not_assumed():
    ids = ['a', 'b', 'c', 'd', 'e']
    e4 = _arm(ids, [1.0, 2.0, 3.0, 4.0, 5.0], [True, True, True, False, True])
    a3 = _arm(ids, [1.0, 2.0, 3.0, 9.0, 5.0], [True, True, True, False, True])
    # the library covers a, b, c: right on a, wrong on b, raises on c
    audit = pd.DataFrame(dict(id=['a', 'b', 'c'], lib_answers=[True, True, False], lib_correct=[True, False, False]))
    r = rb.assemble_testb(e4, a3, audit).set_index('id')
    assert list(r.tier) == ['T0', 'T0', 'T1', 'T2', 'T1']          # c falls through to the program tiers
    assert list(r.tier_correct) == [True, False, True, False, True]  # b is a wrong library answer and counts as wrong
    assert r.loc['a', 'calls'] == 0 and r.loc['c', 'calls'] == 2


def test_tier_gap_sign_and_interval():
    rng = np.random.default_rng(0); n = 400
    tier = np.where(np.arange(n) % 2 == 0, 'T1', 'T2')
    correct = np.where(tier == 'T1', rng.random(n) < 0.9, rng.random(n) < 0.4)
    r = pd.DataFrame(dict(tier=tier, tier_correct=correct, calculator_name=['k%d' % (i % 20) for i in range(n)]))
    gap, ci = rb.tier_gap(r, draws=500)
    lo, hi = (float(x) for x in ci.strip('[]').split(','))
    assert 35 < gap < 65 and lo < gap < hi and lo > 0
    same = r.assign(tier_correct=True)
    assert rb.tier_gap(same, draws=200)[0] == 0.0


def test_rules_are_imported_not_copied():
    assert rb.rt.agree is rt.agree and rb.rt.POINTS is rt.POINTS and rb.rt.TOL == 0.05


@pytest.mark.skipif(not rb.testb_files(str(EVAL / rb.ROOT.format(fam='qwen')), 'E4'), reason='Test-B runs not checked out')
def test_library_audit_on_testb(monkeypatch):
    monkeypatch.chdir(EVAL)
    audit = rb.library_audit(rb.gold_rows())
    assert len(audit) == 440 and audit.calculator_name.nunique() == 22
    # 436 before #249 (grams, mg/L); the one miss left is the mEq/dL Anion Gap case, a benchmark label question
    assert int(audit.lib_answers.sum()) == 440 and int(audit.lib_correct.sum()) == 439
    assert list(audit[~audit.lib_correct].calculator_name) == ['Anion Gap']
    committed = pd.read_csv('output/experiments/router_testb/router_testb_library_audit.csv')
    assert int(committed.n_correct.sum()) == 439 and int(committed.n_cases.sum()) == 440


SEEDS = (42, 43, 44, 45, 46)
TESTB_CSV = 'results_20260101_000000_s{seed}.csv'


def _write_testb(root, fam, arm, frame):
    """One results CSV per seed under the Test-B leaf convention testb_files reads."""
    from formulate_failure_buckets import ARM_METHODS
    d = Path(root) / rb.ROOT.format(fam=fam) / arm / 'train' / 'openai_compatible' / 'free_text' / ARM_METHODS[arm] / 'model' / 'testb_ids_all'
    d.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        frame.assign(seed=seed).to_csv(d / TESTB_CSV.format(seed=seed), index=False)


def _synthetic_testb(tmp_path, with_a5):
    """Six Test-B cases on six calculators; c0 and c1 are library-covered. E4 and A3 agree on c2 and c3
    and disagree on c4 and c5, so T1 and T2 both hold rows on every seed."""
    ids = [f'c{i}' for i in range(6)]
    common = dict(id=ids, calculator_name=[f'k{i}' for i in range(6)], output_type='decimal', tool_status='ok', abstained=False,
                  llm_call_count=1)
    gold = dict(relevant_entities='{}', ground_truth_answer='1', lower_limit='0.9', upper_limit='1.1')
    e4 = pd.DataFrame(dict(common, **gold, is_correct=[True, True, True, False, True, False],
                           raw_prediction=['1', '1', '1', '7', '1', '9'], parsed_prediction=['1', '1', '1', '7', '1', '9'],
                           normalized_prediction=['1', '1', '1', '7', '1', '9']))
    a3 = pd.DataFrame(dict(common, is_correct=[True, True, True, False, False, True],
                           raw_prediction=['1', '1', '1', '7', '3', '1'], parsed_prediction=['1', '1', '1', '7', '3', '1'],
                           normalized_prediction=['1', '1', '1', '7', '3', '1']))
    for fam in ('qwen', 'gptoss'):        # gpt-oss-120b has Test-B runs but no router label
        _write_testb(tmp_path, fam, 'E4', e4)
        _write_testb(tmp_path, fam, 'A3', a3)
    if with_a5:
        # Extract-Solve answers c0 correctly and abstains on c1 (invalid extraction)
        a5 = pd.DataFrame(dict(common, is_correct=[True, False, False, False, False, False],
                               abstained=[False, True, True, True, True, True],
                               tool_status=['ok'] + ['extraction_invalid'] * 5,
                               raw_prediction=['1', '', '', '', '', ''], parsed_prediction=['1', '', '', '', '', ''],
                               normalized_prediction=['1', '', '', '', '', '']))
        _write_testb(tmp_path, 'qwen', 'A5', a5)
    return pd.DataFrame(dict(id=['c0', 'c1'], calculator_name=['k0', 'k1'], lib_answers=[True, True], lib_correct=[True, True],
                             note=['', '']))


def _run_synthetic(tmp_path, monkeypatch, with_a5):
    audit = _synthetic_testb(tmp_path, with_a5)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rb, 'FAMILIES', ('qwen', 'gptoss'))
    monkeypatch.setattr(rb, 'library_audit', lambda gold: audit)
    out = tmp_path / 'out'
    rb.main([str(out)])
    return {name: pd.read_csv(out / f'router_testb_{name}.csv') for name in ('operating_points', 'tiers', 'vs_arms', 'replication')}


def test_main_skips_unlabelled_gptoss_and_reports_gold_only_without_a5(tmp_path, monkeypatch):
    res = _run_synthetic(tmp_path, monkeypatch, with_a5=False)
    for df in res.values():
        assert set(df.family) == {'qwen'}                                 # no KeyError, no gpt-oss row
    assert set(res['operating_points'].variant) == {rb.GOLD} and set(res['tiers'].variant) == {rb.GOLD}
    assert 'variant' not in res['vs_arms'] and 'variant' not in res['replication']   # the committed layout


def test_main_adds_extract_variant_when_a5_testb_exists(tmp_path, monkeypatch):
    res = _run_synthetic(tmp_path, monkeypatch, with_a5=True)
    for df in res.values():
        assert set(df.family) == {'qwen'} and set(df.variant) == {rb.GOLD, rb.EXTRACT}
    t = res['tiers'].set_index(['variant', 'tier'])
    # gold: the library answers both covered cases; extract: A5 abstains on c1, which falls to T1
    assert t.n_case_seed[(rb.GOLD, 'T0')] == 10 and t.n_case_seed[(rb.EXTRACT, 'T0')] == 5
    assert t.n_case_seed[(rb.GOLD, 'T1')] == 10 and t.n_case_seed[(rb.EXTRACT, 'T1')] == 15
    assert len(res['replication']) == 2


@pytest.mark.skipif(not rb.testb_files(str(EVAL / rb.ROOT.format(fam='gptoss')), 'E4'), reason='Test-B runs not checked out')
def test_main_on_committed_testb_runs_reproduces_committed_outputs(tmp_path, monkeypatch):
    assert 'gptoss' in rb.FAMILIES and 'gptoss' not in rb.LABELS
    monkeypatch.chdir(EVAL)
    rb.main([str(tmp_path)])
    committed = EVAL / 'output' / 'experiments' / 'router_testb'
    has_a5 = any(rb.load_testb(f, 'A5') is not None for f in rb.families())
    for name in ('operating_points', 'tiers', 'vs_arms', 'replication', 'library_audit'):
        got = pd.read_csv(tmp_path / f'router_testb_{name}.csv')
        assert 'gptoss' not in set(got.get('family', pd.Series(dtype=str)))
        if not has_a5:
            assert (tmp_path / f'router_testb_{name}.csv').read_bytes() == (committed / f'router_testb_{name}.csv').read_bytes(), name
