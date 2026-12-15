"""What the library's unit handling changes, measured without model calls (#249).

Two replays of the current `tool_calculators.py`:

  1. Gold variables. The library on the gold variables of every covered case of the test set (the A4
     audit) and of Test-B, scored with the benchmark scorer. The test-set audit must stay exact.
  2. Committed Extract-Solve (A5) extractions. Every committed A5 row stores the model's raw extraction
     (`bodhi_pass1_raw`) and the answer the library gave at run time (`tool_answer`). The script feeds
     the same extraction to the current library through the runner's own parser and compares. A row
     whose answer differs is a row the unit handling changes; it is scored again with the benchmark
     scorer. The committed result files are not rewritten: this is a what-if on recorded extractions.

Before #249 the second replay reproduces every committed answer, which is what validates it.

Outputs under output/experiments/library_units/: gold_audit.csv, gold_audit_misses.csv,
a5_replay.csv (one row per family, with the re-scored accuracy on covered rows and on the full set) and
a5_replay_changed_rows.csv.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/library_unit_replay.py [out_dir]
"""
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_medcalc_bench_free_text import parse_bodhi_pass1_json, score_prediction  # noqa: E402
from tool_calculators import compute_tool_answer, has_tool_calculator, variables_from_relevant_entities  # noqa: E402

ROOT = 'output/experiments/medcalc_bench_decomp_ladder_{fam}'
GOLD_SOURCES = {'test': ROOT.format(fam='qwen') + '/E4/test/*/*/*/*/all/results_*_s42.csv',
                'Test-B': ROOT.format(fam='qwen') + '/E4/train/*/*/*/*/testb_ids_all/results_*_s42.csv'}
A5_FAMILIES = ('qwen', 'qwen32b', 'mistral', 'phi35', 'gptoss')
GOLD_COLS = ['id', 'calculator_name', 'output_type', 'relevant_entities', 'ground_truth_answer', 'lower_limit', 'upper_limit']
A5_COLS = ['id', 'seed', 'calculator_name', 'output_type', 'ground_truth_answer', 'lower_limit', 'upper_limit',
           'tool_supported', 'tool_status', 'tool_answer', 'is_correct', 'bodhi_pass1_raw']
ERRORS = (ValueError, TypeError, SyntaxError, AttributeError, ZeroDivisionError)


def _score(answer, row):
    return bool(score_prediction(raw_prediction=answer, output_type=row.output_type, ground_truth_answer=str(row.ground_truth_answer),
                                 lower_limit=str(row.lower_limit), upper_limit=str(row.upper_limit)).is_correct)


def gold_audit(split, pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    g = pd.read_csv(files[0], usecols=GOLD_COLS, low_memory=False).drop_duplicates('id')
    rows = []
    for row in g[g.calculator_name.apply(has_tool_calculator)].itertuples(index=False):
        answer, note = None, ''
        try:
            answer = compute_tool_answer(row.calculator_name, {'variables': variables_from_relevant_entities(row.relevant_entities)}).answer
        except ERRORS as exc:
            note = f'{type(exc).__name__}: {exc}'[:160]
        correct = answer is not None and _score(answer, row)
        rows.append(dict(split=split, id=row.id, calculator_name=row.calculator_name, answered=answer is not None, correct=correct,
                         library_answer=answer, gold_answer=row.ground_truth_answer, note=note))
    return pd.DataFrame(rows)


def replay_extraction(calculator_name, raw):
    """The runner's Extract-Solve path on a stored extraction: (status, answer)."""
    js = parse_bodhi_pass1_json(str(raw))
    if not js.get('schema_valid') or js.get('missing_or_ambiguous_count', 0):
        return 'extraction_invalid', None
    try:
        res = compute_tool_answer(calculator_name, js)
        return res.status, res.answer
    except Exception as exc:  # the runner catches everything here
        return f'computation_error: {exc}'[:120], None


def a5_replay(fam):
    files = sorted(p for p in glob.glob(ROOT.format(fam=fam) + '/A5/test/*/*/*/*/all/results_*.csv') if 'quarantine' not in p)
    if not files:
        return None, None
    d = pd.concat([pd.read_csv(f, usecols=A5_COLS, low_memory=False) for f in files]).drop_duplicates(['seed', 'id'], keep='last')
    n_all, correct_all = len(d), int(d.is_correct.astype(bool).sum())   # the full set, uncovered rows included
    d = d[d.tool_supported == True].reset_index(drop=True)  # noqa: E712
    changed = []
    same = new_correct = 0
    for row in d.itertuples(index=False):
        status, answer = replay_extraction(row.calculator_name, row.bodhi_pass1_raw)
        was = None if pd.isna(row.tool_answer) or row.tool_status != 'computed' else str(row.tool_answer)
        now = None if answer is None else str(answer)
        try:
            equal = (was is None and now is None) or (was is not None and now is not None and abs(float(was) - float(now)) < 1e-9)
        except ValueError:
            equal = was == now
        ok = bool(row.is_correct) if equal else (now is not None and _score(now, row))
        new_correct += ok
        if equal:
            same += 1
        else:
            changed.append(dict(family=fam, id=row.id, seed=row.seed, calculator_name=row.calculator_name, committed_status=row.tool_status,
                                committed_answer=was, replay_status=status, replay_answer=now, gold_answer=row.ground_truth_answer,
                                committed_correct=bool(row.is_correct), replay_correct=ok))
    summary = dict(family=fam, covered_rows=len(d), seeds=int(d.seed.nunique()), unchanged=same, changed=len(changed),
                   committed_correct=int(d.is_correct.astype(bool).sum()), replay_correct=int(new_correct),
                   committed_acc_covered=round(100 * d.is_correct.astype(bool).mean(), 2), replay_acc_covered=round(100 * new_correct / len(d), 2),
                   gained=sum(c['replay_correct'] and not c['committed_correct'] for c in changed),
                   lost=sum(c['committed_correct'] and not c['replay_correct'] for c in changed),
                   now_abstains=sum(c['replay_answer'] is None and c['committed_answer'] is not None for c in changed),
                   # re-scored full-set accuracy: the uncovered rows do not go through the library and keep their score
                   full_rows=n_all, committed_acc_full=round(100 * correct_all / n_all, 2),
                   replay_acc_full=round(100 * (correct_all + new_correct - int(d.is_correct.astype(bool).sum())) / n_all, 2))
    return summary, pd.DataFrame(changed)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/library_units'); out.mkdir(parents=True, exist_ok=True)
    audits = [a for a in (gold_audit(s, p) for s, p in GOLD_SOURCES.items()) if a is not None]
    g = pd.concat(audits)
    summ = g.groupby('split', sort=False).agg(covered=('id', 'size'), answered=('answered', 'sum'), correct=('correct', 'sum')).reset_index()
    summ.to_csv(out / 'gold_audit.csv', index=False)
    g[~g.correct].to_csv(out / 'gold_audit_misses.csv', index=False)
    print(summ.to_string(index=False)); print(g[~g.correct][['split', 'id', 'calculator_name', 'library_answer', 'gold_answer', 'note']].to_string(index=False))
    sums, rows = [], []
    for fam in A5_FAMILIES:
        s, c = a5_replay(fam)
        if s is None:
            print(f'{fam}: no A5 test runs checked out, skipped'); continue
        sums.append(s); rows.append(c)
    if sums:
        pd.DataFrame(sums).to_csv(out / 'a5_replay.csv', index=False)
        cols = ['family', 'id', 'seed', 'calculator_name', 'committed_status', 'committed_answer', 'replay_status', 'replay_answer',
                'gold_answer', 'committed_correct', 'replay_correct']
        pd.concat(rows).reindex(columns=cols).to_csv(out / 'a5_replay_changed_rows.csv', index=False)
        print(pd.DataFrame(sums).to_string(index=False))


if __name__ == '__main__':
    main()
