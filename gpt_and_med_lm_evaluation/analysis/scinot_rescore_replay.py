"""What the scientific-notation parser fix changes in the committed results, measured without model calls (#261).

Before the fix, `extract_numeric_candidates` in `run_medcalc_bench_free_text.py` had no exponent support, so a
prediction such as "Final answer: 3.822187195e-09" was parsed as the mantissa 3.822187195 and could be scored
correct. The fix accepts `(?:[eE][-+]?\\d+)?` exponents.

This replay walks every results*.csv under output/experiments/ (quarantine directories and
*.pre_datefix_backup.csv files are skipped) and, for every row whose raw_prediction contains a digit followed by an
exponent marker, scores raw_prediction twice with the runner's own `score_prediction`: once with the pre-fix
extractor and once with the fixed one. Rows without such a pattern cannot be affected by the fix, because the two
regular expressions match the same text there. A row counts as changed when the parsed value or the verdict differs
between the two passes; a changed row takes the fixed verdict, every other row keeps its committed is_correct. The
committed result files are never rewritten: this is a what-if on recorded predictions.

Outputs under output/experiments/scinot_replay/:
  replay_summary.csv  one row per results directory and seed, plus a per-directory mean over seeds (seed = mean)
  affected_rows.csv   every row whose parsed value or is_correct changes
  RESULTS.md          short summary, numbers taken from the two CSVs

Output is sorted and uses repo-relative paths, so a rerun on the same files is byte-identical.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/scinot_rescore_replay.py [out_dir]
"""
import argparse
import re
import sys
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import List

import pandas as pd

EVAL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(EVAL_DIR))
import run_medcalc_bench_free_text as runner  # noqa: E402
from run_medcalc_bench_free_text import score_prediction  # noqa: E402

DEFAULT_ROOT = EVAL_DIR / 'output' / 'experiments'
DEFAULT_OUT = DEFAULT_ROOT / 'scinot_replay'
NEEDED = ['id', 'calculator_name', 'seed', 'output_type', 'ground_truth_answer', 'lower_limit', 'upper_limit',
          'raw_prediction', 'parsed_prediction', 'is_correct', 'tool_answer']
SCINOT = re.compile(r'\d[eE][-+]?\d')
LEGACY_PATTERN = r'[-+]?\d[\d,]*(?:\.\d+)?'
SEED_FROM_NAME = re.compile(r'_s(\d+)\.csv$')
TRUE_STRINGS = {'true', '1', '1.0', 'yes'}
SUMMARY_COLS = ['directory', 'seed', 'n_files', 'n_rows', 'n_changed', 'n_false_pos_removed', 'n_false_neg_fixed',
                'old_acc', 'new_acc', 'delta_pp']
AFFECTED_COLS = ['path', 'id', 'calculator_name', 'seed', 'output_type', 'ground_truth_answer', 'lower_limit',
                 'upper_limit', 'tool_answer', 'raw_prediction', 'committed_parsed', 'old_parsed', 'new_parsed', 'committed_is_correct',
                 'old_is_correct', 'new_is_correct']


def legacy_extract_numeric_candidates(text: str) -> List[Decimal]:
    """The extractor as it was before the fix: no exponent support."""
    values = []
    for candidate in re.findall(LEGACY_PATTERN, text):
        parsed = runner.decimal_from_string(candidate)
        if parsed is not None:
            values.append(parsed)
    return values


@contextmanager
def legacy_extractor():
    fixed = runner.extract_numeric_candidates
    runner.extract_numeric_candidates = legacy_extract_numeric_candidates
    try:
        yield
    finally:
        runner.extract_numeric_candidates = fixed


def _score(row, legacy=False):
    kwargs = dict(raw_prediction=row['raw_prediction'], output_type=row['output_type'],
                  ground_truth_answer=row['ground_truth_answer'], lower_limit=row['lower_limit'],
                  upper_limit=row['upper_limit'])
    if legacy:
        with legacy_extractor():
            res = score_prediction(**kwargs)
    else:
        res = score_prediction(**kwargs)
    return str(res.parsed_prediction), bool(res.is_correct)


def _truthy(value) -> bool:
    return str(value).strip().lower() in TRUE_STRINGS


def _rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def result_files(root: Path) -> List[Path]:
    files = []
    for p in root.rglob('results*.csv'):
        rel_parts = [part.lower() for part in p.relative_to(root).parts]
        if any('quarantine' in part for part in rel_parts[:-1]) or p.name.endswith('.pre_datefix_backup.csv'):
            continue
        files.append(p)
    return sorted(files, key=lambda p: p.as_posix())


def replay_file(path: Path, base: Path):
    """(per-row verdict frame, affected-row records, exponent-row count), or (None, None, 0) when unusable."""
    d = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=lambda c: c in NEEDED, low_memory=False)
    if any(c not in d.columns for c in ('raw_prediction', 'is_correct', 'output_type')):
        return None, None, 0
    for c in NEEDED:
        if c not in d.columns:
            d[c] = ''
    m = SEED_FROM_NAME.search(path.name)
    d['seed'] = [s if s.strip() else (m.group(1) if m else '') for s in d['seed']]
    rel = _rel(path, base)
    d['old_is_correct'] = d['is_correct'].map(_truthy)
    d['new_is_correct'] = d['old_is_correct']
    affected = []
    candidates = d.index[d['raw_prediction'].str.contains(SCINOT)]
    for idx in candidates:
        row = d.loc[idx]
        old_parsed, old_ok = _score(row, legacy=True)
        new_parsed, new_ok = _score(row)
        if (old_parsed, old_ok) == (new_parsed, new_ok):
            continue
        d.at[idx, 'new_is_correct'] = new_ok
        affected.append(dict(path=rel, id=row['id'], calculator_name=row['calculator_name'], seed=row['seed'],
                             output_type=row['output_type'], ground_truth_answer=row['ground_truth_answer'],
                             lower_limit=row['lower_limit'], upper_limit=row['upper_limit'],
                             tool_answer=row['tool_answer'], raw_prediction=row['raw_prediction'], committed_parsed=row['parsed_prediction'],
                             old_parsed=old_parsed, new_parsed=new_parsed,
                             committed_is_correct=bool(d.at[idx, 'old_is_correct']), old_is_correct=old_ok,
                             new_is_correct=new_ok))
    d['directory'] = str(Path(rel).parent.as_posix())
    return d[['directory', 'seed', 'old_is_correct', 'new_is_correct']], affected, len(candidates)


def _seed_key(seed: str):
    return (0, int(seed), '') if seed.isdigit() else (1, 0, seed)


def _fmt(x: float) -> str:
    return f'{x:.4f}'


def summarise(frames, n_files_by_key):
    rows = []
    all_rows = pd.concat(frames, ignore_index=True)
    for (directory, seed), g in all_rows.groupby(['directory', 'seed'], sort=False):
        old = g['old_is_correct'].astype(bool)
        new = g['new_is_correct'].astype(bool)
        old_acc, new_acc = 100 * old.mean(), 100 * new.mean()
        rows.append(dict(directory=directory, seed=seed, n_files=n_files_by_key[(directory, seed)], n_rows=len(g),
                         n_changed=int((old != new).sum()), n_false_pos_removed=int((old & ~new).sum()),
                         n_false_neg_fixed=int((~old & new).sum()), old_acc=old_acc, new_acc=new_acc,
                         delta_pp=new_acc - old_acc))
    per_seed = pd.DataFrame(rows)
    per_seed = per_seed.assign(_k=per_seed['seed'].map(_seed_key)).sort_values(['directory', '_k']).drop(columns='_k')
    out = []
    for directory, g in per_seed.groupby('directory', sort=True):
        out.extend(g.to_dict('records'))
        out.append(dict(directory=directory, seed='mean', n_files=int(g['n_files'].sum()), n_rows=int(g['n_rows'].sum()),
                        n_changed=int(g['n_changed'].sum()), n_false_pos_removed=int(g['n_false_pos_removed'].sum()),
                        n_false_neg_fixed=int(g['n_false_neg_fixed'].sum()), old_acc=g['old_acc'].mean(),
                        new_acc=g['new_acc'].mean(), delta_pp=g['new_acc'].mean() - g['old_acc'].mean()))
    summary = pd.DataFrame(out, columns=SUMMARY_COLS)
    for c in ('old_acc', 'new_acc', 'delta_pp'):
        summary[c] = summary[c].map(_fmt)
    return summary


def write_results_md(out: Path, summary: pd.DataFrame, affected: pd.DataFrame, n_files: int, n_skipped: int,
                     n_candidates: int):
    means = summary[summary['seed'] == 'mean'].copy()
    means['delta'] = means['delta_pp'].astype(float)
    hit = means[means['n_changed'] > 0].sort_values(['delta', 'directory'])
    n_aff = len(affected)
    fp = int((affected['old_is_correct'] & ~affected['new_is_correct']).sum()) if n_aff else 0
    fn = int((~affected['old_is_correct'] & affected['new_is_correct']).sum()) if n_aff else 0
    verdict_changes = int((affected['old_is_correct'] != affected['new_is_correct']).sum()) if n_aff else 0
    flips = affected[affected['old_is_correct'] != affected['new_is_correct']] if n_aff else affected
    tool_flips = int(flips['tool_answer'].astype(str).str.contains(SCINOT).sum())
    mismatch = int((affected['committed_is_correct'] != affected['old_is_correct']).sum()) if n_aff else 0
    lines = ['# Scientific-notation rescore replay (#261)', '',
             'Zero-GPU replay of the parser fix on the committed per-case results. The committed CSVs are not modified.',
             '', '## Scope', '',
             f'- Result files read: {n_files} (skipped for missing columns: {n_skipped}).',
             f'- Rows whose raw_prediction contains a digit followed by an exponent: {n_candidates}.',
             f'- Rows whose parsed value or verdict changes: {n_aff}.',
             f'- Verdict changes: {verdict_changes}; correct to incorrect (false positives removed): {fp}; '
             f'incorrect to correct (false negatives fixed): {fn}.',
             f'- Of the verdict changes, {tool_flips} are rows whose tool_answer is in exponent notation and '
             f'{verdict_changes - tool_flips} are rows where the model wrote the exponent in its own answer.',
             f'- Changed rows whose committed is_correct disagrees with the pre-fix rescore: {mismatch}.', '']
    if len(hit):
        worst = hit.iloc[0]
        lines += ['## Largest per-directory shift (mean over seeds)', '',
                  f'- {worst["directory"]}: {worst["old_acc"]} to {worst["new_acc"]} ({worst["delta_pp"]} pp).']
        e4 = hit[hit['directory'].str.contains('/E4/')]
        if len(e4):
            w = e4.iloc[0]
            lines += [f'- Largest shift on an E4 directory: {w["directory"]}: {w["old_acc"]} to {w["new_acc"]} '
                      f'({w["delta_pp"]} pp).']
        lines += ['', '## Directories with a verdict change (mean over seeds)', '',
                  '| directory | seeds | rows changed | old acc | new acc | delta pp |', '|---|---|---|---|---|---|']
        n_seeds = summary[summary['seed'] != 'mean'].groupby('directory').size()
        for r in hit.itertuples(index=False):
            lines.append(f'| {r.directory} | {n_seeds[r.directory]} | {r.n_changed} | {r.old_acc} | {r.new_acc} | '
                         f'{r.delta_pp} |')
        lines.append('')
    if n_aff:
        calc = affected[affected['old_is_correct'] != affected['new_is_correct']].groupby('calculator_name').size()
        calc = calc.reset_index(name='n').sort_values(['n', 'calculator_name'], ascending=[False, True])
        lines += ['## Verdict changes by calculator', '', '| calculator | rows |', '|---|---|']
        lines += [f'| {r.calculator_name} | {r.n} |' for r in calc.itertuples(index=False)]
        lines.append('')
    lines += ['Accuracies are percentages over all rows of a directory and seed; delta pp is new minus old. '
              'Full tables: replay_summary.csv and affected_rows.csv.', '']
    (out / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out_dir', nargs='?', default=str(DEFAULT_OUT))
    ap.add_argument('--root', default=str(DEFAULT_ROOT), help='directory searched for results*.csv')
    ap.add_argument('--path-base', default=str(REPO_ROOT), help='paths in the outputs are relative to this')
    args = ap.parse_args(argv)
    root, out, base = Path(args.root), Path(args.out_dir), Path(args.path_base)
    out.mkdir(parents=True, exist_ok=True)
    files = result_files(root)
    frames, affected, n_files_by_key, skipped = [], [], {}, 0
    n_candidates = 0
    for f in files:
        frame, aff, n_cand = replay_file(f, base)
        if frame is None:
            skipped += 1
            continue
        frames.append(frame)
        affected.extend(aff)
        for key in frame[['directory', 'seed']].drop_duplicates().itertuples(index=False, name=None):
            n_files_by_key[key] = n_files_by_key.get(key, 0) + 1
        n_candidates += n_cand
    if not frames:
        raise SystemExit(f'no usable results*.csv under {root}')
    summary = summarise(frames, n_files_by_key)
    aff = pd.DataFrame(affected, columns=AFFECTED_COLS)
    if len(aff):
        aff = aff.assign(_k=aff['seed'].map(_seed_key)).sort_values(['path', 'id', '_k', 'raw_prediction'])
        aff = aff.drop(columns='_k')
    summary.to_csv(out / 'replay_summary.csv', index=False, lineterminator='\n')
    aff.to_csv(out / 'affected_rows.csv', index=False, lineterminator='\n')
    write_results_md(out, summary, aff, len(files), skipped, n_candidates)
    print(f'{len(files)} files ({skipped} skipped), {n_candidates} exponent rows, {len(aff)} rows changed')
    print((out / 'RESULTS.md').read_text(encoding='utf-8'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
