"""One outcome taxonomy for every case-seed evaluation, shared by the two
tables that used to disagree.

Review 3 pointed at a real inconsistency: the abstention table (S6, built by
analysis/program_solve_audit.py) counted 675 not-attempted rows for Blind
Program-Solve on Qwen2.5-7B, while the breakdown table (S12, built by
analysis/review2_breakdown.py) reported 13.5 percent with no valid answer,
which is 743 of the same 5,500 rows. Neither number was wrong; they were two
different definitions, one stopping at the executor and one also counting the
computed rows whose returned value the scorer could not read. Both tables now
read the same records through this module, so the gap is a visible column
rather than a discrepancy.

The taxonomy, one label per (case, seed) row, mutually exclusive and
exhaustive:

  generation_failure  the model produced nothing to run: no program in the
                      reply (tool_status program_invalid, whose tool_error is
                      always "no python program in the response"), a library
                      arm that declined before any computation (unsupported,
                      extraction_invalid, not_routed) while abstaining, or an
                      empty reply from a note-reading arm.
  execution_failure   something ran and failed: the sandbox refused the source
                      at parse time or on the allow-list (program_rejected),
                      the program raised or timed out (program_error,
                      program_timeout), it returned the wrong kind of value
                      (program_bad_return), or a library calculator raised
                      (computation_error).
  unparseable         a value came back but could not be scored as a number or
                      a date: the reply parsed to nothing, or the scorer
                      recorded numeric_parse_failed on a row that was not an
                      abstention. "cannot calculate without RR interval" is
                      the canonical case.
  incorrect           a value came back, was scored, and fell outside the
                      benchmark tolerance (or was the wrong date).
  correct             is_correct.

The first three together are "no valid answer" (S12's none column); the first
two together are "not attempted" (S6's abstention count). Gold-Solve (A4) is
not a run: it is exact on the 440 cases its library covers and produces
nothing elsewhere, so its non-covered rows are generation_failure.

Columns read, all optional except id, seed and is_correct: tool_status,
abstained, failure_reason, parsed_prediction, raw_prediction. tool_error and
program_answer_kind are carried through for callers that report them; the
label itself never needs them, because program_invalid and the answer kind
are already implied by tool_status and the parse result.
"""
from __future__ import annotations

import pandas as pd

OUTCOMES = ('generation_failure', 'execution_failure', 'unparseable', 'incorrect', 'correct')
NO_ANSWER = ('generation_failure', 'execution_failure', 'unparseable')
NOT_ATTEMPTED = ('generation_failure', 'execution_failure')

# Readable headings, so a table never prints a snake_case key.
LABELS = {'generation_failure': 'No output', 'execution_failure': 'Executor', 'unparseable': 'Unreadable',
          'incorrect': 'Wrong', 'correct': 'Right'}

# Abstention statuses that never reached an executor.
GENERATION_STATUSES = frozenset({'program_invalid', 'unsupported', 'extraction_invalid', 'not_routed'})
# Abstention statuses raised by the sandbox or by a library calculator.
EXECUTION_STATUSES = frozenset({'program_rejected', 'program_error', 'program_bad_return', 'program_timeout',
                                'computation_error'})

# The per-row signals the taxonomy reads, plus the identifiers and the fields
# the two callers report next to it.
BASE_COLS = ['id', 'seed', 'is_correct', 'calculator_name', 'output_type', 'tool_status', 'tool_error',
             'program_answer_kind', 'abstained', 'failure_reason']
# Free text, reduced to a blank flag at read time so a five-seed frame stays small.
TEXT_COLS = ['raw_prediction', 'parsed_prediction']


def _blank(s: pd.Series) -> pd.Series:
    return s.isna() | (s.astype(str).str.strip() == '')


def read_rows(paths, extra_cols=()) -> pd.DataFrame:
    """The one reader both tables use: concatenate an arm's results CSVs, keep
    the later run of a repeated seed, and reduce the two free-text columns to
    raw_blank and parsed_blank. Columns a file does not have are simply absent,
    which is how a note-reading arm (no tool_status, no abstained) and a
    program arm come back through the same call."""
    extra = list(extra_cols)
    frames = []
    for path in paths:
        have = set(pd.read_csv(path, nrows=0).columns)
        want = [c for c in dict.fromkeys(BASE_COLS + TEXT_COLS + extra) if c in have]
        f = pd.read_csv(path, usecols=want, low_memory=False)
        f['raw_blank'] = _blank(f['raw_prediction']) if 'raw_prediction' in f else False
        f['parsed_blank'] = _blank(f['parsed_prediction']) if 'parsed_prediction' in f else True
        drop = [c for c in TEXT_COLS if c in f.columns and c not in extra]
        frames.append(f.drop(columns=drop))
    if not frames:
        raise ValueError('read_rows: no result files')
    d = pd.concat(frames, ignore_index=True).drop_duplicates(['seed', 'id'], keep='last').reset_index(drop=True)
    d['is_correct'] = d.is_correct.astype(bool)
    return d


def outcome(d: pd.DataFrame, covered=None) -> pd.Series:
    """The label per row. Pass `covered` to score the frame as Gold-Solve (A4),
    which is correct on exactly those ids and produces nothing elsewhere."""
    if covered is not None:
        return pd.Series(['correct' if v else 'generation_failure' for v in d.id.isin(covered)], index=d.index)

    correct = d.is_correct.astype(bool)
    abstained = d.abstained.astype(bool) if 'abstained' in d.columns else pd.Series(False, index=d.index)
    status = d.tool_status.astype(str) if 'tool_status' in d.columns else pd.Series('', index=d.index)
    parsed_blank = d.parsed_blank.astype(bool) if 'parsed_blank' in d.columns else pd.Series(False, index=d.index)
    raw_blank = d.raw_blank.astype(bool) if 'raw_blank' in d.columns else pd.Series(False, index=d.index)
    parse_failed = d.failure_reason.eq('numeric_parse_failed') if 'failure_reason' in d.columns else pd.Series(False, index=d.index)

    label = pd.Series('incorrect', index=d.index, dtype=object)
    # A returned value the scorer could not read as a number or a date.
    label[~correct & (parsed_blank | parse_failed)] = 'unparseable'
    # An empty reply is a generation failure even without a tool status.
    label[~correct & raw_blank] = 'generation_failure'
    # An abstention, split by whether anything ran.
    label[abstained & status.isin(EXECUTION_STATUSES)] = 'execution_failure'
    label[abstained & ~status.isin(EXECUTION_STATUSES)] = 'generation_failure'
    label[correct] = 'correct'

    if bool((correct & abstained).any()):
        raise AssertionError('a row is both correct and an abstention')
    return label


def counts(labels: pd.Series) -> dict:
    """Every taxonomy key present, zeros included, plus the two roll-ups."""
    vc = labels.value_counts()
    unknown = set(vc.index) - set(OUTCOMES)
    if unknown:
        raise AssertionError(f'unknown outcome label(s): {sorted(unknown)}')
    out = {k: int(vc.get(k, 0)) for k in OUTCOMES}
    out['n_rows'] = int(len(labels))
    out['no_answer'] = sum(out[k] for k in NO_ANSWER)
    out['not_attempted'] = sum(out[k] for k in NOT_ATTEMPTED)
    return out


def assert_reconciles(left: pd.DataFrame, right: pd.DataFrame, keys=('family', 'arm')) -> int:
    """Both tables' per-arm totals must agree on every taxonomy column. Returns
    the number of (family, arm) rows compared; raises on the first mismatch."""
    cols = [c for c in (*OUTCOMES, 'n_rows', 'no_answer', 'not_attempted') if c in left.columns and c in right.columns]
    a = left.set_index(list(keys))[cols].sort_index()
    b = right.set_index(list(keys))[cols].sort_index()
    shared = a.index.intersection(b.index)
    if not len(shared):
        raise AssertionError('assert_reconciles: the two tables share no (family, arm) row')
    a, b = a.loc[shared], b.loc[shared]
    bad = (a != b).any(axis=1)
    if bool(bad.any()):
        raise AssertionError('outcome totals disagree between the two tables:\n'
                             + pd.concat({'S6': a[bad], 'S12': b[bad]}, axis=1).to_string())
    return int(len(shared))
