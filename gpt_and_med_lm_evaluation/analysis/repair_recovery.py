"""What one repair turn recovers (issue #171, M1.2). For each (base arm, repaired arm) pair that has
committed runs, pair the per-case rows on (id, seed) and report: the no-valid-answer rate before and
after (executor status other than `computed`), how many failed rows the repair turn was invoked on,
how many of those retried rows got a value and how many of those are correct (the repair turn's own
yield, conditioned on `retry_invoked` within the repaired run), a cross-run "recovered" count kept for
context (failed in base, valued in rep, which is not the same claim -- see `recovery_table`'s
docstring), the accuracy of both arms, and the paired gaps repaired minus base and repaired minus
Open-book arithmetic (A3), through `paper_paired_stats.paired_gap` so the intervals come from the
paper's one bootstrap routine.

Pairs, in the order they matter for #171:
  E4 -> E4R on the full set   (Program-Solve + repair; run by slurm/program_solve_repair.slurm)
  E1 -> E1R on covered_all    (Blind + repair; already committed for four families, the preview)
A pair whose repaired arm has no committed run is skipped and listed, so the script runs today on
the Blind pair and picks up E4R the moment its CSVs land. Zero model calls.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/repair_recovery.py [--out output/experiments/repair_recovery/repair_recovery.csv]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from family_roots import arm_root  # noqa: E402
from paper_paired_stats import as_frame, load, paired_gap, result_files  # noqa: E402

FAMILIES = ('qwen', 'qwen32b', 'mistral', 'phi35', 'qwencoder', 'qwen72b', 'llama', 'medgemma4b', 'medgemma27b', 'gptoss')
PAIRS = (('E4', 'E4R', 'all'), ('E1', 'E1R', 'covered_all'))
COLS = ['id', 'seed', 'calculator_name', 'is_correct', 'tool_status', 'retry_invoked']


def load_rows(root, arm, leaf):
    """Per-case rows of an arm with the executor status and the repair flag; later duplicate seeds
    win, as in paper_paired_stats.load."""
    ps = result_files(root, arm, leaf)
    if not ps:
        return None
    df = pd.concat([pd.read_csv(p, usecols=lambda c: c in COLS) for p in ps])
    for c in ('tool_status', 'retry_invoked'):
        if c not in df:
            df[c] = '' if c == 'tool_status' else False
    return df.drop_duplicates(['seed', 'id'], keep='last')


def recovery_table(base, rep):
    """Counts on the (id, seed) rows both arms share. `base` and `rep` carry id, seed, is_correct,
    tool_status, retry_invoked.

    `recovered`/`recovered_correct` are cross-run: a row counts as recovered whenever it failed in
    `base` and has a value in `rep`, even if `rep`'s own first attempt succeeded with no repair turn
    firing at all (base and rep are independent sampling runs, so this conflates "the repair turn
    fixed it" with "this run's own first try happened to work where the other run's didn't"). The
    `retry_*` fields below isolate the repair turn's own effect: conditioned on `retry_invoked` inside
    `rep` alone, they ask only what fraction of the rows a repair turn actually fired on ended up with
    a value, and how many of those are correct. Use `retry_*` for repair's own yield; `recovered*` is
    kept for the whole-run picture (e.g. the paired gap it feeds into is unaffected by this
    distinction, since that's paired on the whole run, not on retries)."""
    m = base.merge(rep, on=['id', 'seed'], suffixes=('_b', '_r'))
    failed_b = m.tool_status_b.astype(str) != 'computed'
    failed_r = m.tool_status_r.astype(str) != 'computed'
    invoked = m.retry_invoked_r.astype(str).str.lower().isin(['true', '1'])
    recovered = failed_b & ~failed_r
    retry_valued = invoked & ~failed_r
    retry_correct = retry_valued & m.is_correct_r.astype(bool)
    return dict(n_rows=int(len(m)),
                no_value_rate_base=round(100 * failed_b.mean(), 2), no_value_rate_repaired=round(100 * failed_r.mean(), 2),
                repair_invoked_rows=int(invoked.sum()), repair_invoked_pct=round(100 * invoked.mean(), 2),
                failed_base_rows=int(failed_b.sum()), recovered_rows=int(recovered.sum()),
                recovered_correct_rows=int((recovered & m.is_correct_r.astype(bool)).sum()),
                recovered_pct_of_failed=round(100 * recovered.sum() / max(int(failed_b.sum()), 1), 1),
                retry_rows=int(invoked.sum()), retry_valued_rows=int(retry_valued.sum()),
                retry_correct_rows=int(retry_correct.sum()),
                retry_valued_pct=round(100 * retry_valued.sum() / max(int(invoked.sum()), 1), 1),
                retry_correct_pct_of_valued=round(100 * retry_correct.sum() / max(int(retry_valued.sum()), 1), 1),
                acc_base=round(100 * m.is_correct_b.astype(bool).mean(), 2), acc_repaired=round(100 * m.is_correct_r.astype(bool).mean(), 2),
                acc_change_pp=round(100 * (m.is_correct_r.astype(bool).mean() - m.is_correct_b.astype(bool).mean()), 2))


def analyse_pair(fam, base_arm, rep_arm, leaf, draws=10000):
    base, rep = load_rows(arm_root(fam, base_arm), base_arm, leaf), load_rows(arm_root(fam, rep_arm), rep_arm, leaf)
    if base is None or rep is None:
        return None
    row = dict(family=fam, base_arm=base_arm, repaired_arm=rep_arm, leaf=leaf, **recovery_table(base, rep))
    g = paired_gap(as_frame(rep), as_frame(base), draws=draws)
    row.update(gap_repaired_minus_base_pp=g['diff_pp'], gap_vs_base_cluster95=g['cluster95'], gap_vs_base_perm_p=g['perm_p'])
    a3 = load_rows(arm_root(fam, 'A3'), 'A3', leaf)
    if a3 is not None:
        g3 = paired_gap(as_frame(rep), as_frame(a3), draws=draws)
        gb = paired_gap(as_frame(base), as_frame(a3), draws=draws)
        row.update(gap_repaired_minus_A3_pp=g3['diff_pp'], gap_repaired_minus_A3_cluster95=g3['cluster95'],
                   gap_base_minus_A3_pp=gb['diff_pp'], gap_base_minus_A3_cluster95=gb['cluster95'])
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='output/experiments/repair_recovery/repair_recovery.csv')
    ap.add_argument('--draws', type=int, default=10000)
    a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for fam in FAMILIES:
        for base_arm, rep_arm, leaf in PAIRS:
            r = analyse_pair(fam, base_arm, rep_arm, leaf, draws=a.draws)
            (rows if r else skipped).append(r or f'{fam} {base_arm}->{rep_arm} ({leaf})')
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    print(df[['family', 'base_arm', 'repaired_arm', 'leaf', 'n_rows', 'no_value_rate_base', 'no_value_rate_repaired', 'repair_invoked_rows',
              'retry_valued_rows', 'retry_correct_rows', 'recovered_rows', 'recovered_correct_rows',
              'acc_base', 'acc_repaired', 'gap_repaired_minus_base_pp', 'gap_vs_base_cluster95']].to_string(index=False))
    if skipped:
        print('not yet run:', ', '.join(skipped))


if __name__ == '__main__':
    main()
