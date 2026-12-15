"""Why Program-Solve still fails on the corrected runs, when the formula and the
gold variables are supplied. Reads the committed per-case CSVs, no model calls.

Population
----------
Every case-seed row of the Program-Solve arm (E4) on the two Qwen checkpoints
the paper leads with, read from the current committed results:
  output/experiments/medcalc_bench_decomp_ladder_{qwen,qwen32b}/E4/.../all/
Each run manifest is checked before the rows are used: the run must carry a git
commit at or after the alias fix (1285d03, merged into main by 380d0da), five
seeds, and 1,100 unique ids per seed. A run that fails the check aborts the
audit, so the numbers below can never silently come from the pre-fix outputs.
E5 (Program-Solve plus the syntax hint) is counted mechanically as a secondary
table; it is not sampled or annotated.

Rule set
--------
One primary category per case-seed row, in this order, first match wins. The
category names are the ones the reviewer asked for.

  1. correct
     is_correct is true. The scorer accepted the value.
  2. invalid code
     tool_status is program_invalid or program_rejected. The response carried no
     Python program, or the sandbox refused it before running it (a syntax error
     from the parser, or a name or attribute the allow-list does not permit).
  3. execution failure
     tool_status is program_error. The sandbox ran the program and it raised.
  4. answer-format failure
     tool_status is program_bad_return, or the program returned a value whose
     kind cannot be scored for this case (program_answer_kind is not a number
     for a decimal or integer case), or tool_status is computed but
     parsed_prediction is missing. A value came back and could not be scored.
  5. needs reading
     Everything else: a scorable value came back and missed the gold answer.
     This pool is split by reading the program against the supplied formula into
     the three reading-based categories, on a sample:
       incorrect formula translation
         the program encodes something other than the supplied formula
       wrong variables or units
         the formula is encoded correctly, the numbers going in are wrong
       wrong branch
         a conditional rule (a threshold, a points table, a sex or age branch)
         is applied the wrong way

Rules 1 to 4 are mechanical and are applied to the whole population. Rule 5 is
resolved by hand on the sample only, so the population table reports the pool
size and the sample table reports its composition.

Two orthogonal flags travel with each annotation and do not replace the
category. `formula_underspecified` marks a row where the supplied formula text
is a summary that omits a rule the gold worked solution needs, so the model had
to invent it; the row is still categorised by what the program actually got
wrong. `subcause` records the exception class or the finer cause for the error
strata, which the mechanical category deliberately does not carry.

Sampling protocol
-----------------
Drawn from the deduplicated row list (one row per (id, seed), last file wins),
stratified by checkpoint and by supported versus unsupported calculator. The
supported set is the 440 ids of the 22 hand-written calculators, read from any
covered_all results file; the other 660 ids are unsupported.

Per checkpoint:
  * needs-reading stratum: 60 rows, 30 supported and 30 unsupported
  * error stratum: 20 rows, 10 supported and 10 unsupported
A short side gives its shortfall to the other side so the stratum total holds.
Sizes are the ones the pre-fix audit used. The error stratum is widened from the
pre-fix definition: it is now invalid code and execution failure together, not
runtime errors alone, because on Qwen2.5-32B-AWQ the rejected-before-execution
rows now outnumber the runtime errors and a runtime-only pool would leave the
larger error mode unread. The size stays at 20.

The draw is reproducible and position-free. numpy.random.default_rng(SAMPLE_SEED)
produces one fixed 8-byte salt; each row gets the keyed BLAKE2b digest of the
string "id|seed"; each stratum is sorted by that digest and the first k rows are
taken. Because the key depends only on (id, seed) and the salt, replacing one
seed file, adding a seed, or reordering the rows leaves every other row's key
untouched, so the sample does not move.

Annotations
-----------
analysis/failure_audit_annotations.csv, one row per sampled (family, id, seed),
with the primary category, the two flags, an `uncertain` flag, and a one-line
justification. Uncertain rows are written to second_reader_queue.csv with
everything a second human reader needs to check them independently.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/failure_audit.py [out_dir]
Writes rule_set.csv, population_counts.csv, population_counts_e5.csv,
category_counts.csv, sample.csv, sample_annotated.csv, second_reader_queue.csv,
prefix_comparison.csv and, for the annotator, the gitignored scratch file
sample_to_annotate.csv with the program text, the supplied formula and the gold
worked solution.
"""
import sys, glob, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from calculator_formulas import get_formula

CHECKPOINTS = [('qwen', 'Qwen2.5-7B'), ('qwen32b', 'Qwen2.5-32B-AWQ')]

# Categories, in the order the tables print them.
CAT_CORRECT = 'correct'
CAT_INVALID = 'invalid code'
CAT_EXEC = 'execution failure'
CAT_FORMAT = 'answer-format failure'
CAT_TRANSLATION = 'incorrect formula translation'
CAT_VARIABLES = 'wrong variables or units'
CAT_BRANCH = 'wrong branch'
CAT_UNREAD = 'needs reading'
READING_CATEGORIES = [CAT_TRANSLATION, CAT_VARIABLES, CAT_BRANCH]
MECHANICAL_CATEGORIES = [CAT_INVALID, CAT_EXEC, CAT_FORMAT, CAT_CORRECT]
POPULATION_ORDER = [CAT_TRANSLATION, CAT_VARIABLES, CAT_BRANCH, CAT_UNREAD,
                    CAT_INVALID, CAT_EXEC, CAT_FORMAT, CAT_CORRECT]

RULE_SET = [
    (1, CAT_CORRECT, 'mechanical', 'is_correct is true'),
    (2, CAT_INVALID, 'mechanical', 'tool_status in {program_invalid, program_rejected}: no program, or refused before execution'),
    (3, CAT_EXEC, 'mechanical', 'tool_status == program_error: the sandbox ran the program and it raised'),
    (4, CAT_FORMAT, 'mechanical', 'tool_status == program_bad_return, or a non-numeric program_answer_kind for a decimal or integer case, or computed with no parsed_prediction'),
    (5, CAT_UNREAD, 'by reading', 'a scorable value came back and missed the gold answer; split by hand into incorrect formula translation, wrong variables or units, wrong branch'),
]

# The alias defect this audit is being repeated after: FORMULA_ALIASES handed the
# plain Anion Gap text to these four calculators until commit 1285d03.
ALIAS_DEFECT_CALCULATORS = ['Delta Gap', 'Delta Ratio', 'Albumin Corrected Delta Gap', 'Albumin Corrected Delta Ratio']
FIX_COMMIT = '1285d03'
MIN_MANIFEST_COMMITS = {'380d0da5cedc9ce1f9578faafc789526e1658586'}
EXPECTED_SEEDS, EXPECTED_IDS = 5, 1100

COLS = ['id', 'seed', 'is_correct', 'calculator_name', 'question', 'output_type', 'tool_status', 'tool_error',
        'program_answer_kind', 'parsed_prediction', 'ground_truth_answer', 'lower_limit', 'upper_limit',
        'ground_truth_explanation', 'relevant_entities', 'formulate_expression_json', 'formulate_formula_text',
        'tool_answer', 'failure_reason']

N_READ_SIDE, N_ERROR_SIDE = 30, 10   # per checkpoint per side
SAMPLE_SEED = 20260906

# The pre-fix audit's own category names, mapped onto the reviewer's names for
# the before and after table. The alias category has no counterpart by design:
# it is the one the fix was meant to remove.
PREFIX_MAP = {
    'a_formula_transcription': CAT_TRANSLATION,
    'b_wrong_variable_or_unit': CAT_VARIABLES,
    'c_wrong_branch_or_boundary': CAT_BRANCH,
    'e_other_alias_formula': 'alias defect (retired)',
    'e_other_formula_underspecified': 'formula underspecified (retired)',
    'r_name_error': CAT_EXEC,
    'r_date_error': CAT_EXEC,
}



def _is_post_fix(sha: str) -> bool:
    """True when the manifest's code commit contains the alias fix: either one of the commits
    known at the time of the first rerun, or any descendant of the fix per git."""
    if not sha:
        return False
    if sha in MIN_MANIFEST_COMMITS or any(sha.startswith(m) or m.startswith(sha) for m in MIN_MANIFEST_COMMITS):
        return True
    import subprocess
    try:
        return subprocess.run(['git', 'merge-base', '--is-ancestor', FIX_COMMIT, sha],
                              capture_output=True).returncode == 0
    except OSError:
        return False

def results_paths(fam, exp):
    return [p for p in sorted(glob.glob(
        f'output/experiments/medcalc_bench_decomp_ladder_{fam}/{exp}/test/*/free_text/*/*/all/results_*_s*.csv'))
        if 'quarantine' not in p]


def check_manifests(fam, exp, paths):
    """Refuse to audit anything but the rerun: commit, seed count, ids per seed."""
    seeds, commits = set(), set()
    for p in paths:
        man = Path(p).parent / Path(p).name.replace('results_', 'run_manifest_').replace('.csv', '.json')
        if not man.exists():
            raise SystemExit(f'{fam} {exp}: no run manifest beside {p}')
        m = json.loads(man.read_text())
        commits.add((m.get('git') or {}).get('commit_sha', ''))
        n_ids = len(pd.read_csv(p, usecols=['id']).id.unique())
        if n_ids != EXPECTED_IDS:
            raise SystemExit(f'{fam} {exp}: {p} has {n_ids} unique ids, expected {EXPECTED_IDS}')
        seeds.add(int(m['config']['seed']) if 'seed' in (m.get('config') or {}) else int(p.rsplit('_s', 1)[1][:-4]))
    if len(seeds) != EXPECTED_SEEDS:
        raise SystemExit(f'{fam} {exp}: {len(seeds)} seeds ({sorted(seeds)}), expected {EXPECTED_SEEDS}')
    bad = [c for c in commits if not _is_post_fix(c)]
    if bad:
        raise SystemExit(f'{fam} {exp}: manifest commits {sorted(bad)} are not the post-fix rerun '
                         f'(expected a descendant of the {FIX_COMMIT} alias fix)')
    return dict(seeds=sorted(seeds), commits=sorted(commits), files=len(paths))


def covered_ids():
    ids = set()
    for p in glob.glob('output/experiments/medcalc_bench_decomp_ladder_*/*/test/*/*/*/*/covered_all/results_*.csv'):
        if 'quarantine' not in p:
            ids |= set(pd.read_csv(p, usecols=['id']).id)
    return ids


def load(fam, exp='E4'):
    ps = results_paths(fam, exp)
    prov = check_manifests(fam, exp, ps)
    d = pd.concat([pd.read_csv(p, usecols=COLS) for p in ps]).drop_duplicates(['seed', 'id'], keep='last')
    d['is_correct'] = d.is_correct.astype(bool)
    return d.sort_values(['id', 'seed']).reset_index(drop=True), prov


def category(r):
    """The rule set of the module docstring, first match wins."""
    if r.is_correct:
        return CAT_CORRECT
    st = r.tool_status
    if st in ('program_invalid', 'program_rejected'):
        return CAT_INVALID
    if st == 'program_error':
        return CAT_EXEC
    if st == 'program_bad_return':
        return CAT_FORMAT
    numeric_case = r.output_type in ('decimal', 'integer')
    if numeric_case and str(r.program_answer_kind) != 'number':
        return CAT_FORMAT
    if pd.isna(r.parsed_prediction):
        return CAT_FORMAT
    return CAT_UNREAD


def plain_dashes(df):
    """Quoted benchmark text (questions, worked solutions) carries em dashes; the
    repo does not. Normalise them to a hyphen in everything this script writes,
    which changes punctuation only."""
    return df.apply(lambda c: c.str.replace('\u2014', '-', regex=False) if c.dtype == object else c)


def program_text(r):
    s = str(r.formulate_expression_json)
    try:
        s = json.loads(s)
    except Exception:
        pass
    return s


def sample_salt():
    """One fixed 8-byte salt, so the keyed hash is reproducible and stated."""
    return int(np.random.default_rng(SAMPLE_SEED).integers(0, 2 ** 63)).to_bytes(8, 'big')


def row_key(case_id, seed, salt):
    """Position-free draw key: depends only on (id, seed) and the salt."""
    return hashlib.blake2b(f'{case_id}|{seed}'.encode('utf-8'), digest_size=8, key=salt).hexdigest()


def sample_rows(d, mask, n_side, salt):
    sides = {}
    for side in (True, False):
        pool = d[mask & (d.supported == side)].copy()
        pool['draw_key'] = [row_key(i, s, salt) for i, s in zip(pool.id, pool.seed)]
        sides[side] = pool.sort_values('draw_key').reset_index(drop=True)
    want = {True: n_side, False: n_side}
    for side in (True, False):   # a short side gives its shortfall to the other
        short = max(0, want[side] - len(sides[side]))
        want[side] -= short
        want[not side] += short
    return pd.concat([sides[side].head(min(want[side], len(sides[side]))) for side in (True, False)])


def population_table(d, checkpoint, fam, arm):
    rows = []
    for side, label in [(True, 'supported'), (False, 'unsupported'), (None, 'all')]:
        q = d if side is None else d[d.supported == side]
        for c in POPULATION_ORDER:
            if c in READING_CATEGORIES:
                continue
            rows.append(dict(checkpoint=checkpoint, family=fam, arm=arm, set=label, category=c,
                             count=int((q.category == c).sum()), denominator=len(q)))
    return rows


def prefix_comparison(out, new_counts):
    """Before and after, on the annotated samples, using the frozen pre-fix files."""
    old_path = out / 'prefix_category_counts.csv'
    if not old_path.exists():
        return None
    old = pd.read_csv(old_path)
    old['category'] = old.category.map(PREFIX_MAP).fillna(old.category)
    old = old.groupby(['checkpoint', 'category'], as_index=False)['count'].sum().rename(columns={'count': 'prefix'})
    new = new_counts.groupby(['checkpoint', 'category'], as_index=False)['count'].sum().rename(columns={'count': 'corrected'})
    m = old.merge(new, on=['checkpoint', 'category'], how='outer').fillna(0)
    m['prefix'] = m.prefix.astype(int)
    m['corrected'] = m.corrected.astype(int)
    m['change'] = m.corrected - m.prefix
    m = m.sort_values(['checkpoint', 'category']).reset_index(drop=True)
    m.to_csv(out / 'prefix_comparison.csv', index=False)
    return m


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/failure_audit')
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(RULE_SET, columns=['order', 'category', 'resolved', 'rule']).to_csv(out / 'rule_set.csv', index=False)
    cov = covered_ids()
    salt = sample_salt()
    counts, counts_e5, samples, prov_rows, alias_rows = [], [], [], [], []
    for fam, name in CHECKPOINTS:
        d, prov = load(fam, 'E4')
        prov_rows.append(dict(checkpoint=name, family=fam, arm='E4', **prov))
        d['supported'] = d.id.isin(cov)
        d['category'] = d.apply(category, axis=1)
        counts += population_table(d, name, fam, 'E4')
        a = d[d.calculator_name.isin(ALIAS_DEFECT_CALCULATORS)]
        alias_rows.append(a.groupby('calculator_name').agg(rows=('id', 'size'), correct=('is_correct', 'sum'))
                          .assign(checkpoint=name, family=fam).reset_index())

        e5, prov5 = load(fam, 'E5')
        prov_rows.append(dict(checkpoint=name, family=fam, arm='E5', **prov5))
        e5['supported'] = e5.id.isin(cov)
        e5['category'] = e5.apply(category, axis=1)
        counts_e5 += population_table(e5, name, fam, 'E5')

        for stratum, mask, n_side in [
                ('needs_reading', d.category == CAT_UNREAD, N_READ_SIDE),
                ('error', d.category.isin([CAT_INVALID, CAT_EXEC]), N_ERROR_SIDE)]:
            s = sample_rows(d, mask, n_side, salt).copy()
            s['checkpoint'] = name
            s['family'] = fam
            s['stratum'] = stratum
            samples.append(s)

    pd.DataFrame(prov_rows).to_csv(out / 'run_provenance.csv', index=False)
    alias = pd.concat(alias_rows, ignore_index=True)
    alias.to_csv(out / 'alias_calculator_accuracy.csv', index=False)
    counts = pd.DataFrame(counts)
    counts.to_csv(out / 'population_counts.csv', index=False)
    pd.DataFrame(counts_e5).to_csv(out / 'population_counts_e5.csv', index=False)

    s = pd.concat(samples, ignore_index=True)
    s['supplied_formula'] = s.calculator_name.map(get_formula)
    s['program'] = s.apply(program_text, axis=1)
    s['mechanical_category'] = s.category
    keep = ['checkpoint', 'family', 'stratum', 'id', 'seed', 'draw_key', 'calculator_name', 'supported', 'output_type',
            'mechanical_category', 'parsed_prediction', 'ground_truth_answer', 'lower_limit', 'upper_limit',
            'tool_error', 'question', 'relevant_entities', 'supplied_formula', 'model_formula_echo',
            'program', 'ground_truth_explanation']
    s = s.rename(columns={'formulate_formula_text': 'model_formula_echo'})
    plain_dashes(s[keep]).to_csv(out / 'sample_to_annotate.csv', index=False)

    ann_path = Path('analysis/failure_audit_annotations.csv')
    if not ann_path.exists():
        print(f'no annotations at {ann_path}; wrote {out / "sample_to_annotate.csv"} for the annotator')
        return
    ann = pd.read_csv(ann_path)
    m = s[keep].merge(ann, on=['family', 'id', 'seed'], how='left', validate='one_to_one')
    m['category'] = m.category.fillna('unannotated')
    for c in ('uncertain', 'formula_underspecified'):
        m[c] = m[c].eq(True)
    m['subcause'] = m.subcause.fillna('')

    m.drop(columns=['program', 'ground_truth_explanation', 'relevant_entities', 'supplied_formula',
                    'model_formula_echo', 'question']).to_csv(out / 'sample.csv', index=False)
    m[['checkpoint', 'family', 'stratum', 'id', 'seed', 'calculator_name', 'supported', 'mechanical_category',
       'category', 'formula_underspecified', 'subcause', 'uncertain', 'justification',
       'parsed_prediction', 'ground_truth_answer']].to_csv(out / 'sample_annotated.csv', index=False)

    cc = (m.groupby(['checkpoint', 'family', 'stratum', 'category'])
            .agg(count=('id', 'size'), uncertain=('uncertain', 'sum'),
                 formula_underspecified=('formula_underspecified', 'sum')).reset_index())
    tot = m.groupby(['checkpoint', 'family', 'stratum']).size().rename('sample_size').reset_index()
    cc = cc.merge(tot, on=['checkpoint', 'family', 'stratum'])
    cc.to_csv(out / 'category_counts.csv', index=False)

    q = m[m.uncertain].copy()
    q['proposed_category'] = q.category
    q['why_unsure'] = q.justification
    qcols = ['checkpoint', 'family', 'id', 'seed', 'stratum', 'calculator_name', 'question', 'supplied_formula',
             'program', 'ground_truth_explanation', 'parsed_prediction', 'ground_truth_answer', 'lower_limit',
             'upper_limit', 'proposed_category', 'why_unsure']
    plain_dashes(q[qcols]).to_csv(out / 'second_reader_queue.csv', index=False)

    pd.set_option('display.width', 220)
    print('provenance'); print(pd.DataFrame(prov_rows).to_string(index=False))
    print('\npopulation, E4')
    piv = counts[counts.set == 'all'].pivot_table(index='checkpoint', columns='category', values='count')
    print(piv[[c for c in POPULATION_ORDER if c in piv.columns]].to_string())
    print('\nsample categories'); print(cc.to_string(index=False))
    print(f'\nsecond reader queue: {len(q)} rows')
    print('\naccuracy on the four calculators the alias defect hit')
    a = alias.copy(); a['acc'] = (a.correct / a.rows).round(3)
    print(a[['checkpoint', 'calculator_name', 'rows', 'correct', 'acc']].to_string(index=False))
    cmp_tab = prefix_comparison(out, cc)
    if cmp_tab is not None:
        print('\nbefore and after (annotated samples, 80 rows per checkpoint both times)')
        print(cmp_tab.to_string(index=False))


if __name__ == '__main__':
    main()
