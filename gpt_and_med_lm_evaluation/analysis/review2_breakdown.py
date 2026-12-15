"""Three things the second review asked for, and the fallback baselines the
third one added, from the committed per-case CSVs and nothing else: no model
calls, no cluster.

  1. Breakdown by case set. For each checkpoint and arm, and for the supported
     440, the unsupported 660 and the full 1,100: the outcome of every
     case-seed row under the taxonomy in analysis/outcome_taxonomy.py. Five
     seeds pooled: 2,200, 3,300 and 5,500 rows.
  2. Library-first fallback baselines, assembled per (case, seed) from the
     stored outputs. Gold-first answers with the Gold-Solve library on the 440
     cases it covers; Extract-first answers with the Extract-Solve library
     whenever it returns something. Each comes in two variants that differ
     only in what answers the rest: Program-Solve, or Open-book arithmetic.
     Gaps against the single arms, and the exact paired difference between the
     two fallbacks, come from analysis/paper_paired_stats.paired_gap, the
     paper's one bootstrap.
  3. The reproducibility ledger: model, checkpoint revision, server, precision,
     code version, sampling and prompt settings from the run manifests,
     executor limits from program_sandbox.py.

The outcome taxonomy lives in analysis/outcome_taxonomy.py and is shared with
analysis/program_solve_audit.py, so the abstention table (S6) and the
breakdown table (S12) count the same rows the same way. Its five labels are
generation failure (no program, or an empty reply), execution failure (the
sandbox or a library calculator refused, raised or returned the wrong kind),
returned but unparseable (a value came back that the scorer could not read as
a number or a date), incorrect, and correct. S6's not-attempted total is the
first two; S12's no-valid-answer total is the first three.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/review2_breakdown.py [out_dir]
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paper_paired_stats import result_files, covered_ids, paired_gap
import outcome_taxonomy as tax
import program_sandbox as sb

FAMS = ['qwen', 'qwen32b']
ARMS = ['A3', 'A4', 'A5', 'E4', 'E5', 'E1']

# Each library-first baseline, as (the arm that answers first, the arm that
# answers the rest). Gold-first's library is not a run, so it is named A4.
HYBRIDS = {
    'H_gold_first': ('A4', 'E4'),
    'H_gold_first_arith': ('A4', 'A3'),
    'H_extract_first': ('A5', 'E1'),
    'H_extract_first_arith': ('A5', 'A3'),
}
# The single arms each baseline is put next to in S13.
HYBRID_REFERENCES = {
    'H_gold_first': ['A3', 'E4', 'A4'],
    'H_gold_first_arith': ['A3', 'E4', 'A4'],
    'H_extract_first': ['A3', 'E4', 'E1', 'A5', 'AR'],
    'H_extract_first_arith': ['A3', 'E1', 'A5'],
}
# The two fallback contrasts the third review asked for: same library, same
# cases, only the arm that answers the rest changes.
FALLBACK_PAIRS = [('H_gold_first', 'H_gold_first_arith'), ('H_extract_first', 'H_extract_first_arith')]

# Hugging Face snapshot of each checkpoint in the node cache the reruns of the
# formula-reading arms used. The runner pins the benchmark revision, not the
# model, so the manifest's own checkpoint_revision field is null.
CHECKPOINT_REVISIONS = {
    'qwen': 'a09a35458c702b33eeacc393d103063234e8bc28',
    'qwen32b': '5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c',
    'mistral': 'c170c708c41dac9275d15a8fff4eca08d52bab71',
    'phi35': '2fe192450127e6a83f7441aef6e3ca586c338b77',
}
# vLLM is launched with --dtype auto, so each checkpoint's own config decides.
PRECISION = {
    'qwen': 'bfloat16', 'mistral': 'bfloat16', 'phi35': 'bfloat16',
    'qwen32b': 'float16 with 4-bit AWQ weights',
}


def root(fam):
    return f'output/experiments/medcalc_bench_decomp_ladder_{fam}'


def load(fam, arm, leaf='all'):
    return tax.read_rows(result_files(root(fam), arm, leaf))


def classify(d, arm, cov):
    """Attaches the taxonomy label and the booleans the tables read off it."""
    d = d.copy()
    d['outcome'] = tax.outcome(d, covered=cov if arm == 'A4' else None)
    if arm == 'A4':
        d['is_correct'] = d.id.isin(cov)
    d['correct'] = d.outcome == 'correct'
    d['wrong'] = d.outcome == 'incorrect'
    d['unparsed'] = d.outcome == 'unparseable'
    d['abstained'] = d.outcome.isin(tax.NOT_ATTEMPTED)
    d['no_answer'] = d.outcome.isin(tax.NO_ANSWER)
    assert (d.correct.astype(int) + d.wrong.astype(int) + d.no_answer.astype(int) == 1).all()
    assert (d.correct == d.is_correct).all(), 'a correct row was counted as no answer'
    return d


def frame(d):
    return d.rename(columns={'calculator_name': 'calculator'})[['id', 'seed', 'calculator', 'correct']]


def breakdown(arms, cov):
    rows = []
    for fam in FAMS:
        for arm, d in arms[fam].items():
            for name, sel in [('supported', d.id.isin(cov)), ('unsupported', ~d.id.isin(cov)), ('full', pd.Series(True, index=d.index))]:
                s = d[sel]
                n = len(s)
                c = tax.counts(s.outcome)
                rows.append(dict(family=fam, arm=arm, case_set=name, n_cases=int(s.id.nunique()), n_seeds=int(s.seed.nunique()),
                                 **c, text_return=c['unparseable'],
                                 correct_pct=round(100 * c['correct'] / n, 2), wrong_pct=round(100 * c['incorrect'] / n, 2),
                                 no_answer_pct=round(100 * c['no_answer'] / n, 2),
                                 generation_pct=round(100 * c['generation_failure'] / n, 2),
                                 execution_pct=round(100 * c['execution_failure'] / n, 2),
                                 unparseable_pct=round(100 * c['unparseable'] / n, 2)))
    return pd.DataFrame(rows)


OUTCOME_FLAGS = ['is_correct', 'correct', 'wrong', 'no_answer', 'abstained', 'unparsed']


def gold_first(fallback, cov):
    """Gold-Solve on the 440 cases its library covers, the fallback arm on the
    rest, per (case, seed)."""
    g = fallback.copy()
    g['library'] = g.id.isin(cov)
    g['is_correct'] = g.library | g.is_correct
    g.loc[g.library, ['abstained', 'unparsed', 'no_answer', 'wrong']] = False
    g.loc[g.library, 'correct'] = True
    g.loc[g.library, 'outcome'] = 'correct'
    return g


def extract_first(a5, fallback):
    """Extract-Solve wherever it returns an answer, the fallback arm on the
    rows where it abstains, per (case, seed)."""
    m = a5.merge(fallback, on=['id', 'seed'], suffixes=('_lib', '_prog'))
    x = m[['id', 'seed', 'calculator_name_lib']].rename(columns={'calculator_name_lib': 'calculator_name'})
    x['library'] = ~m.abstained_lib.astype(bool)
    for c in OUTCOME_FLAGS + ['outcome']:
        x[c] = np.where(x.library, m[f'{c}_lib'], m[f'{c}_prog'])
    return x


def hybrids(arms, cov):
    """Per (case, seed) fallback rules, no new calls."""
    out = {}
    for fam in FAMS:
        out[fam] = {}
        for name, (lib, fb) in HYBRIDS.items():
            out[fam][name] = gold_first(arms[fam][fb], cov) if lib == 'A4' else extract_first(arms[fam][lib], arms[fam][fb])
    return out


def hybrid_row(h, fam, name):
    per = h.groupby('seed').correct.mean() * 100
    return dict(family=fam, hybrid=name, n_cases=int(h.id.nunique()), n_seeds=int(h.seed.nunique()), n_rows=len(h),
                acc=round(100 * h.correct.mean(), 2), acc_seed_sd=round(float(per.std(ddof=1)), 2),
                library_share=round(100 * h.library.mean(), 2), no_answer_pct=round(100 * h.no_answer.mean(), 2))


def hybrid_table(arms, hyb):
    rows = []
    for fam in FAMS:
        for name, comps in HYBRID_REFERENCES.items():
            h = hyb[fam][name]
            base = hybrid_row(h, fam, name)
            for ref in comps:
                g = paired_gap(frame(h), frame(arms[fam][ref]))
                rows.append(dict(**base, reference=ref, ref_acc=g['ref_acc'], diff_pp=g['diff_pp'], case95=g['case95'],
                                 cluster95=g['cluster95'], perm_p=g['perm_p'], wins=g['wins'], losses=g['losses'], mcnemar_p=g['mcnemar_p']))
    return pd.DataFrame(rows)


def fallback_diffs(hyb):
    """The one contrast the third review asked for: the same library-first
    baseline with the Program-Solve fallback minus the same baseline with the
    Open-book arithmetic fallback, on the same cases and seeds."""
    rows = []
    for fam in FAMS:
        for prog, arith in FALLBACK_PAIRS:
            a, b = hyb[fam][prog], hyb[fam][arith]
            g = paired_gap(frame(a), frame(b))
            rows.append(dict(family=fam, baseline=prog, program_fallback=prog, arithmetic_fallback=arith,
                             library_share=round(100 * a.library.mean(), 2),
                             program_acc=g['solver_acc'], arithmetic_acc=g['ref_acc'], diff_pp=g['diff_pp'],
                             case95=g['case95'], cluster95=g['cluster95'], perm_p=g['perm_p'],
                             wins=g['wins'], losses=g['losses'], mcnemar_p=g['mcnemar_p'],
                             n_cases=g['n_cases'], n_seeds=g['n_seeds'], n_calc=g['n_calc']))
    return pd.DataFrame(rows)


def settings():
    """One ledger row per setting; values per family where they differ."""
    fams = ['qwen', 'qwen32b', 'mistral', 'phi35']
    man = {}
    for fam in fams:
        for arm in ['A3', 'A3b', 'A5', 'AR', 'E1', 'E4', 'E5']:
            ps = sorted(glob.glob(f'{root(fam)}/{arm}/test/*/*/*/*/all/run_manifest_*.json'))
            if ps:
                man[(fam, arm)] = json.load(open(ps[-1]))
    def per_fam(f):
        return {fam: f(fam) for fam in fams}
    def model(fam):
        return man[(fam, 'A3')]['serving']['served_model_arg']
    def vllm(fam):
        vs = sorted({str(m['environment'].get('vllm_version')) for (f, a), m in man.items() if f == fam and m['environment'].get('vllm_version')})
        return ', '.join(vs) if vs else 'not recorded'
    def env(fam, key):
        vs = sorted({str(m['environment'].get(key)) for (f, a), m in man.items() if f == fam})
        return ', '.join(vs)
    def commit(fam):
        vs = sorted({str(m.get('git', {}).get('commit_sha', ''))[:12] for (f, a), m in man.items() if f == fam and a in ('A3', 'E4', 'E5')})
        return ', '.join(v for v in vs if v)
    def cfg(arm, key, default=None):
        vs = sorted({str(m['config'].get(key, default)) for (f, a), m in man.items() if a == arm})
        return ', '.join(vs)
    def scoring_modes(fam):
        vs = set()
        for arm in ['A3', 'A5', 'E1', 'E4', 'E5']:
            for p in result_files(root(fam), arm, 'all')[:1]:
                vs |= set(pd.read_csv(p, usecols=['scoring_mode']).scoring_mode.dropna().unique())
        return ', '.join(sorted(vs))
    rows = [
        ('Model (Hugging Face id, served by vLLM)', per_fam(model), 'run_manifest serving.served_model_arg'),
        ('Checkpoint revision, Hugging Face snapshot (scope: rerun of the formula-reading arms)',
         per_fam(lambda f: CHECKPOINT_REVISIONS[f]),
         'Hugging Face cache on the serving node; run_manifest dataset.checkpoint_revision pins the benchmark, not the model, and is null'),
        ('Inference server', per_fam(lambda f: 'vLLM ' + vllm(f) + ', one OpenAI-compatible chat request per turn'),
         'run_manifest environment.vllm_version, recorded for the two formula-reading program arms and the reruns; the earlier note-reading runs predate the field'),
        ('Precision', per_fam(lambda f: PRECISION[f] + ', the checkpoint default under the server flag'),
         'slurm/vllm_server.slurm --dtype auto, resolved against each checkpoint config'),
        ('Formula catalogue and prompt-builder version (the code commit each run manifest records)',
         per_fam(commit), 'run_manifest git.commit_sha for the reruns of Open-book arithmetic and the two formula-reading program arms'),
        ('Scoring', per_fam(lambda f: scoring_modes(f) + '; a numeric answer is scored inside the benchmark tolerance, a date exactly'),
         'results CSV scoring_mode column'),
        ('Prompt templates', per_fam(lambda f: 'the prompt builders in the runner, one per arm, reproduced verbatim by rerunning it'),
         'run_medcalc_bench_free_text.py'),
        ('torch and transformers versions (client side)', per_fam(lambda f: env(f, 'torch_version') + ' / ' + env(f, 'transformers_version')), 'run_manifest environment'),
        ('Seeds', per_fam(lambda f: '42, 43, 44, 45, 46'), 'results CSV seed column'),
        ('Temperature, single-call arms (Open-book arithmetic, Page without formula, Extract-Solve extraction, Formulate-Solve tree, the program arms)', per_fam(lambda f: '0.0'), 'run_medcalc_bench_free_text.py execute_method, temperature=0.0'),
        ('Temperature, sampled candidates (recalled Extract-Solve, three votes; Blind + vote, five programs)', per_fam(lambda f: cfg('AR', 'candidate_temperature')), 'run_manifest config.candidate_temperature'),
        ('top-p', per_fam(lambda f: 'not set (server default 1.0)'), 'call_model passes only temperature and max_tokens'),
        ('Max output tokens: note-reading arms (Note only, Note only with gold variables, Open-book arithmetic, Page without formula, recalled Extract-Solve candidates)', per_fam(lambda f: cfg('A3', 'max_tokens')), 'run_manifest config.max_tokens'),
        ('Max output tokens: extraction call (Extract-Solve library, recalled Extract-Solve delegation)', per_fam(lambda f: cfg('A5', 'tool_extraction_max_tokens')), 'run_manifest config.tool_extraction_max_tokens'),
        ('Max output tokens: program arms (Program-Solve and + syntax; Blind Program-Solve and its levers)', per_fam(lambda f: f"{cfg('E4', 'tool_program_max_tokens')}; {cfg('E1', 'tool_program_max_tokens')}"), 'run_manifest config.tool_program_max_tokens'),
        ('Note budget: Page without formula', per_fam(lambda f: cfg('A3b', 'max_case_words') + ' words'), 'run_manifest config.max_case_words'),
        ('Note budget: note-reading arms with a worked example (Note only, Note only with gold variables, recalled Extract-Solve candidates)', per_fam(lambda f: '120 words; the worked example 24 words'), 'build_prompt one_shot_case_words, format_one_shot_example'),
        ('Note budget: Open-book arithmetic, Extract-Solve extraction, Formulate-Solve tree and every program arm',
         per_fam(lambda f: f"the whole note, no cap (cap {cfg('E1', 'tool_extraction_max_case_words')})"),
         'run_manifest config.max_case_words (Open-book arithmetic), tool_extraction_max_case_words (the rest), read by the extraction, tree and program prompts'),
        ('One-shot example', per_fam(lambda f: 'one benchmark case as the worked example; the same case for every seed, except in the two Note only arms, where it changes with the seed'), 'run_manifest config.icl_seed'),
        ('Executor: memory cap', per_fam(lambda f: f'{sb.DEFAULT_MEMORY_MB} MB'), 'program_sandbox.DEFAULT_MEMORY_MB'),
        ('Executor: CPU time cap', per_fam(lambda f: f'{int(sb.DEFAULT_TIMEOUT_SECONDS)} s'), 'program_sandbox.run_program'),
        ('Executor: wall-clock cap', per_fam(lambda f: f'{sb.DEFAULT_TIMEOUT_SECONDS:g} s'), 'program_sandbox.DEFAULT_TIMEOUT_SECONDS'),
        ('Executor: executed-line cap', per_fam(lambda f: f'{sb.MAX_LOOP_ITERATIONS:,} lines'), 'program_sandbox.MAX_LOOP_ITERATIONS'),
        ('Executor: source length cap', per_fam(lambda f: f'{sb.MAX_SOURCE_CHARS:,} characters'), 'program_sandbox.MAX_SOURCE_CHARS'),
        ('Executor: importable modules', per_fam(lambda f: 'the standard ' + ', '.join(sorted(sb.ALLOWED_MODULES)) + ' modules only'), 'program_sandbox.ALLOWED_MODULES'),
        ('Executor: builtins allow-list', per_fam(lambda f: 'a short allow-list of arithmetic, container and type helpers; six exception types; print, whose output is discarded'), 'program_sandbox._CHILD SAFE_BUILTINS'),
        ('Executor: rejected at parse time', per_fam(lambda f: 'dynamic evaluation, file, attribute and global access, string formatting, async and generator syntax, and any name or attribute starting with an underscore'), 'program_sandbox.FORBIDDEN_NAMES, FORBIDDEN_ATTRIBUTES, FORBIDDEN_NODES'),
        ('Executor: interpreter', per_fam(lambda f: 'a fresh isolated interpreter process per program; return value only, printed output ignored'), 'program_sandbox.run_program'),
    ]
    return pd.DataFrame([dict(setting=s, **v, source=src) for s, v, src in rows])


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/review2'); out.mkdir(parents=True, exist_ok=True)
    cov = covered_ids()
    arms = {}
    for fam in FAMS:
        arms[fam] = {}
        for arm in ARMS + ['AR']:
            d = load(fam, 'A3' if arm == 'A4' else arm)
            arms[fam][arm] = classify(d, arm, cov)
    hyb = hybrids(arms, cov)
    for fam in FAMS:
        arms[fam].update(hyb[fam])
    bd = breakdown(arms, cov); bd.to_csv(out / 'breakdown.csv', index=False)
    ht = hybrid_table(arms, hyb); ht.to_csv(out / 'hybrid_baselines.csv', index=False)
    fd = fallback_diffs(hyb); fd.to_csv(out / 'fallback_diffs.csv', index=False)
    st = settings(); st.to_csv(out / 'settings.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 60)
    print(bd.to_string(index=False)); print()
    print(ht.to_string(index=False)); print()
    print(fd.to_string(index=False)); print()
    print(st[['setting', 'qwen', 'qwen32b']].to_string(index=False))


if __name__ == '__main__':
    main()
