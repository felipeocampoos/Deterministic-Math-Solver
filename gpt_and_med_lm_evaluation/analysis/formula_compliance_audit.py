"""Formula compliance or arithmetic reliability? Two checks on the committed per-case CSVs.

A reviewer asked whether Program-Solve's large gap over Open-book arithmetic on the calculators the
audit marks replaced_by_guideline (analysis/calculator_audit.csv) comes from formula compliance: in
the arithmetic route the model's memory of the current guideline would compete with the outdated
formula it is handed, while writing code makes it transcribe the supplied text. If so, the
arithmetic route's wrong answers should land on the value the current guideline implies.

Check 1, clustering (MDRD GFR Equation, the one replaced calculator whose modern replacement,
CKD-EPI 2021, needs no input beyond MDRD's own: age, sex, serum creatinine). For every wrong answer,
test whether it falls inside the benchmark's own +/-5% tolerance of each candidate formula a model
could plausibly have used instead: CKD-EPI 2021 (the current guideline), CKD-EPI 2009, MDRD with the
original 186 constant, MDRD with the 1.212 coefficient applied although the patient is not recorded
as Black, and MDRD without the sex coefficient. The benchmark's own formula (MDRD 175, IDMS) is
recomputed first and must reproduce every gold answer, which validates the unit handling.

Check 2, a control the hypothesis makes a prediction about. CKD-EPI 2021 is itself one of the 55
calculators and the audit flags no concern with it: the supplied formula IS the current guideline,
so formula compliance predicts no arithmetic deficit there, while arithmetic reliability predicts
the same deficit as MDRD, since both need non-integer powers of creatinine and age. The script
writes per-calculator accuracy of Open-book arithmetic (A3) and Program-Solve (E4) for the four
replaced calculators and for CKD-EPI.

  python analysis/formula_compliance_audit.py [out_dir]

writes mdrd_wrong_answer_matches.csv and control_accuracy.csv under out_dir
(default output/experiments/formula_compliance/). Same arm loader as analysis/calculator_audit.py.
"""
import ast
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import result_files  # noqa: E402

ROOT = Path('output/experiments')
FAMS = {'qwen': 'medcalc_bench_decomp_ladder_qwen', 'qwen32b': 'medcalc_bench_decomp_ladder_qwen32b'}
ARMS = {'A3': 'Open-book arithmetic', 'E4': 'Program-Solve'}
MDRD = 'MDRD GFR Equation'
CKD_EPI = 'CKD-EPI Equations for Glomerular Filtration Rate'
TOL = 0.05                     # the benchmark's own decimal tolerance, gold +/- 5%
UMOL_PER_MGDL = 88.4           # creatinine unit conversion
COLS = ['id', 'seed', 'is_correct', 'calculator_name', 'relevant_entities', 'ground_truth_answer',
        'parsed_prediction']


def load(root, arm):
    """Every seed of an arm on the full set, the later run winning a duplicated (seed, id)."""
    ps = result_files(root, arm, 'all')
    df = pd.concat([pd.read_csv(p, usecols=lambda c: c in COLS) for p in ps])
    return df.drop_duplicates(['seed', 'id'], keep='last')


def mdrd(age, scr, female, k=175.0, sex_coef=0.742, race_coef=1.0):
    return k * scr ** -1.154 * age ** -0.203 * (sex_coef if female else 1.0) * race_coef


def ckd_epi_2021(age, scr, female):
    kappa, alpha = (0.7, -0.241) if female else (0.9, -0.302)
    return (142 * min(scr / kappa, 1) ** alpha * max(scr / kappa, 1) ** -1.200 * 0.9938 ** age
            * (1.012 if female else 1.0))


def ckd_epi_2009(age, scr, female, black):
    kappa, alpha = (0.7, -0.329) if female else (0.9, -0.411)
    return (141 * min(scr / kappa, 1) ** alpha * max(scr / kappa, 1) ** -1.209 * 0.993 ** age
            * (1.018 if female else 1.0) * (1.159 if black else 1.0))


def race_coef(r):
    return 1.212 if r.black else 1.0


CANDIDATES = {
    'benchmark_mdrd_175': lambda r: mdrd(r.age, r.scr, r.female, race_coef=race_coef(r)),
    'ckd_epi_2021': lambda r: ckd_epi_2021(r.age, r.scr, r.female),
    'ckd_epi_2009': lambda r: ckd_epi_2009(r.age, r.scr, r.female, r.black),
    'mdrd_186_constant': lambda r: mdrd(r.age, r.scr, r.female, k=186.0, race_coef=race_coef(r)),
    'mdrd_race_coef_applied_not_black': lambda r: (mdrd(r.age, r.scr, r.female, race_coef=1.212)
                                                   if not r.black else float('nan')),
    'mdrd_no_sex_coef': lambda r: mdrd(r.age, r.scr, False, race_coef=race_coef(r)),
}


def mdrd_frame(df):
    d = df[df.calculator_name == MDRD].copy()
    ent = d.relevant_entities.map(ast.literal_eval)
    d['age'] = ent.map(lambda e: float(e['age'][0]))
    d['scr'] = ent.map(lambda e: e['creatinine'][0] / (UMOL_PER_MGDL if e['creatinine'][1] != 'mg/dL' else 1.0))
    d['female'] = ent.map(lambda e: e['sex'] == 'Female')
    d['race'] = ent.map(lambda e: e.get('Race'))
    d['black'] = d.race.map(lambda r: isinstance(r, str) and 'black' in r.lower())
    d['gold'] = pd.to_numeric(d.ground_truth_answer)
    d['pred'] = pd.to_numeric(d.parsed_prediction, errors='coerce')
    return d


def within(pred, value):
    return (pred >= value * (1 - TOL)) & (pred <= value * (1 + TOL))


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'formula_compliance')
    out.mkdir(parents=True, exist_ok=True)
    aud = pd.read_csv('analysis/calculator_audit.csv')
    concern = dict(zip(aud.calculator, aud.concern_type))
    keep = [c for c, t in concern.items() if t == 'replaced_by_guideline'] + [CKD_EPI]
    match_rows, control_rows = [], []
    for fam, sub in FAMS.items():
        for arm, arm_name in ARMS.items():
            df = load(ROOT / sub, arm)
            assert df.seed.nunique() == 5 and len(df) == 5500, (fam, arm, df.seed.nunique(), len(df))
            d = mdrd_frame(df)
            bench = d.apply(CANDIDATES['benchmark_mdrd_175'], axis=1)
            assert ((bench / d.gold - 1).abs() < 0.005).all(), f'{fam} {arm}: MDRD recomputation misses gold'
            wrong = d[~d.is_correct.astype(bool)]
            rec = dict(family=fam, arm=arm, arm_name=arm_name, rows=len(d), correct=int(d.is_correct.sum()),
                       wrong=len(wrong), wrong_with_number=int(wrong.pred.notna().sum()))
            for name, fn in CANDIDATES.items():
                rec[f'match_{name}'] = int(within(wrong.pred, wrong.apply(fn, axis=1)).sum()) if len(wrong) else 0
            if len(wrong):
                ratio = wrong.pred / wrong.gold
                rec['wrong_pred_over_gold_median'] = round(float(ratio.median()), 3)
                rec['wrong_pred_over_gold_q25'] = round(float(ratio.quantile(0.25)), 3)
                rec['wrong_pred_over_gold_q75'] = round(float(ratio.quantile(0.75)), 3)
            match_rows.append(rec)
            for calc in keep:
                g = df[df.calculator_name == calc]
                control_rows.append(dict(family=fam, arm=arm, arm_name=arm_name, calculator=calc,
                                         concern_type=concern[calc], rows=len(g),
                                         accuracy=round(100 * float(g.is_correct.mean()), 2)))
    m = pd.DataFrame(match_rows)
    c = pd.DataFrame(control_rows)
    m.to_csv(out / 'mdrd_wrong_answer_matches.csv', index=False)
    c.to_csv(out / 'control_accuracy.csv', index=False)
    print(m.to_string(index=False))
    print(c.pivot_table(index=['calculator', 'concern_type'], columns=['family', 'arm'], values='accuracy').to_string())


if __name__ == '__main__':
    main()
