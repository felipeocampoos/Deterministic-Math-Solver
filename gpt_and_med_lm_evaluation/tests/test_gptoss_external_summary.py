"""gptoss_external_summary: the bound, the caption limit and the table rows."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'analysis'))
import gptoss_external_summary as ges  # noqa: E402


def test_caption_within_limit():
    assert ges.caption_words(ges.CAPTION) <= ges.MAX_CAPTION_WORDS


def test_empty_as_correct_changes_only_empty_rows():
    df = pd.DataFrame({'id': [1, 2, 3], 'seed': [42] * 3, 'is_correct': [False, False, True], 'empty': [True, False, False]})
    out = ges.empty_as_correct(df)
    assert out.is_correct.tolist() == [True, False, True]
    assert df.is_correct.tolist() == [False, False, True]  # input untouched


def test_tex_rows_and_bound():
    summary = pd.DataFrame([
        dict(set='MedCalc-Bench test set', solver='E4', n_cases=1100, n_calc=55, ref_acc=97.55, diff_pp=-0.8, cluster95='[-2.95, 1.15]'),
        dict(set='MedCalc-Bench test set', solver='E1', n_cases=1100, n_calc=55, ref_acc=97.55, diff_pp=-26.62, cluster95='[-35.53, -18.44]'),
        dict(set='Test-B', solver='E4', n_cases=1096, n_calc=55, ref_acc=91.11, diff_pp=1.46, cluster95='[-0.80, 4.03]'),
        dict(set='Test-B', solver='E1', n_cases=1096, n_calc=55, ref_acc=91.11, diff_pp=-28.07, cluster95='[-36.22, -20.42]'),
        dict(set='MIMIC-IV v1', solver='E4', n_cases=226, n_calc=12, ref_acc=85.75, diff_pp=-2.74, cluster95='[-7.17, 1.96]'),
        dict(set='MIMIC-IV v1', solver='E1', n_cases=226, n_calc=12, ref_acc=85.75, diff_pp=-53.81, cluster95='[-68.11, -38.30]'),
    ])
    bounds = pd.DataFrame([dict(set='Test-B', solver='E4', bound_ref_acc=91.95, bound_diff_pp=0.62, bound_cluster95='[-1.15, 2.47]')])
    out = ges.tex(summary, bounds)
    assert 'MedCalc-Bench test set & 1{,}100 / 55 & 97.55 & $-0.80$ & $[-2.95, 1.15]$ & $-26.62$ & $[-35.53, -18.44]$ \\\\' in out
    assert 'Test-B & 1{,}096 / 55 & 91.11 & $+1.46$ & $[-0.80, 4.03]$' in out
    assert '\\quad lower bound & & 91.95 & $+0.62$ & $[-1.15, 2.47]$ & & \\\\' in out
    assert 'MIMIC-IV v1 & 226 / 12 & 85.75 & $-2.74$' in out
    assert out.count('\\caption{') == 1 and '\\label{tab:gptoss}' in out
