"""Unit handling in the hand-written library (#249): convert what is known, raise on what is not."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tool_calculators import compute_tool_answer  # noqa: E402


def _v(**kw):
    return {'variables': [dict(name=k.replace('_', ' '), value=v[0], unit=v[1]) for k, v in kw.items()]}


def _answer(name, **kw):
    return float(compute_tool_answer(name, _v(**kw)).answer)


def test_weight_in_grams_is_converted():
    kg = _answer('Body Surface Area Calculator', weight=(3.12, 'kg'), height=(48.0, 'cm'))
    assert _answer('Body Surface Area Calculator', weight=(3120.0, 'g'), height=(48.0, 'cm')) == kg == 0.204


def test_weight_in_pounds_spelled_out_is_converted():
    lbs = _answer('Body Mass Index (BMI)', weight=(150.0, 'lbs'), height=(170.0, 'cm'))
    assert _answer('Body Mass Index (BMI)', weight=(150.0, 'pounds'), height=(170.0, 'cm')) == lbs
    assert lbs != _answer('Body Mass Index (BMI)', weight=(150.0, 'kg'), height=(170.0, 'cm'))


def test_creatinine_in_mg_per_l_and_ascii_umol():
    base = dict(age=(41, 'years'), weight=(72.0, 'kg'), height=(169.0, 'cm'), sex=('Female', ''))
    mgdl = _answer('Creatinine Clearance (Cockcroft-Gault Equation)', creatinine=(0.6, 'mg/dL'), **base)
    assert _answer('Creatinine Clearance (Cockcroft-Gault Equation)', creatinine=(6.0, 'mg/L'), **base) == mgdl
    assert mgdl == pytest.approx(126.85, abs=0.01)
    micro = _answer('Creatinine Clearance (Cockcroft-Gault Equation)', creatinine=(53.04, 'µmol/L'), **base)
    assert _answer('Creatinine Clearance (Cockcroft-Gault Equation)', creatinine=(53.04, 'umol/L'), **base) == micro
    assert micro == pytest.approx(mgdl, rel=0.01)


def test_albumin_gm_per_l_matches_g_per_l():
    base = dict(sodium=(140.0, 'mEq/L'), chloride=(100.0, 'mEq/L'), bicarbonate=(24.0, 'mEq/L'))
    assert _answer('Albumin Corrected Anion Gap', albumin=(30.0, 'gm/L'), **base) == _answer('Albumin Corrected Anion Gap', albumin=(3.0, 'g/dL'), **base)


def test_unknown_unit_raises_instead_of_computing():
    with pytest.raises(ValueError, match="unrecognised unit 'stone' for weight"):
        compute_tool_answer('Body Mass Index (BMI)', _v(weight=(11.0, 'stone'), height=(170.0, 'cm')))


def test_missing_unit_is_still_read_as_canonical():
    assert _answer('Body Mass Index (BMI)', weight=(70.0, ''), height=(170.0, '')) == _answer('Body Mass Index (BMI)', weight=(70.0, 'kg'), height=(170.0, 'cm'))
