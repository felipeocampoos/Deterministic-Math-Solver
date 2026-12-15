import json
from pathlib import Path

import pytest

from adapters import cmedcalc_adapter as m


def test_scalar_answer_classes():
    assert m.scalar_answer({"value": "24.8", "unit": "kg/m²"}) == (24.8, "kg/m²", "")
    assert m.scalar_answer("7") == (7.0, "", "")
    assert m.scalar_answer({"value": "2014/09/12", "unit": "日期"})[2] == "date or gestational age"
    assert m.scalar_answer({"value": "14周1天", "unit": "孕周"})[2] == "date or gestational age"
    assert m.scalar_answer({"value": "29.2～39.2", "unit": ""})[2] == "range or bound answer"
    assert m.scalar_answer({"a": {"value": "1", "unit": ""}, "b": {"value": "2", "unit": ""}})[2].startswith("several values")


def test_to_case_equation_and_score():
    eq = {"id": 7, "指标名称": "体重指数(BMI)", "科室": "一般通用", "formula": "BMI=体重/身高^2", "record_final": "27岁女性，体重65kg，身高1.62m。",
          "input_params_final": {"weight": [65.0, "kg"], "height": [1.62, "m"]}, "answer_final": {"value": "24.8", "unit": "kg/m²"}, "explanation_final": "65/1.62^2"}
    row, problem = m.to_case(eq, "equation", 0)
    assert problem == "" and row["Output Type"] == "decimal" and row["Ground Truth Answer"] == "24.8" and row["Lower Limit"] == "23.56"
    assert row["Note ID"] == "cmedcalc-equation-7" and "in kg/m²" in row["Question"] and eval(row["Relevant Entities"]) == eq["input_params_final"]
    sc = {"id": 3, "指标名称": "Glasgow昏迷评分", "科室": "急危重症", "record_final": "睁眼4分，语言5分，运动6分。",
          "extracted_entities_final": "{'睁眼': 4, '语言': 5, '运动': 6}", "answer_final": "15", "explanation_final": "4+5+6"}
    row, problem = m.to_case(sc, "score", 1)
    assert problem == "" and row["Output Type"] == "integer" and row["Lower Limit"] == row["Upper Limit"] == "15"
    assert m.formula_text(sc, "score") == m.CALCULATOR_FORMULAS["Glasgow Coma Scale"]
    assert m.to_case(dict(sc, 指标名称="未知评分"), "score", 2)[1].startswith("no rule text")


def test_every_score_rule_exists_in_medcalc_formulas():
    assert all(v in m.CALCULATOR_FORMULAS for v in m.SCORE_RULES.values())


@pytest.mark.skipif(not Path("datasets/cmedcalc_numeric/test.jsonl").exists(), reason="dataset not built")
def test_shipped_dataset_matches_report_and_converts():
    from prepare_hf_medcalc_bench import convert_rows
    rows = [json.loads(l) for l in open("datasets/cmedcalc_numeric/test.jsonl", encoding="utf-8")]
    report = json.load(open("datasets/cmedcalc_numeric/report.json", encoding="utf-8"))
    formulas = json.load(open("datasets/cmedcalc_numeric/formulas.json", encoding="utf-8"))
    assert len(rows) == report["cases"] and len({r["Calculator Name"] for r in rows}) == report["calculators"] == len(formulas)
    by_type = {}
    for r in rows:
        by_type.setdefault(r["Output Type"], set()).add(r["Calculator Name"])
    assert report["calculators_by_output_type"] == {k: len(v) for k, v in by_type.items()}
    assert sum(report["calculators_by_output_type"].values()) == report["calculators"]
    assert len(convert_rows(rows)) == len(rows)
    assert all(r["Calculator Name"] in formulas and formulas[r["Calculator Name"]].strip() for r in rows)
    assert not (set(formulas) & set(m.CALCULATOR_FORMULAS))  # extra formulas never shadow MedCalc-Bench entries
