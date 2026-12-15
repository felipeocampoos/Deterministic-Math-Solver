"""CMedCalc-Bench (Zhang, Zhu and Wu, EMNLP 2025) as a local dataset for the project runner (second dataset,
external replication; refs #185, #219).

Source: `data/equation.json` (585 equation-based cases over 38 calculators, formula text in Chinese,
gold variables with units) and `data/score.json` (396 rule-based cases over 20 scores) of
github.com/Zhihong-Zhu/CMedCalc-Bench at the pinned commit. Chinese clinical case records. Terms: the
source README (Ethics & Disclaimer) says research evaluation only and the repository has no licence
file; on 1 Nov 2026 (#220) the project owner decided to keep the subset here for research evaluation
only, without contacting the authors (see LICENSE below, provenance.json and the dataset README). The 162 semantic-grade cases and the 401 uncomputable cases are out of scope (no
single number to score). After the drops below the shipped set is 387 decimal cases over 32 equation
calculators and 396 integer cases over the 20 scores (52 calculators; `report.json`).

Mapping to the MedCalc-Bench schema the runner reads (`prepare_hf_medcalc_bench.convert_rows`):
  * Patient Note = the Chinese record; Question in English naming the calculator (Chinese name) and the
    unit; Relevant Entities = the source's gold variables as a Python literal ({name: [value, unit]} for
    equations, the source's extracted-entity dict for scores), so Open-book arithmetic and Program-Solve
    receive exactly what MedCalc-Bench gives them;
  * Ground Truth Answer: equation cases keep the source value (decimal, +-5 percent band); score cases
    are integers or half-points (Caprini uses .5) scored exactly; cases whose answer is a date, a
    gestational age, a range or several values (one per time point) are dropped and counted;
  * formulas.json: equation calculators get the source's Chinese formula text; the 20 scores get the
    English rule text of the matching MedCalc-Bench calculator (`calculator_formulas.CALCULATOR_FORMULAS`),
    so the rule the model is given is the one the project already uses. Names are the Chinese titles,
    which cannot clash with MedCalc-Bench's. The score cases' gold variables keep the source's Chinese
    keys, so for scores the model maps Chinese variable names onto English rule text.

Runner: Open-book arithmetic (A3) and Program-Solve (E4) read formulas.json through
EXTRA_CALCULATOR_FORMULAS_PATH and the dataset directory through the local-dataset loader; both are in
#186, not on main. Without them the Chinese calculator names do not resolve to these formulas.

Usage, from gpt_and_med_lm_evaluation/:
  python adapters/cmedcalc_adapter.py --out datasets/cmedcalc_numeric [--source datasets/cmedcalc_source]
"""
import argparse
import ast
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from calculator_formulas import CALCULATOR_FORMULAS  # noqa: E402

SOURCE_REPO = "Zhihong-Zhu/CMedCalc-Bench"
SOURCE_COMMIT = "3212ff1d3606012581129aa79760ef90574ea605"
SOURCE_FILES = ("data/equation.json", "data/score.json")
LICENSE = ("No licence file in the repository; README (Ethics & Disclaimer): research evaluation only, data curated "
           "from publicly available case materials and anonymised clinician-authored vignettes, no PHI. The authors "
           "have not been contacted. Project owner decision, 1 Nov 2026 (#220): the numeric subset stays in this "
           "repository for research evaluation only under that statement; any other use (commercial use, model "
           "training, redistribution outside this repository) needs the authors' permission.")
TOLERANCE = 0.05
NUM = re.compile(r"^-?\d+(\.\d+)?$")

# the 20 CMedCalc-Bench scores and the MedCalc-Bench calculator whose rule text they get
SCORE_RULES = {
    "急性生理与慢性健康评分II（APACHE II）": "APACHE II Score",
    "查尔森合并症指数（CCI）": "Charlson Comorbidity Index (CCI)",
    "大出血风险HAS-BLED评分": "HAS-BLED Score",
    "全身炎症反应综合征（SIRS）诊断标准": "SIRS Criteria",
    "主要心脏事件HEART评分": "HEART Score",
    "序贯器官衰竭评估（SOFA）评分": "SOFA Score",
    "肝硬化Child-Pugh分级评分": "Child-Pugh Score",
    "房颤卒中风险CHA2DS2-VASc评分": "CHA2DS2-VASc Score",
    "肺栓塞PERC排除标准": "PERC Rule for PE",
    "链球菌咽炎FeverPAIN评分": "FeverPAIN Score for Strep Pharyngitis",
    "肺炎严重程度CURB-65评分": "CURB-65 Score",
    "深静脉血栓Wells评分": "Wells Criteria for DVT",
    "社区获得性肺炎严重程度指数（PSI）评分": "PSI/PORT Score",
    "静脉血栓栓塞Caprini风险评估量表（2005版）": "Caprini Score for VTE",
    "肺栓塞Wells评分": "Wells Criteria for Pulmonary Embolism",
    "修订版心脏风险指数（术前风险评估）": "Revised Cardiac Risk Index for Pre-Operative Risk",
    "格拉斯哥-布拉奇福德出血评分（GBS）": "Glasgow-Blatchford Score",
    "链球菌咽炎Centor评分（改良版/McIsaac标准）": "Centor Criteria (Modified/McIsaac)",
    "美国国立卫生研究院卒中量表(NIHSS)": "NIH Stroke Scale",
    "Glasgow昏迷评分": "Glasgow Coma Scale",
}


def fmt(v: float) -> str:
    return f"{v:.6g}"


def scalar_answer(answer: Any) -> Tuple[Optional[float], str, str]:
    """(value, unit, problem). A single numeric value passes; dates, gestational ages, ranges and
    several-valued answers (one per time point) do not."""
    if isinstance(answer, dict) and "value" in answer:
        v, unit = str(answer.get("value", "")).strip(), str(answer.get("unit", "")).strip()
        if unit in ("日期", "孕周") or re.search(r"[周天/]", v) and not NUM.match(v):
            return None, unit, "date or gestational age"
        if "-" in v[1:] or "~" in v or "～" in v or v.startswith(("<", ">")):
            return None, unit, "range or bound answer"
        if not NUM.match(v):
            return None, unit, f"non-numeric value {v!r}"
        return float(v), unit, ""
    if isinstance(answer, dict):
        return None, "", "several values (one per time point)"
    v = str(answer).strip()
    if NUM.match(v):
        return float(v), "", ""
    return None, "", f"non-numeric value {v!r}"


def entities(record: Dict[str, Any], kind: str) -> Tuple[Optional[Dict[str, Any]], str]:
    raw = record.get("input_params_final") if kind == "equation" else record.get("extracted_entities_final")
    if isinstance(raw, str):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None, "entities not a Python literal"
    if not isinstance(raw, dict) or not raw:
        return None, "no entities"
    return raw, ""


def to_case(record: Dict[str, Any], kind: str, index: int) -> Tuple[Optional[Dict[str, str]], str]:
    name = " ".join(str(record.get("指标名称", "")).split())
    if kind == "score" and name not in SCORE_RULES:
        return None, f"no rule text for {name}"
    value, unit, problem = scalar_answer(record.get("answer_final"))
    if problem:
        return None, problem
    ents, problem = entities(record, kind)
    if problem:
        return None, problem
    note = str(record.get("record_final", "")).strip()
    if not note:
        return None, "empty record"
    if kind == "score":
        integral = abs(value - round(value)) < 1e-9 or abs(value * 2 - round(value * 2)) < 1e-9  # Caprini half points
        out_type = "integer" if integral else "decimal"
    else:
        out_type = "decimal"
    lo, hi = (value, value) if out_type == "integer" else sorted((value * (1 - TOLERANCE), value * (1 + TOLERANCE)))
    unit_text = f" in {unit}" if unit and kind == "equation" else ""
    row = {
        "Note ID": f"cmedcalc-{kind}-{record['id']}",
        "Row Number": str(index),
        "Patient Note": note,
        "Question": f"Using the {name}, what is the patient's value{unit_text}? Answer with a single number.",
        "Relevant Entities": repr(ents),
        "Ground Truth Answer": fmt(value),
        "Lower Limit": fmt(lo),
        "Upper Limit": fmt(hi),
        "Ground Truth Explanation": " ".join(str(record.get("explanation_final", "")).split()) or "computed by the source's formula on the stated inputs",
        "Calculator Name": name,
        "Category": " ".join(str(record.get("科室", "")).split()) or "general",
        "Output Type": out_type,
        "Note Type": f"CMedCalc-Bench {kind} (real Chinese record)",
    }
    return row, ""


def formula_text(record: Dict[str, Any], kind: str) -> str:
    name = " ".join(str(record.get("指标名称", "")).split())
    if kind == "score":
        return CALCULATOR_FORMULAS[SCORE_RULES[name]]
    return " ".join(str(record.get("formula", "")).split())


def build(equation: List[Dict[str, Any]], score: List[Dict[str, Any]], out: Path) -> Dict[str, Any]:
    rows, formulas, dropped, by_calc = [], {}, Counter(), Counter()
    for kind, records in (("equation", equation), ("score", score)):
        for r in records:
            row, problem = to_case(r, kind, len(rows))
            if row is None:
                dropped[f"{kind}: {problem}"] += 1
                continue
            rows.append(row); by_calc[row["Calculator Name"]] += 1
            formulas.setdefault(row["Calculator Name"], formula_text(r, kind))
    missing_rule = sorted(v for v in SCORE_RULES.values() if v not in CALCULATOR_FORMULAS)
    if missing_rule:
        raise SystemExit(f"MedCalc-Bench rule text missing for {missing_rule}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "test.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    (out / "formulas.json").write_text(json.dumps(formulas, ensure_ascii=False, indent=1), encoding="utf-8")
    notes = sorted(len(x["Patient Note"]) for x in rows)
    calcs_by_type: Dict[str, set] = {}
    for x in rows:
        calcs_by_type.setdefault(x["Output Type"], set()).add(x["Calculator Name"])
    report = dict(cases=len(rows), calculators=len(formulas),
                  calculators_by_output_type={k: len(v) for k, v in calcs_by_type.items()}, by_kind=dict(Counter(x["Note Type"].split()[1] for x in rows)),
                  output_type=dict(Counter(x["Output Type"] for x in rows)), cases_per_calculator=dict(Counter(by_calc.values())),
                  note_chars_median=notes[len(notes) // 2] if notes else 0, dropped=dict(dropped), source_cases=len(equation) + len(score))
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "provenance.json").write_text(json.dumps({
        "source_repo": SOURCE_REPO, "source_commit": SOURCE_COMMIT, "source_files": list(SOURCE_FILES), "license": LICENSE,
        "adapter": "adapters/cmedcalc_adapter.py", "paper": "Zhang, Zhu and Wu, CMedCalc-Bench, EMNLP 2025 main, DOI 10.18653/v1/2025.emnlp-main.1302",
        "rule": "equation cases: source value as decimal gold with a 5 percent band, Chinese formula text as the formula; score cases: "
                "integer (or half-point) gold scored exactly, English rule text of the matching MedCalc-Bench calculator as the formula; "
                "gold variables = the source's input_params_final / extracted_entities_final as a Python literal; dates, gestational ages, "
                "ranges and several-valued answers dropped; semantic and uncomputable subsets not included",
        "language": "notes and calculator names in Chinese; questions and score rules in English"}, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def fetch(cache: Path) -> Tuple[Path, Path]:
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in SOURCE_FILES:
        target = cache / Path(f).name
        if not target.exists():
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}/{f}", target)
        paths.append(target)
    return paths[0], paths[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("datasets/cmedcalc_numeric"))
    ap.add_argument("--source", type=Path, default=Path("datasets/cmedcalc_source"), help="directory holding equation.json and score.json (downloaded if absent)")
    a = ap.parse_args()
    eq_path, sc_path = fetch(a.source)
    report = build(json.loads(eq_path.read_text(encoding="utf-8")), json.loads(sc_path.read_text(encoding="utf-8")), a.out)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
