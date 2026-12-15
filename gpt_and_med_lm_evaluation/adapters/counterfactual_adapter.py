"""Counterfactual single-variable edits of MedCalc-Bench Verified test cases (#41).

Question: when one input value is edited so that the correct answer provably changes, does the model
recompute, or return the answer that was correct before the edit (a memorised note-to-answer pair)?

  python adapters/counterfactual_adapter.py --upstream <MedCalc-Bench clone>/calculator_implementations \
      --test <test-00000-of-00001.parquet> --one-shot <one_shot-00000-of-00001.parquet>

Rules, fixed before any model run (task/COUNTERFACTUAL_PREREGISTRATION.md):

1. Gate. The upstream reference implementation, run on the row's own Relevant Entities, must reproduce
   the published Verified answer exactly (decimal: within 1e-6 relative; integer and date: equal).
   Rows that fail are excluded; the edit's new gold is only as good as this gate.
2. Entity. The first numeric entity in dictionary order, excluding age, whose literal value occurs
   exactly once in the note (digit-boundary match, no other spelling of the same value present).
3. Edit. value x 1.30, rounded to the literal's own number of decimal places, written back into the
   note at that one position and into Relevant Entities.
4. New gold from the upstream implementation; band by the dataset's own rule (decimal +-5%, integer
   and date exact). Kept only if the answer changes and the old and new bands are disjoint, so a single
   prediction cannot be scored right on both.

Writes two local dataset directories with identical ids, both readable by
`run_medcalc_bench_free_text.py --dataset <dir>`: `edited/` (the counterfactual cases) and `original/`
(the same cases unedited, the paired control run on the same server and commit), each with
`data/test-*.parquet`, the unedited `data/one_shot-*.parquet`, a README declaring both splits,
`provenance.json` and `report.json`; plus `edits.csv` (one row per kept case: entity, old and new value,
old and new gold, word index of the edit, in-window flags for 120 and 250 words).
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

MULTIPLIER = 1.30
META = {"file path", "explanation function", "calculator name", "type", "question"}
NAME_ALIASES = {"Estimated Date of Conception": "Estimated of Conception"}  # upstream spelling
OUT = Path("datasets/medcalc_counterfactual_v130")
README = """---
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test-*
  - split: one_shot
    path: data/one_shot-*
---
Counterfactual single-variable edits of MedCalc-Bench Verified (issue #41). See provenance.json.
"""


def load_upstream(upstream: Path):
    sys.path.insert(0, str(upstream))
    table = json.loads((upstream / "name_to_python.json").read_text())
    by_name = {v["calculator name"]: k for k, v in table.items()}

    def compute(calc_name: str, entities: dict):
        cid = by_name[NAME_ALIASES.get(calc_name, calc_name)]
        entry = table[cid]
        disp2key = {k: v for k, v in entry.items() if k not in META}
        params = {disp2key.get(k, k): v for k, v in entities.items()}
        fn = getattr(importlib.import_module(Path(entry["file path"]).stem), entry["explanation function"])
        with contextlib.redirect_stdout(io.StringIO()):
            out = fn(params)
        return out["Answer"] if isinstance(out, dict) else out

    return compute


def same_answer(ans, gold: str, otype: str) -> bool:
    if otype == "decimal":
        try:
            a, g = float(ans), float(gold)
        except (TypeError, ValueError):
            return False
        return abs(a - g) <= 1e-6 * max(1.0, abs(g))
    return str(ans).strip() == str(gold).strip() or _int_equal(ans, gold)


def _int_equal(ans, gold) -> bool:
    try:
        return float(ans) == float(gold)
    except (TypeError, ValueError):
        return False


def band(ans, otype: str) -> tuple:
    if otype == "decimal":
        a = float(ans)
        lo, hi = sorted((a * 0.95, a * 1.05))
        return lo, hi
    return ans, ans


def bands_disjoint(old: tuple, new: tuple, otype: str) -> bool:
    if otype == "decimal":
        return new[1] < old[0] or new[0] > old[1]
    return str(old[0]).strip() != str(new[0]).strip() and not _int_equal(old[0], new[0])


def literal_forms(v) -> list[str]:
    if isinstance(v, bool):
        return []
    if isinstance(v, int):
        return [str(v)]
    if isinstance(v, float):
        forms = [repr(v)]
        if v.is_integer():
            forms.append(str(int(v)))
        return list(dict.fromkeys(forms))
    return []


def find_once(note: str, lit: str):
    pat = re.compile(rf"(?<![\d.]){re.escape(lit)}(?![\d]|\.\d)")
    hits = list(pat.finditer(note))
    return hits[0] if len(hits) == 1 else None


def pick_edit(note: str, entities: dict):
    """First numeric non-age entity whose value occurs once in the note under exactly one spelling."""
    for key, val in entities.items():
        if key.strip().lower() == "age":
            continue
        num = val[0] if isinstance(val, list) and val and isinstance(val[0], (int, float)) else val
        forms = literal_forms(num)
        hits = {f: find_once(note, f) for f in forms}
        counts = {f: len(re.findall(rf"(?<![\d.]){re.escape(f)}(?![\d]|\.\d)", note)) for f in forms}
        once = [f for f in forms if hits[f] is not None]
        if len(once) == 1 and sum(counts.values()) == 1:
            return key, num, once[0], hits[once[0]]
    return None


def _unit(val) -> str:
    return str(val[1]) if isinstance(val, list) and len(val) > 1 else ""


UNIT_SYNONYMS = {"beats per minute": ["bpm", "beats", "/min", "per min"], "breaths per minute": ["breaths", "/min", "per min"],
                 "mmhg": ["mm hg", "mmhg"], "°c": ["°c", "c", "degrees"], "°f": ["°f", "f", "degrees"]}


def _unit_follows(note: str, end: int, unit: str) -> bool:
    """Audit only: does the entity's unit (or a common spelling) appear within 15 characters after the edit."""
    if not unit:
        return False
    tail = note[end: end + 15].lower()
    cands = [unit.lower(), unit.lower().split("/")[0]] + UNIT_SYNONYMS.get(unit.lower(), [])
    return any(c and c in tail for c in cands)


def edited_value(num, lit: str):
    ndp = len(lit.split(".")[1]) if "." in lit else 0
    new = round(num * MULTIPLIER, ndp)
    if ndp == 0:
        new = int(new)
        new_lit = str(new)
    else:
        new_lit = f"{new:.{ndp}f}"
    return new, new_lit


def build(test: pd.DataFrame, compute) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    counts = dict(rows=len(test), gate_pass=0, editable=0, answer_changed=0, kept=0)
    kept_orig, kept_edit, edits = [], [], []
    for _, r in test.iterrows():
        otype, calc = r["Output Type"], r["Calculator Name"]
        ents = ast.literal_eval(r["Relevant Entities"])
        try:
            if not same_answer(compute(calc, ents), r["Ground Truth Answer"], otype):
                continue
        except Exception:
            continue
        counts["gate_pass"] += 1
        pick = pick_edit(r["Patient Note"], ents)
        if pick is None:
            continue
        key, num, lit, m = pick
        new_num, new_lit = edited_value(num, lit)
        if new_lit == lit:
            continue
        counts["editable"] += 1
        new_ents = dict(ents)
        new_ents[key] = [new_num] + list(ents[key][1:]) if isinstance(ents[key], list) else new_num
        try:
            new_ans = compute(calc, new_ents)
        except Exception:
            continue
        if same_answer(new_ans, r["Ground Truth Answer"], otype):
            continue
        counts["answer_changed"] += 1
        old_band = (float(r["Lower Limit"]), float(r["Upper Limit"])) if otype == "decimal" else (r["Ground Truth Answer"],) * 2
        new_band = band(new_ans, otype)
        if not bands_disjoint(old_band, new_band, otype):
            continue
        counts["kept"] += 1
        note = r["Patient Note"]
        new_note = note[: m.start()] + new_lit + note[m.end():]
        word_index = len(note[: m.start()].split())
        e = r.copy()
        e["Patient Note"] = new_note
        e["Relevant Entities"] = str(new_ents)
        e["Ground Truth Answer"] = str(new_ans)
        e["Lower Limit"], e["Upper Limit"] = (str(new_band[0]), str(new_band[1]))
        e["Ground Truth Explanation"] = (f"Counterfactual edit (#41): {key} changed from {lit} to {new_lit} "
                                         f"(x{MULTIPLIER}); answer recomputed with the upstream reference implementation.")
        kept_orig.append(r)
        kept_edit.append(e)
        edits.append(dict(id=f"{r['Note ID']}:{r['Row Number']}", calculator_name=calc, output_type=otype,
                          entity=key, old_value=lit, new_value=new_lit, old_gold=r["Ground Truth Answer"],
                          new_gold=str(new_ans), new_lower=new_band[0], new_upper=new_band[1], word_index=word_index,
                          in_window_120=word_index < 120, in_window_250=word_index < 250,
                          note_words=len(note.split()), unit=_unit(ents[key]),
                          context=note[max(0, m.start() - 40): m.end() + 25].replace("\n", " "),
                          unit_follows=_unit_follows(note, m.end(), _unit(ents[key]))))
    return pd.DataFrame(kept_orig), pd.DataFrame(kept_edit), dict(counts=counts, edits=pd.DataFrame(edits))


def write_dir(path: Path, test: pd.DataFrame, one_shot: pd.DataFrame, provenance: dict, report: dict) -> None:
    (path / "data").mkdir(parents=True, exist_ok=True)
    test.to_parquet(path / "data" / "test-00000-of-00001.parquet", index=False)
    one_shot.to_parquet(path / "data" / "one_shot-00000-of-00001.parquet", index=False)
    (path / "README.md").write_text(README)
    (path / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (path / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, type=Path, help="MedCalc-Bench calculator_implementations/")
    ap.add_argument("--test", required=True, type=Path, help="Verified test parquet at the pinned revision")
    ap.add_argument("--one-shot", required=True, type=Path, help="Verified one_shot parquet at the pinned revision")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    test, one_shot = pd.read_parquet(a.test), pd.read_parquet(a.one_shot)
    orig, edit, info = build(test, load_upstream(a.upstream))
    try:
        up_commit = subprocess.run(["git", "-C", str(a.upstream), "rev-parse", "HEAD"], capture_output=True,
                                   text=True, check=True).stdout.strip()
    except Exception:
        up_commit = None
    e = info["edits"]
    report = dict(info["counts"], calculators=int(e.calculator_name.nunique()) if len(e) else 0,
                  in_window_120=int(e.in_window_120.sum()) if len(e) else 0,
                  in_window_250=int(e.in_window_250.sum()) if len(e) else 0, multiplier=MULTIPLIER)
    prov = dict(source="nsk7153/MedCalc-Bench-Verified", revision="5488179295e0493424dadf584adc730a5eea7417",
                test_sha256=sha256(a.test), one_shot_sha256=sha256(a.one_shot), license="CC-BY-SA-4.0 (upstream)",
                gold="upstream reference implementations (ncbi-nlp/MedCalc-Bench calculator_implementations)",
                upstream_commit=up_commit, issue="#41", builder="adapters/counterfactual_adapter.py")
    write_dir(a.out / "edited", edit, one_shot, dict(prov, variant="edited"), report)
    write_dir(a.out / "original", orig, one_shot, dict(prov, variant="original (same ids, unedited)"), report)
    e.to_csv(a.out / "edits.csv", index=False)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
