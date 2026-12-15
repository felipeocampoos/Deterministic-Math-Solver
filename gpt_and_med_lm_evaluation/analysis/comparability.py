"""Comparability guard for paired contrasts between two runs.

The lesson of #234: a 15.95 pp "note-budget" gap between two gpt-oss A3 runs was mostly a formula
catalogue change (the 3 Sep run used the pre-audit catalogue at 76b63d7; 33 of the formula texts
changed on 5 and 6 Sep). Nothing in the pipeline compared the two runs' configurations before
`paired_gap` subtracted them. This module does.

    from comparability import assert_comparable
    assert_comparable(manifest_a, manifest_b, repo_root, allow={"config.tool_program_max_tokens"})

or, from gpt_and_med_lm_evaluation/:

    python analysis/comparability.py <run_manifest_a.json> <run_manifest_b.json> [--allow KEY ...]

What is compared (flattened manifest keys):
- the patient-note budget the method applies (`applied_note_budget`): config.tool_extraction_max_case_words for the
  extract, formulate and program arms (0 = whole note; the manifest still records the command-line max_case_words there,
  which those arms ignore), config.max_case_words for direct, open-book and the other prompt arms, and for the one-shot
  arms the effective cap build_prompt applies to the patient note, min(config.max_case_words,
  config.one_shot_case_words) for runs before e90d83c9 (#270, where 0 or less on either side means
  whole note) and the positive cap for commits containing e90d83c9 (_combine_word_caps; 0 only when
  both are 0 or less), plus a warning when a boundary pair's commit cannot be checked (the worked example
  has its own 24-word cap, which is not a note budget); the router gets the one-shot cap and the extraction cap; an
  unknown method compares all three keys. The budget is compared by value, so a 250-word one-shot run
  (one_shot_case_words 250) and a 250-word open-book run read the same note;
- dataset: dataset.dataset_id, dataset.revision, dataset.split (the counterfactual original and edited sets differ
  only in dataset_id);
- case set and formula text: config.calculator_subset, config.case_ids_file, config.formula_mode and, when either run
  is not "correct", config.formula_mapping_seed. case_ids_file (a116e66) and formula_mode with its seed (b2f169f)
  entered the manifest in the commit that added the option, and a calculator_subset other than "all" also prefixes
  the output directory ("covered_all"), so an older manifest without one of these keys ran the default ("all", "",
  "correct", 0);
- formula catalogue: a fingerprint of CALCULATOR_FORMULAS and FORMULA_ALIASES in calculator_formulas.py
  at each manifest's git.commit_sha, read from git history (so code changes that leave the texts alone
  do not count). A commit that is not in the local history, or a manifest whose git.commit_sha is null or
  empty (27 committed manifests), makes the catalogue unverifiable, which is an error unless "catalogue"
  is allowed: the committed gpt-oss E4 records 5777f61, which is only on the unmerged
  results/gptoss120b-programsolve-56 branch.
Any key in `allow` is reported but not raised (arms that differ by design pass their design keys).
A key recorded on neither side is also a difference ("not recorded on either side").

Reported as warnings, never raised: serving stack and model provenance (vLLM, torch, transformers,
openai client, Python, model revision) and generation flags (model, max_tokens, entity mode, formula
suppression, and the program arm's formula given, open book, entities given, repair attempts, votes
and Python hint). The manifests' config block has recorded entity_mode wrongly before, and the
September program runs record none of the program flags (E4 and E5 differ only in the per-case
program_python_hint column), so for those flags the per-case CSV columns are authoritative; pass the
results CSVs as csv_a/csv_b (--csv-a/--csv-b) to compare them. Two program-arm runs whose manifests
record none of the program flags get a warning saying so.
The per-case formula text is compared per calculator, as (calculator_name, formula_text_hash) pairs:
a placebo that hands each calculator a sibling's text uses the same set of hashes as the correct run,
so comparing the set of hashes alone would pass it. A pair difference, or a formula_mode difference,
in the CSVs is a blocking difference (key "per_case.formula_text_hash" / "per_case.formula_mode");
a column present in only one CSV is a warning.
The manifests record only a dirty/clean flag (most committed runs are dirty from an untracked venv),
so a dirty worktree is reported as information, not as a warning.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

NOTE_BUDGET_KEYS = ("config.max_case_words", "config.one_shot_case_words", "config.tool_extraction_max_case_words")
MAX_WORDS, ONE_SHOT_WORDS, EXTRACT_WORDS = NOTE_BUDGET_KEYS
# Which budget each method applies, from run_medcalc_bench_free_text.py: the tool arms read the note with
# `_extraction_max_case_words(args)` (0 = whole note); direct and the other prompt arms with `args.max_case_words`;
# the one-shot prompts (one_shot_cot, its BODHI wrapper, one-shot self-consistency and the router's candidate stage
# all build the one_shot_cot prompt) cap the patient note at min(max_case_words, one_shot_case_words) in build_prompt,
# and truncate_words treats a cap of 0 or less as the whole note.
EXTRACTION_METHODS = {"medcalc_tool_extract_solve", "medcalc_tool_formulate_solve", "medcalc_tool_formulate_solve_vote",
                      "medcalc_tool_formulate_solve_repair", "medcalc_tool_program_solve"}
ONE_SHOT_METHODS = {"one_shot_cot", "medcalc_bodhi_one_shot_cot", "medcalc_one_shot_self_consistency"}
MAX_WORDS_METHODS = {"direct", "zero_shot_cot", "medcalc_open_book", "medcalc_open_book_bodhi", "medcalc_open_book_self_consistency",
                     "medcalc_tool_open_book_solve", "medcalc_bodhi_zero_shot_cot", "medcalc_bodhi_real_two_pass",
                     "medcalc_bodhi_tool_verified", "medcalc_semantic_gate", "medcalc_uncertainty_consistency_gate",
                     "medcalc_selective_semantic_gate"}
ROUTER_METHODS = {"medcalc_tool_router"}
DATASET_KEYS = ("dataset.dataset_id", "dataset.revision", "dataset.split")
# blocking config keys with the runner default an older manifest that does not record them ran
CONFIG_DEFAULTS = {"config.calculator_subset": "all", "config.case_ids_file": "", "config.formula_mode": "correct",
                   "config.formula_mapping_seed": 0}
PROGRAM_METHODS = {"medcalc_tool_program_solve"}
PROGRAM_KEYS = ("config.program_formula_given", "config.program_open_book", "config.program_entities_given",
                "config.program_repair_attempts", "config.program_votes", "config.program_python_hint")
WARN_KEYS = ("environment.vllm_version", "environment.torch_version", "environment.transformers_version",
             "environment.openai_client_version", "environment.python_version", "dataset.checkpoint_revision",
             "config.model", "config.max_tokens", "config.tool_program_max_tokens", "config.entity_mode", "config.suppress_formula",
             *PROGRAM_KEYS)
CASE_COLUMNS = ("entity_mode", "suppress_formula", "formula_mode", "formula_text_hash", "program_open_book",
                "program_entities_given", "program_repair_attempts", "program_votes", "program_python_hint")
BLOCKING_CASE_COLUMNS = ("formula_mode", "formula_text_hash")
ONE_SHOT_CAP = "min(config.max_case_words, config.one_shot_case_words)"
POST_270_ONESHOT_COMMIT = "e90d83c932761f281c0d46fa522adc7e5819791f"
_MISSING = object()
CATALOGUE_PATH = "gpt_and_med_lm_evaluation/calculator_formulas.py"


class ComparabilityError(ValueError):
    pass


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def load_manifest(path) -> dict:
    return flatten(json.loads(Path(path).read_text()))


@lru_cache(maxsize=64)
def catalogue_fingerprint(commit: str, repo_root: str) -> tuple[str, int] | None:
    """(sha256[:12], number of formula texts) of the catalogue at `commit`, or None if unavailable."""
    if not commit:
        return None
    r = subprocess.run(["git", "-C", repo_root, "show", f"{commit}:{CATALOGUE_PATH}"], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    # exec runs the whole snapshot: 23 entries are added with .update() after the literal, so
    # ast.literal_eval would miss them. Since #236 the module uses __file__, so it is supplied; the
    # extra-formulas hook reads EXTRA_CALCULATOR_FORMULAS_PATH, so that variable is removed while the
    # snapshot runs and the fingerprint does not depend on the caller's shell.
    ns: dict = {"__name__": "calculator_formulas_snapshot",
                "__file__": str(Path(repo_root) / CATALOGUE_PATH)}
    saved = os.environ.pop("EXTRA_CALCULATOR_FORMULAS_PATH", None)
    try:
        exec(compile(r.stdout, f"{commit}:{CATALOGUE_PATH}", "exec"), ns)
    finally:
        if saved is not None:
            os.environ["EXTRA_CALCULATOR_FORMULAS_PATH"] = saved
    texts, aliases = ns.get("CALCULATOR_FORMULAS", {}), ns.get("FORMULA_ALIASES", {})
    blob = json.dumps([texts, aliases], sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()[:12], len(texts)


@lru_cache(maxsize=64)
def _has_positive_oneshot_rule(commit: str, repo_root: str | None) -> bool | None:
    """Return True if commit contains e90d83c9 (_combine_word_caps), False if pre-e90d83c9, None if unknown."""
    if not commit or not repo_root:
        return None
    for ref in (commit, POST_270_ONESHOT_COMMIT):
        chk = subprocess.run(["git", "-C", repo_root, "cat-file", "-e", f"{ref}^{{commit}}"], capture_output=True)
        if chk.returncode != 0:
            return None
    r = subprocess.run(
        ["git", "-C", repo_root, "merge-base", "--is-ancestor", POST_270_ONESHOT_COMMIT, commit],
        capture_output=True,
    )
    if r.returncode == 0:
        return True
    if r.returncode == 1:
        return False
    return None


def _one_shot_cap(m: dict, repo_root: str | None = None) -> tuple[str, object]:
    """The patient-note cap applied to a one-shot prompt: pre-e90d83c9 uses 0 when either cap <= 0;
    commits containing e90d83c9 use the positive cap (_combine_word_caps) and 0 only when both <= 0."""
    mx, os_ = m.get(MAX_WORDS, _MISSING), m.get(ONE_SHOT_WORDS, _MISSING)
    missing = [k for k, v in ((MAX_WORDS, mx), (ONE_SHOT_WORDS, os_)) if v is _MISSING or v is None]
    if missing:
        return " and ".join(missing), _MISSING
    try:
        mx, os_ = int(mx), int(os_)
    except (TypeError, ValueError):
        return ONE_SHOT_CAP, (mx, os_)
    if mx <= 0 and os_ <= 0:
        return ONE_SHOT_CAP, 0
    if mx > 0 and os_ > 0:
        return ONE_SHOT_CAP, min(mx, os_)
    if _has_positive_oneshot_rule(_commit(m), str(repo_root) if repo_root else None) is True:
        return ONE_SHOT_CAP, max(mx, os_)
    return ONE_SHOT_CAP, 0


def applied_note_budget(m: dict, repo_root: str | None = None) -> tuple[tuple[str, object], ...]:
    """The (label, value) pairs of the note budget this run's method applies; an unknown method gets all three keys
    (the old behaviour), so nothing passes silently. Value `_MISSING` means the manifest does not record it."""
    method = m.get("config.method")
    if method in EXTRACTION_METHODS:
        return ((EXTRACT_WORDS, m.get(EXTRACT_WORDS, _MISSING)),)
    if method in MAX_WORDS_METHODS:
        return ((MAX_WORDS, m.get(MAX_WORDS, _MISSING)),)
    if method in ONE_SHOT_METHODS:
        return (_one_shot_cap(m, repo_root),)
    if method in ROUTER_METHODS:
        return (_one_shot_cap(m, repo_root), (EXTRACT_WORDS, m.get(EXTRACT_WORDS, _MISSING)))
    return tuple((k, m.get(k, _MISSING)) for k in NOTE_BUDGET_KEYS)


def _budget_text(pairs) -> str:
    def one(k, v):
        if v is _MISSING:
            return f"not recorded ({k})"
        return f"{'whole note' if v == 0 and k != ONE_SHOT_WORDS else v} ({k})"
    return "; ".join(one(k, v) for k, v in pairs)


def _commit(m: dict) -> str:
    """git.commit_sha as a string; a JSON null (27 committed manifests) or an absent key is ''."""
    c = m.get("git.commit_sha")
    return c if isinstance(c, str) else ""


def compare(a: dict, b: dict, repo_root, fingerprint=catalogue_fingerprint) -> tuple[list, list]:
    """Return (differences, warnings). Each difference is (key, value_a, value_b)."""
    diffs, warns = [], []
    repo_str = str(repo_root) if repo_root else None
    pa, pb = applied_note_budget(a, repo_str), applied_note_budget(b, repo_str)
    if tuple(v for _, v in pa) != tuple(v for _, v in pb) or any(v is _MISSING for _, v in pa + pb):
        # unrecorded on one side or on both is a difference; the applied budget is compared by value, not by key
        both_missing = all(v is _MISSING for _, v in pa) and all(v is _MISSING for _, v in pb)
        diffs.append(("note_budget", "not recorded on either side" if both_missing else _budget_text(pa),
                      "" if both_missing else _budget_text(pb)))
    for side, m in (("a", a), ("b", b)):
        if m.get("config.method") in (ONE_SHOT_METHODS | ROUTER_METHODS):
            mx, os_ = m.get(MAX_WORDS, _MISSING), m.get(ONE_SHOT_WORDS, _MISSING)
            if mx is not _MISSING and os_ is not _MISSING and mx is not None and os_ is not None:
                try:
                    mxi, osi = int(mx), int(os_)
                except (TypeError, ValueError):
                    mxi = osi = None
                if mxi is not None and (mxi <= 0) != (osi <= 0) and _has_positive_oneshot_rule(_commit(m), repo_str) is None:
                    warns.append(f"run {side} ({_commit(m)[:7] or 'commit not recorded'}): one-shot cap has one <=0 "
                                 "and one positive bound on unverified commit; assumed pre-e90d83c9 whole-note rule")
    for k in DATASET_KEYS:
        va, vb = a.get(k, _MISSING), b.get(k, _MISSING)
        if va is _MISSING and vb is _MISSING:
            diffs.append((k, "not recorded on either side", ""))
        elif va != vb:  # a key the older runner did not write counts as a difference
            diffs.append((k, "not recorded" if va is _MISSING else va, "not recorded" if vb is _MISSING else vb))
    cfg = {k: (a.get(k, d), b.get(k, d)) for k, d in CONFIG_DEFAULTS.items()}
    for k, (va, vb) in cfg.items():
        if k == "config.formula_mapping_seed" and cfg["config.formula_mode"] == ("correct", "correct"):
            continue  # the mapping seed only selects the placebo text
        if va != vb:
            diffs.append((k, va, vb))
    for k in WARN_KEYS:
        if a.get(k) != b.get(k):
            warns.append(f"{k}: {a.get(k, 'not recorded')!r} vs {b.get(k, 'not recorded')!r}")
    if (a.get("config.method") in PROGRAM_METHODS and b.get("config.method") in PROGRAM_METHODS
            and not any(k in m for k in PROGRAM_KEYS for m in (a, b))):
        warns.append("program flags (formula given, open book, entities given, repair attempts, votes, Python hint) "
                     "not recorded in either manifest; compare the per-case CSV columns with --csv-a/--csv-b")
    ca, cb = _commit(a), _commit(b)
    fa = fingerprint(ca, str(repo_root)) if ca else None
    fb = fingerprint(cb, str(repo_root)) if cb else None
    if fa is None or fb is None:  # two unrecorded commits are not a match either
        missing = [c[:7] or "(none)" for c, f in ((ca, fa), (cb, fb)) if f is None]
        why = "commit not recorded or not in local history: " if not (ca and cb) else "commit not in local history: "
        diffs.append(("catalogue", "unverifiable", why + ", ".join(missing)))
    elif fa != fb:
        diffs.append(("catalogue", f"{ca[:7]} {fa[0]} ({fa[1]} texts)", f"{cb[:7]} {fb[0]} ({fb[1]} texts)"))
    return diffs, warns


def dirty_info(a: dict, b: dict) -> list:
    return [f"run {side} ({_commit(m)[:7] or 'commit not recorded'}) has git.dirty_worktree set "
            "(tracked or untracked not recorded)" for side, m in (("a", a), ("b", b)) if m.get("git.dirty_worktree")]


def case_columns(path) -> dict:
    """Distinct values of the authoritative per-case columns in a results CSV (absent columns skipped);
    formula_text_hash is collected as (calculator_name, formula_text_hash) pairs."""
    csv.field_size_limit(10**9)
    out: dict = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            for c in CASE_COLUMNS:
                if c not in row:
                    continue
                v = (row.get("calculator_name", ""), row[c]) if c == "formula_text_hash" else row[c]
                out.setdefault(c, set()).add(v)
    return out


def _case_diff_text(c, va, vb) -> str:
    if c == "formula_text_hash":
        per_a, per_b = {}, {}
        for d, vals in ((per_a, va), (per_b, vb)):
            for calc, h in vals:
                d.setdefault(calc, set()).add(h)
        calcs = sorted(k for k in set(per_a) | set(per_b) if per_a.get(k) != per_b.get(k))
        shown = ", ".join(f"{k}: {sorted(per_a.get(k, []))[:1]} vs {sorted(per_b.get(k, []))[:1]}" for k in calcs[:2])
        return f"{len(calcs)} calculators differ ({shown})"
    return f"{sorted(va)[:3]} vs {sorted(vb)[:3]}"


def compare_case_columns(csv_a, csv_b) -> tuple[list, list]:
    """(differences, warnings) from the per-case columns. formula_text_hash is compared per calculator and, with
    formula_mode, is a blocking difference when both CSVs record it; a column recorded in only one CSV, and a
    difference in the other columns, is a warning."""
    ca, cb = case_columns(csv_a), case_columns(csv_b)
    diffs, warns = [], []
    for c in CASE_COLUMNS:
        if c not in ca and c not in cb:
            continue
        if (c in ca) != (c in cb):
            side = "a" if c in ca else "b"
            warns.append(f"per-case {c}: recorded only in csv {side} ({_case_diff_text(c, ca.get(c, set()), cb.get(c, set()))})")
            continue
        if ca[c] == cb[c]:
            continue
        if c in BLOCKING_CASE_COLUMNS:
            diffs.append((f"per_case.{c}", _case_diff_text(c, ca[c], cb[c]), ""))
        else:
            warns.append(f"per-case {c}: {_case_diff_text(c, ca[c], cb[c])}")
    return diffs, warns


def assert_comparable(a, b, repo_root, allow=(), fingerprint=catalogue_fingerprint, csv_a=None, csv_b=None) -> list:
    """Raise ComparabilityError on any difference not in `allow`; return the allowed differences,
    the warnings and the information lines."""
    a = load_manifest(a) if not isinstance(a, dict) else a
    b = load_manifest(b) if not isinstance(b, dict) else b
    diffs, warns = compare(a, b, repo_root, fingerprint)
    if csv_a and csv_b:
        case_diffs, case_warns = compare_case_columns(csv_a, csv_b)
        diffs += case_diffs
        warns += case_warns
    allowed = set(allow)
    if allowed & {"note_budget", *NOTE_BUDGET_KEYS}:  # the three old keys still allow a note-budget difference
        allowed.add("note_budget")
    blocking = [d for d in diffs if d[0] not in allowed]
    if blocking:
        raise ComparabilityError("runs are not comparable: " + "; ".join(f"{k}: {x!r} vs {y!r}" for k, x, y in blocking))
    return ([d for d in diffs if d[0] in allowed] + [("warning", w, "") for w in warns]
            + [("info", i, "") for i in dirty_info(a, b)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest_a"); ap.add_argument("manifest_b")
    ap.add_argument("--allow", action="append", default=[], help="difference key to accept (repeatable)")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--csv-a"); ap.add_argument("--csv-b")
    args = ap.parse_args(argv)
    try:
        notes = assert_comparable(args.manifest_a, args.manifest_b, args.repo_root, set(args.allow),
                                  csv_a=args.csv_a, csv_b=args.csv_b)
    except ComparabilityError as e:
        print(f"NOT COMPARABLE: {e}"); return 1
    print("comparable" + "".join(f"\n  {k}: {x} {y}".rstrip() for k, x, y in notes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
