"""Tests for analysis/comparability.py."""
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import comparability as cp  # noqa: E402

REPO = ROOT.parent


def _m(commit="c1", words=250, rev="r", dirty=False, **extra):
    d = {"git.commit_sha": commit, "git.dirty_worktree": dirty, "config.max_case_words": words,
         "config.one_shot_case_words": 120, "config.tool_extraction_max_case_words": 0,
         "dataset.dataset_id": "nsk7153/MedCalc-Bench-Verified", "dataset.revision": rev, "dataset.split": "test"}
    d.update(extra); return d


def fake_fp(commit, repo):
    return {"c1": ("aaa", 55), "c2": ("aaa", 55), "c3": ("bbb", 55)}.get(commit)


def test_same_config_passes_with_dirty_info():
    notes = cp.assert_comparable(_m(), _m(commit="c2", dirty=True), REPO, fingerprint=fake_fp)
    assert [n[0] for n in notes] == ["info"] and "run b (c2)" in notes[0][1]


def test_stack_drift_warns_not_raises():
    notes = cp.assert_comparable(_m(**{"environment.vllm_version": "0.26.0"}), _m(**{"environment.vllm_version": "0.28.0"}),
                                 REPO, fingerprint=fake_fp)
    assert notes[0][0] == "warning" and "vllm_version" in notes[0][1]


def test_key_missing_on_both_sides_is_a_difference():
    a, b = _m(), _m()
    del a["dataset.split"], b["dataset.split"]
    with pytest.raises(cp.ComparabilityError, match="not recorded on either side"):
        cp.assert_comparable(a, b, REPO, fingerprint=fake_fp)


def test_case_columns_compared(tmp_path):
    for name, h, mode in (("a.csv", "h1", "gold"), ("b.csv", "h2", "none")):
        (tmp_path / name).write_text("id,calculator_name,entity_mode,suppress_formula,formula_text_hash\n"
                                     "x,Calc A,%s,False,%s\n" % (mode, h))
    kw = dict(fingerprint=fake_fp, csv_a=tmp_path / "a.csv", csv_b=tmp_path / "b.csv")
    with pytest.raises(cp.ComparabilityError, match="per_case.formula_text_hash"):  # a formula text change blocks
        cp.assert_comparable(_m(), _m(commit="c2"), REPO, **kw)
    notes = cp.assert_comparable(_m(), _m(commit="c2"), REPO, allow={"per_case.formula_text_hash"}, **kw)
    assert [n[0] for n in notes] == ["per_case.formula_text_hash", "warning"] and "entity_mode" in notes[1][1]


def test_note_budget_blocks_unless_allowed():
    with pytest.raises(cp.ComparabilityError, match="max_case_words"):
        cp.assert_comparable(_m(words=250), _m(words=0), REPO, fingerprint=fake_fp)
    notes = cp.assert_comparable(_m(words=250), _m(words=0), REPO, allow={"config.max_case_words"}, fingerprint=fake_fp)
    assert notes[0][0] == "note_budget"


# Real manifest values of the committed gpt-oss runs (keys as the runner records them).
def _run(method, max_words, one_shot, extraction, commit="c1", **extra):
    d = {"git.commit_sha": commit, "git.dirty_worktree": False, "config.method": method, "config.max_case_words": max_words,
         "config.tool_extraction_max_case_words": extraction, "dataset.dataset_id": "nsk7153/MedCalc-Bench-Verified",
         "dataset.revision": "5488179", "dataset.split": "test"}
    if one_shot is not None:
        d["config.one_shot_case_words"] = one_shot
    d.update(extra); return d


E4 = _run("medcalc_tool_program_solve", 250, 120, 0, **{"config.tool_program_max_tokens": 2048})
E4_8192 = _run("medcalc_tool_program_solve", 250, 120, 0, **{"config.tool_program_max_tokens": 8192})
A3_FULL = _run("medcalc_open_book", 0, 120, 0)
A3_250 = _run("medcalc_open_book", 250, None, 0)


def test_program_arm_and_whole_note_open_book_read_the_same_note():
    # the matched headline contrast of #234: both read the whole note although the program arm records max_case_words 250
    notes = cp.assert_comparable(E4, A3_FULL, REPO, fingerprint=fake_fp)  # raises on any blocking difference
    assert {n[0] for n in notes} <= {"warning"}


def test_whole_note_program_arm_against_250_word_open_book_is_blocked():
    with pytest.raises(cp.ComparabilityError, match="note_budget.*whole note.*250"):
        cp.assert_comparable(E4, A3_250, REPO, allow={"dataset.revision"}, fingerprint=fake_fp)


def test_old_allow_keys_still_allow_a_note_budget_difference():
    notes = cp.assert_comparable(E4, A3_250, REPO, allow={"config.max_case_words", "dataset.revision"}, fingerprint=fake_fp)
    assert ("note_budget" in [n[0] for n in notes])


def test_unknown_method_compares_all_three_keys():
    a, b = _run("medcalc_new_arm", 250, 120, 0), _run("medcalc_new_arm", 0, 120, 0)
    with pytest.raises(cp.ComparabilityError, match="note_budget"):
        cp.assert_comparable(a, b, REPO, fingerprint=fake_fp)


def test_one_shot_and_router_include_the_one_shot_cap():
    a, b = _run("one_shot_cot", 250, 120, 0), _run("one_shot_cot", 250, 60, 0)
    with pytest.raises(cp.ComparabilityError, match="one_shot_case_words"):
        cp.assert_comparable(a, b, REPO, fingerprint=fake_fp)
    a, b = _run("medcalc_tool_router", 250, 120, 0), _run("medcalc_tool_router", 250, 120, 250)
    with pytest.raises(cp.ComparabilityError, match="tool_extraction_max_case_words"):
        cp.assert_comparable(a, b, REPO, fingerprint=fake_fp)


def test_program_token_cap_difference_is_a_warning():
    notes = cp.assert_comparable(E4, E4_8192, REPO, fingerprint=fake_fp)
    assert {n[0] for n in notes} == {"warning"} and "tool_program_max_tokens" in notes[0][1]


def test_catalogue_change_and_unknown_commit_block():
    with pytest.raises(cp.ComparabilityError, match="catalogue"):
        cp.assert_comparable(_m(commit="c1"), _m(commit="c3"), REPO, fingerprint=fake_fp)
    with pytest.raises(cp.ComparabilityError, match="unverifiable"):
        cp.assert_comparable(_m(commit="c1"), _m(commit="zzz"), REPO, fingerprint=fake_fp)


def test_missing_key_counts_as_difference():
    a = _m(); del a["config.one_shot_case_words"]
    with pytest.raises(cp.ComparabilityError, match="not recorded"):
        cp.assert_comparable(a, _m(), REPO, fingerprint=fake_fp)


def _have(commit):
    return subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode == 0


@pytest.mark.skipif(not (_have("76b63d7") and _have("b031037")), reason="needs the Aug-Sep history")
def test_real_catalogue_audit_changes_fingerprint():
    # 76b63d7 (26 Aug) is the pre-audit catalogue the 3 Sep gpt-oss A3 used; b031037 (6 Sep) ends the audit
    pre, post = cp.catalogue_fingerprint("76b63d7", str(REPO)), cp.catalogue_fingerprint("b031037", str(REPO))
    assert pre and post and pre[0] != post[0]


@pytest.mark.skipif(not (_have("3b8f2d2") and _have("8962a22")), reason="needs the Nov history")
def test_post_236_snapshot_and_env_independence(monkeypatch, tmp_path):
    # since #236 calculator_formulas.py uses __file__; the guard must not crash, and the catalogue is
    # unchanged between 8962a22 and main 3b8f2d2. The extra-formulas variable must not change it.
    cp.catalogue_fingerprint.cache_clear()
    main_fp, pre_fp = cp.catalogue_fingerprint("3b8f2d2", str(REPO)), cp.catalogue_fingerprint("8962a22", str(REPO))
    assert main_fp and main_fp == pre_fp
    extra = tmp_path / "extra.json"; extra.write_text('{"Some Other Calculator": "x = 1"}')
    monkeypatch.setenv("EXTRA_CALCULATOR_FORMULAS_PATH", str(extra))
    cp.catalogue_fingerprint.cache_clear()
    assert cp.catalogue_fingerprint("8962a22", str(REPO)) == pre_fp
    assert __import__("os").environ["EXTRA_CALCULATOR_FORMULAS_PATH"] == str(extra)


# --- git.commit_sha null, "direct", the one-shot cap, case-set keys, per-calculator formula text, program flags ---

def test_null_commit_sha_does_not_crash_and_two_nulls_are_not_a_match():
    a, b = _m(commit=None, dirty=True), _m(commit=None)  # JSON null, as in 27 committed manifests
    with pytest.raises(cp.ComparabilityError, match=r"unverifiable.*\(none\), \(none\)"):
        cp.assert_comparable(a, b, REPO, fingerprint=fake_fp)
    # even a fingerprint that would answer for an empty commit must not turn two nulls into a match
    with pytest.raises(cp.ComparabilityError, match="catalogue"):
        cp.assert_comparable(a, b, REPO, fingerprint=lambda c, r: ("aaa", 55))
    notes = cp.assert_comparable(a, b, REPO, allow={"catalogue"}, fingerprint=fake_fp)
    assert any(n[0] == "info" and "commit not recorded" in n[1] for n in notes)
    with pytest.raises(cp.ComparabilityError, match="unverifiable"):
        cp.assert_comparable(_m(commit="c1"), _m(commit=None), REPO, fingerprint=fake_fp)


def test_direct_reads_max_case_words():
    assert cp.applied_note_budget(_run("direct", 250, 120, 0)) == (("config.max_case_words", 250),)
    cp.assert_comparable(_run("direct", 250, 120, 0), A3_250, REPO, fingerprint=fake_fp)
    with pytest.raises(cp.ComparabilityError, match="note_budget.*250.*whole note"):
        cp.assert_comparable(_run("direct", 250, 120, 0), _run("direct", 0, 120, 0), REPO, fingerprint=fake_fp)


def test_one_shot_compares_the_effective_patient_note_cap():
    # Table S16: the 250-word one-shot (one_shot_case_words 250) and the 250-word open-book read the same note
    none250 = _run("one_shot_cot", 250, 250, 0, **{"config.entity_mode": "none"})
    notes = cp.assert_comparable(none250, A3_250, REPO, fingerprint=fake_fp)
    assert "note_budget" not in [n[0] for n in notes]
    # the default one_shot_case_words 120 caps the note at 120 words, below the open-book's 250
    with pytest.raises(cp.ComparabilityError, match="note_budget.*120.*one_shot_case_words.*250"):
        cp.assert_comparable(_run("one_shot_cot", 250, 120, 0), A3_250, REPO, fingerprint=fake_fp)
    # build_prompt takes min(max_case_words, one_shot_case_words); 0 or less is the whole note
    assert cp.applied_note_budget(_run("one_shot_cot", 0, 120, 0))[0][1] == 0
    assert cp.applied_note_budget(_run("one_shot_cot", 250, 0, 0))[0][1] == 0
    cp.assert_comparable(_run("one_shot_cot", 0, 120, 0), A3_FULL, REPO, fingerprint=fake_fp)
    cp.assert_comparable(_run("medcalc_bodhi_one_shot_cot", 250, 250, 0), _run("one_shot_cot", 400, 250, 0),
                         REPO, fingerprint=fake_fp)
    with pytest.raises(cp.ComparabilityError, match="not recorded.*one_shot_case_words"):
        cp.assert_comparable(_run("one_shot_cot", 250, None, 0), A3_250, REPO, fingerprint=fake_fp)


@pytest.mark.parametrize("key,va,vb", [
    ("dataset.dataset_id", "datasets/medcalc_counterfactual_v130/original", "datasets/medcalc_counterfactual_v130/edited"),
    ("config.calculator_subset", "all", "covered"),
    ("config.case_ids_file", "", "output/experiments/medcalc_placebo/mapping_subset_ids.csv"),
    ("config.formula_mode", "correct", "sibling_wrong"),
])
def test_dataset_and_case_set_keys_block(key, va, vb):
    with pytest.raises(cp.ComparabilityError, match=key.replace(".", r"\.")):
        cp.assert_comparable(_m(**{key: va}), _m(**{key: vb}), REPO, fingerprint=fake_fp)
    cp.assert_comparable(_m(**{key: vb}), _m(**{key: vb}), REPO, fingerprint=fake_fp)


def test_case_set_keys_default_when_not_recorded_and_seed_only_for_placebo():
    old, new = _m(), _m(**{"config.calculator_subset": "all", "config.case_ids_file": "", "config.formula_mode": "correct",
                           "config.formula_mapping_seed": 0})
    cp.assert_comparable(old, new, REPO, fingerprint=fake_fp)  # an older manifest ran the defaults
    with pytest.raises(cp.ComparabilityError, match="formula_mode"):
        cp.assert_comparable(old, _m(**{"config.formula_mode": "sibling_wrong"}), REPO, fingerprint=fake_fp)
    cp.assert_comparable(_m(**{"config.formula_mapping_seed": 1}), new, REPO, fingerprint=fake_fp)
    sw = {"config.formula_mode": "sibling_wrong"}
    with pytest.raises(cp.ComparabilityError, match="formula_mapping_seed"):
        cp.assert_comparable(_m(**sw, **{"config.formula_mapping_seed": 1}), _m(**sw, **{"config.formula_mapping_seed": 2}),
                             REPO, fingerprint=fake_fp)
    del old["dataset.dataset_id"]
    with pytest.raises(cp.ComparabilityError, match="dataset_id.*not recorded"):
        cp.assert_comparable(old, new, REPO, fingerprint=fake_fp)


def _csv(path, rows, cols=("id", "calculator_name", "formula_mode", "formula_text_hash")):
    path.write_text(",".join(cols) + "\n" + "".join(",".join(r) + "\n" for r in rows))
    return path


def test_sibling_wrong_with_the_same_hash_set_is_blocked_per_calculator(tmp_path):
    # the placebo hands calculator A the text of B and B the text of A: the same set of hashes, different pairs
    a = _csv(tmp_path / "correct.csv", [("1", "Calc A", "correct", "hA"), ("2", "Calc B", "correct", "hB")])
    b = _csv(tmp_path / "sibling.csv", [("1", "Calc A", "correct", "hB"), ("2", "Calc B", "correct", "hA")])
    diffs, warns = cp.compare_case_columns(a, b)
    assert [d[0] for d in diffs] == ["per_case.formula_text_hash"] and "2 calculators differ" in diffs[0][1]
    with pytest.raises(cp.ComparabilityError, match="per_case.formula_text_hash"):
        cp.assert_comparable(_m(), _m(), REPO, fingerprint=fake_fp, csv_a=a, csv_b=b)
    c = _csv(tmp_path / "mode.csv", [("1", "Calc A", "sibling_wrong", "hA"), ("2", "Calc B", "sibling_wrong", "hB")])
    assert [d[0] for d in cp.compare_case_columns(a, c)[0]] == ["per_case.formula_mode"]
    assert cp.compare_case_columns(a, a) == ([], [])
    old = _csv(tmp_path / "old.csv", [("1", "Calc A"), ("2", "Calc B")], cols=("id", "calculator_name"))
    diffs, warns = cp.compare_case_columns(a, old)  # a pre-#236 CSV has no hash column: a warning, not a block
    assert diffs == [] and any("recorded only in csv a" in w for w in warns)


def test_e5_and_e4_differ_only_in_the_python_hint_and_are_flagged(tmp_path):
    e5, e4 = _run("medcalc_tool_program_solve", 250, 120, 0), _run("medcalc_tool_program_solve", 250, 120, 0)
    notes = cp.assert_comparable(e5, e4, REPO, fingerprint=fake_fp)
    assert any(n[0] == "warning" and "program flags" in n[1] for n in notes)
    cols = ("id", "calculator_name", "entity_mode", "program_open_book", "program_python_hint")
    a = _csv(tmp_path / "e5.csv", [("1", "Calc A", "gold", "True", "True")], cols)
    b = _csv(tmp_path / "e4.csv", [("1", "Calc A", "gold", "True", "False")], cols)
    notes = cp.assert_comparable(e5, e4, REPO, fingerprint=fake_fp, csv_a=a, csv_b=b)
    assert any("per-case program_python_hint" in n[1] for n in notes)
    # once the manifests record the flags, the generic note goes and the flag itself is the warning
    notes = cp.assert_comparable({**e5, "config.program_python_hint": True}, {**e4, "config.program_python_hint": False},
                                 REPO, fingerprint=fake_fp)
    assert [n[1].split(":")[0] for n in notes] == ["config.program_python_hint"]


def test_counterfactual_original_and_edited_are_blocked():
    orig = _run("medcalc_open_book", 0, 120, 0, **{"dataset.dataset_id": "datasets/medcalc_counterfactual_v130/original"})
    edit = _run("medcalc_open_book", 0, 120, 0, **{"dataset.dataset_id": "datasets/medcalc_counterfactual_v130/edited"})
    with pytest.raises(cp.ComparabilityError, match="dataset_id.*original.*edited"):
        cp.assert_comparable(orig, edit, REPO, fingerprint=fake_fp)


@pytest.mark.parametrize("key,va,vb", [("config.program_open_book", False, True), ("config.program_entities_given", False, True),
                                       ("config.program_repair_attempts", 0, 2), ("config.program_votes", 1, 5),
                                       ("config.program_python_hint", False, True)])
def test_program_flags_warn(key, va, vb):
    notes = cp.assert_comparable({**E4, key: va}, {**E4, key: vb}, REPO, fingerprint=fake_fp)
    assert [n[0] for n in notes] == ["warning"] and key in notes[0][1]


# --- the committed runs (skipped where a checkout does not carry them) ---

EXP = ROOT / "output" / "experiments"


def _first(pattern):
    hits = sorted(EXP.glob(pattern))
    return hits[0] if hits else None


def _pair(pa, pb):
    a, b = _first(pa), _first(pb)
    if a is None or b is None:
        pytest.skip(f"committed runs not in this checkout: {pa} / {pb}")
    return a, b


def _same_fp(commit, repo):
    return ("same", 55) if commit else None


def _csv_of(manifest):
    return Path(str(manifest).replace("run_manifest_", "results_").replace(".json", ".csv"))


def _csvs_or_skip(a, b):
    """The per-row CSVs of two committed runs; skip the CSV half where they are not present (the paper-only repo
    ships results_*.csv in a separate archive)."""
    ca, cb = _csv_of(a), _csv_of(b)
    if not (ca.exists() and cb.exists()):
        pytest.skip(f"per-row results not in this checkout: {ca.name} / {cb.name}")
    return ca, cb


def test_real_s16_none250_against_a3b_is_not_a_note_budget_difference():
    a, b = _pair("medcalc_bench_lenmatch_entitynone_qwen/test/*/*/one_shot_cot/*/all/run_manifest*s42.json",
                 "medcalc_bench_decomp_ladder_qwen/A3b/test/*/*/medcalc_open_book/*/all/run_manifest*s42.json")
    diffs, warns = cp.compare(cp.load_manifest(a), cp.load_manifest(b), REPO, _same_fp)
    # the September runner did not record dataset.revision on either side; nothing else blocks
    assert [d[0] for d in diffs] == ["dataset.revision"]
    cp.assert_comparable(a, b, REPO, allow={"dataset.revision"}, fingerprint=_same_fp)


def test_real_placebo_correct_against_sibling_wrong_is_blocked_with_and_without_csvs():
    a, b = _pair("medcalc_placebo*/correct/test/*/*/medcalc_open_book/Qwen*/all/run_manifest*s42.json",
                 "medcalc_placebo*/sibling_wrong/test/*/*/medcalc_open_book/Qwen*/all/run_manifest*s42.json")
    with pytest.raises(cp.ComparabilityError, match="formula_mode"):
        cp.assert_comparable(a, b, REPO, fingerprint=_same_fp)
    ca, cb = _csvs_or_skip(a, b)
    with pytest.raises(cp.ComparabilityError, match="per_case.formula_text_hash"):
        cp.assert_comparable(a, b, REPO, allow={"config.formula_mode", "per_case.formula_mode"}, fingerprint=_same_fp,
                             csv_a=ca, csv_b=cb)


def test_real_e5_against_e4_is_flagged():
    a, b = _pair("medcalc_bench_decomp_ladder_qwen/E5/test/*/*/*/*/all/run_manifest*s42.json",
                 "medcalc_bench_decomp_ladder_qwen/E4/test/*/*/*/*/all/run_manifest*s42.json")
    notes = cp.assert_comparable(a, b, REPO, fingerprint=_same_fp)
    assert any("program flags" in n[1] for n in notes)
    ca, cb = _csvs_or_skip(a, b)
    notes = cp.assert_comparable(a, b, REPO, fingerprint=_same_fp, csv_a=ca, csv_b=cb)
    assert any("per-case program_python_hint" in n[1] for n in notes)


def test_real_counterfactual_original_against_edited_is_blocked():
    a, b = _pair("medcalc_counterfactual_v130_qwen/original/A3/test/*/*/*/*/all/run_manifest*s42.json",
                 "medcalc_counterfactual_v130_qwen/edited/A3/test/*/*/*/*/all/run_manifest*s42.json")
    with pytest.raises(cp.ComparabilityError, match="dataset.dataset_id"):
        cp.assert_comparable(a, b, REPO, fingerprint=_same_fp)


def test_real_null_commit_manifests_do_not_crash():
    import json
    nulls = [p for p in sorted(EXP.glob("**/run_manifest*.json"))
             if (json.loads(p.read_text()).get("git") or {}).get("commit_sha", "") is None]
    if not nulls:
        pytest.skip("no committed manifest with a null git.commit_sha in this checkout")
    for p in nulls:
        diffs, _ = cp.compare(cp.load_manifest(p), cp.load_manifest(p), REPO, _same_fp)
        assert ("catalogue", "unverifiable", "commit not recorded or not in local history: (none), (none)") in diffs


@pytest.mark.skipif(not _have("e90d83c9"), reason="needs #270 commit history")
def test_one_shot_cap_dispatches_on_e90d83c9_commit():
    pre = subprocess.run(["git", "-C", str(REPO), "rev-parse", "e90d83c9~1"], capture_output=True, text=True, check=True).stdout.strip()
    post = "e90d83c932761f281c0d46fa522adc7e5819791f"
    assert cp.applied_note_budget(_run("one_shot_cot", 0, 120, 0, commit=pre), str(REPO))[0][1] == 0
    assert cp.applied_note_budget(_run("one_shot_cot", 250, 0, 0, commit=pre), str(REPO))[0][1] == 0
    assert cp.applied_note_budget(_run("one_shot_cot", 0, 120, 0, commit=post), str(REPO))[0][1] == 120
    assert cp.applied_note_budget(_run("one_shot_cot", 250, 0, 0, commit=post), str(REPO))[0][1] == 250
    assert cp.applied_note_budget(_run("one_shot_cot", 0, 0, 0, commit=post), str(REPO))[0][1] == 0
    with pytest.raises(cp.ComparabilityError, match="note_budget.*120.*whole note"):
        cp.assert_comparable(_run("one_shot_cot", 0, 120, 0, commit=post), _run("medcalc_open_book", 0, 120, 0, commit=post),
                             REPO, fingerprint=_same_fp)


def test_one_shot_mixed_zero_cap_warns_when_commit_unknown():
    notes = cp.assert_comparable(_run("one_shot_cot", 0, 120, 0, commit="c1"), A3_FULL, REPO, fingerprint=fake_fp)
    assert any(n[0] == "warning" and "pre-e90d83c9" in n[1] for n in notes)


def test_real_post_270_router_positive_one_shot_cap_via_monkeypatch(monkeypatch):
    monkeypatch.setattr(cp, "_has_positive_oneshot_rule", lambda c, r: True)
    assert cp.applied_note_budget(_run("medcalc_tool_router", 0, 120, 0, commit="x"), str(REPO)) == (
        (cp.ONE_SHOT_CAP, 120),
        (cp.EXTRACT_WORDS, 0),
    )
