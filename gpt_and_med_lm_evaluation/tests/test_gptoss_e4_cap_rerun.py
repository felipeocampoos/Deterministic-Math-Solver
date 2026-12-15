import pandas as pd
import pytest

import analysis.gptoss_e4_cap_rerun as m


def _arm(seeds, correct, mode="gold", calcs=("A", "B", "C")):
    # correct: "all", "none" or "half" (every other case right, so variances are non-zero)
    rows = []
    for s in seeds:
        for i, c in enumerate(calcs * 4):
            ok = {"all": True, "none": False, "half": (i + s) % 2 == 0, "third": i % 3 == 0}[correct]
            rows.append(dict(id=f"{c}{i}", seed=s, is_correct=ok, calculator_name=c, category="x",
                             raw_prediction="1", entity_mode=mode, finish_reason="stop"))
    df = pd.DataFrame(rows)
    df["is_correct"] = df["is_correct"].astype(bool)
    return df


def test_pairs_name_existing_arms():
    for solver, ref, _, _ in m.PAIRS:
        assert solver in m.ARMS and ref in m.ARMS


def test_calibration_contrast_is_seed_42_only():
    calib = [p for p in m.PAIRS if p[0] == "E4_p2048_vllm028"]
    assert len(calib) == 1 and calib[0][2] is True


def test_compute_gap_sign_and_seed_restriction():
    seeds = [42, 43, 44, 45, 46]
    arms = {"E4_p8192": _arm(seeds, "all"), "E4_p2048": _arm(seeds, "half"), "E1": _arm(seeds, "half", mode="none"),
            "A3full": _arm(seeds, "half"), "E4_p2048_vllm028": _arm([42], "all")}
    acc, gaps = m.compute(arms, draws=200)
    g = gaps.set_index("contrast")
    assert g.loc["E4_p8192 - E4_p2048", "diff_pp"] == pytest.approx(50.0)
    assert g.loc["E1 - E4_p8192", "diff_pp"] == pytest.approx(-50.0)
    assert g.loc["E4_p2048_vllm028 - E4_p2048", "seeds"] == "42"
    assert g.loc["E4_p2048_vllm028 - E4_p2048", "n_cases"] == 12


def test_entity_mode_mismatch_raises(tmp_path, monkeypatch):
    d = tmp_path / "root" / "E4" / "test" / "p" / "f" / "m" / "x" / "all"
    d.mkdir(parents=True)
    _arm([42], "half", mode="none").to_csv(d / "results_1_s42.csv", index=False)
    monkeypatch.setitem(m.ARMS, "E4_p2048_vllm028", (tmp_path / "root", "E4", "gold", 1))
    with pytest.raises(ValueError):
        m.load_arm("E4_p2048_vllm028")


def test_optional_blind_arm_adds_two_contrasts_only_when_present():
    seeds = [42, 43, 44, 45, 46]
    arms = {"E4_p8192": _arm(seeds, "all"), "E4_p2048": _arm(seeds, "half"), "E1": _arm(seeds, "half", mode="none"),
            "A3full": _arm(seeds, "half"), "E4_p2048_vllm028": _arm([42], "all")}
    _, gaps = m.compute(arms, draws=200)
    assert len(gaps) == 4 and not gaps.contrast.str.startswith("E1_p8192").any()
    arms["E1_p8192"] = _arm(seeds, "third", mode="none")  # 4 of 12 cases right per seed
    _, gaps = m.compute(arms, draws=200)
    g = gaps.set_index("contrast")
    assert len(gaps) == 6
    assert g.loc["E1_p8192 - E4_p8192", "diff_pp"] == pytest.approx(-66.67, abs=0.01)
    assert g.loc["E1_p8192 - E1", "diff_pp"] == pytest.approx(-16.67, abs=0.01)
    assert "E1_p8192" in m.OPTIONAL
