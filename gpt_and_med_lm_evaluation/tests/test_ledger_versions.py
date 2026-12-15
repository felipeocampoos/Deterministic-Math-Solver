import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import ledger_versions as lv  # noqa: E402

PIN = ("0.28.0", "2026-09-06T10:00:00+00:00")


def _m(vllm=None, url="http://node1:8000/v1", ts="2026-09-10T08:00:00", torch="2.11.0"):
    return {"timestamp": ts, "environment": {"vllm_version": vllm, "torch_version": torch, "transformers_version": "4.41.2",
                                             "openai_client_version": "2.20.0", "python_version": "3.12.1"},
            "serving": {"base_url": url}, "git": {"commit_sha": "a0e4ab1f85a9"}}


def test_recorded_wins_over_everything():
    assert lv.classify(_m(vllm="0.26.0", url="https://x.modal.run/v1"), PIN) == ("0.26.0", "recorded")


def test_modal_run_after_the_pin_date_is_derived_not_recorded():
    assert lv.classify(_m(url="https://x.modal.run/v1"), PIN) == ("0.28.0", "derived (Modal pin)")


def test_modal_run_before_the_pin_date_has_no_build():
    assert lv.classify(_m(url="https://x.modal.run/v1", ts="2026-08-20T08:00:00"), PIN) == ("", "not recorded")


def test_modal_run_on_the_pin_day_but_before_the_commit_has_no_build():
    assert lv.classify(_m(url="https://x.modal.run/v1", ts="2026-09-06T08:00:00"), PIN) == ("", "not recorded")
    assert lv.classify(_m(url="https://x.modal.run/v1", ts="2026-09-06T11:00:00"), PIN) == ("0.28.0", "derived (Modal pin)")


def test_unparsable_timestamp_is_not_derived():
    assert lv.classify(_m(url="https://x.modal.run/v1", ts="n/a"), PIN) == ("", "not recorded")


def test_orcd_run_without_the_field_is_not_recorded_even_after_the_pin():
    assert lv.classify(_m(), PIN) == ("", "not recorded")


def test_no_known_pin_never_derives():
    assert lv.classify(_m(url="https://x.modal.run/v1"), (None, None)) == ("", "not recorded")


def test_collect_groups_by_family_and_arm_and_skips_backups(tmp_path):
    base = tmp_path / "medcalc_bench_decomp_ladder_qwen" / "A3" / "test" / "p" / "f" / "m" / "x" / "all"
    base.mkdir(parents=True)
    for i, (v, url) in enumerate([(None, "http://node1/v1"), ("0.28.0", "http://node1/v1")]):
        (base / f"run_manifest_{i}.json").write_text(json.dumps(_m(vllm=v, url=url)))
    (base / "run_manifest_backup.json").write_text(json.dumps(_m(vllm="9.9.9")))
    rows = lv.collect(tmp_path, PIN)
    assert len(rows) == 1 and rows[0]["family"] == "qwen" and rows[0]["arm"] == "A3" and rows[0]["n_manifests"] == 2
    assert rows[0]["vllm_status"] == "not recorded 1/2; recorded 1/2" and rows[0]["vllm_version"] == "0.28.0"
    assert rows[0]["torch"] == "2.11.0" and rows[0]["serving"] == "orcd or local"


def test_modal_pin_reads_the_committed_app():
    version, since = lv.modal_pin()
    if since is None:
        pytest.skip("needs the full git history of the Modal app (shallow clone)")
    assert version == "0.28.0" and since and since.startswith("2026-")
