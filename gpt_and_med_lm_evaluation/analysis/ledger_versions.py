"""Software versions per family and arm, read from the committed run manifests (#180, M5.5).

    python analysis/ledger_versions.py [out.csv]      (from gpt_and_med_lm_evaluation/)

Writes `output/experiments/review2/versions_by_arm.csv`, one row per (family, arm) of the four ladder trees behind
`tab:s14-settings`. The vLLM build is classified per manifest, never backfilled as if it were recorded:
- `recorded`: `environment.vllm_version` is set in the manifest;
- `derived (Modal pin)`: the field is empty, the run was served by the Modal app (`serving.base_url` on modal.run) after
  the moment the app's `VLLM_VERSION` pin was committed, so the build is the pinned one (derived, not recorded);
- `not recorded`: anything else (ORCD-served runs and Modal runs before the pin date carry no build).
torch, transformers, the openai client and Python are written by every manifest and are reported as recorded.
"""
from __future__ import annotations

import csv
import glob
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("qwen", "qwen32b", "mistral", "phi35")
MODAL_APP = "gpt_and_med_lm_evaluation/modal_apps/vllm_server_app.py"
FIELDS = ["family", "arm", "n_manifests", "vllm_version", "vllm_status", "serving", "torch", "transformers",
          "openai_client", "python", "commits", "first_run", "last_run"]


def modal_pin(repo: Path = ROOT.parent) -> tuple[str | None, str | None]:
    """(pinned vllm version, ISO date the app first entered git history), or (None, None) if either is unknown."""
    app = repo / MODAL_APP
    if not app.exists():
        return None, None
    m = re.search(r'^VLLM_VERSION\s*=\s*"([^"]+)"', app.read_text(), re.M)
    r = subprocess.run(["git", "-C", str(repo), "log", "--diff-filter=A", "--format=%aI", "--", MODAL_APP],
                       capture_output=True, text=True)
    dates = [d for d in r.stdout.split() if d]
    return (m.group(1) if m else None), (min(dates) if dates else None)


def serving_kind(manifest: dict) -> str:
    url = (manifest.get("serving") or {}).get("base_url") or ""
    if "modal.run" in url:
        return "modal"
    return "orcd or local" if url else "unknown"


def classify(manifest: dict, pin: tuple[str | None, str | None]) -> tuple[str, str]:
    """(vllm version or '', status) for one manifest."""
    v = (manifest.get("environment") or {}).get("vllm_version")
    if v:
        return v, "recorded"
    version, since = pin
    if serving_kind(manifest) == "modal" and version and since and _after(str(manifest.get("timestamp") or ""), since):
        return version, "derived (Modal pin)"
    return "", "not recorded"


def _after(run_ts: str, commit_iso: str) -> bool:
    """True when the run started after the pin commit. Manifest timestamps are naive local times; they are read in the
    commit's own UTC offset (both were written on the cluster's clock). An unparsable timestamp is not after."""
    try:
        commit = datetime.fromisoformat(commit_iso)
        return datetime.fromisoformat(run_ts).replace(tzinfo=commit.tzinfo) >= commit
    except ValueError:
        return False


def collect(experiments: Path, pin) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for fam in FAMILIES:
        pattern = f"{experiments}/medcalc_bench_decomp_ladder_{fam}/*/test/*/*/*/*/all/run_manifest_*.json"
        for f in sorted(glob.glob(pattern)):
            if "backup" in f:
                continue
            arm = Path(f).relative_to(experiments / f"medcalc_bench_decomp_ladder_{fam}").parts[0]
            groups[(fam, arm)].append(json.loads(Path(f).read_text()))
    rows = []
    for (fam, arm), ms in sorted(groups.items()):
        cls = [classify(m, pin) for m in ms]
        status = {}
        for _, s in cls:
            status[s] = status.get(s, 0) + 1
        env = lambda k: "; ".join(sorted({str((m.get("environment") or {}).get(k)) for m in ms}))  # noqa: E731
        stamps = sorted(str(m.get("timestamp") or "") for m in ms)
        rows.append(dict(
            family=fam, arm=arm, n_manifests=len(ms),
            vllm_version="; ".join(sorted({v for v, _ in cls if v})) or "",
            vllm_status="; ".join(f"{s} {n}/{len(ms)}" for s, n in sorted(status.items())),
            serving="; ".join(sorted({serving_kind(m) for m in ms})),
            torch=env("torch_version"), transformers=env("transformers_version"),
            openai_client=env("openai_client_version"), python=env("python_version"),
            commits="; ".join(sorted({(m.get("git") or {}).get("commit_sha", "")[:7] for m in ms})),
            first_run=stamps[0][:10], last_run=stamps[-1][:10]))
    return rows


def main(argv=None) -> int:
    out = Path((argv or sys.argv[1:] or ["output/experiments/review2/versions_by_arm.csv"])[0])
    rows = collect(ROOT / "output" / "experiments", modal_pin())
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
