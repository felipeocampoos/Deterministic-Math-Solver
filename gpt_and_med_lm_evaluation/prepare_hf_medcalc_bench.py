"""Prepare MedCalc-Bench-Verified from Hugging Face for local evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_DATASET_ID = "nsk7153/MedCalc-Bench-Verified"
VALID_SPLITS = {"train", "test", "one_shot"}
DEFAULT_OUTPUT = "datasets/generated/medcalc_bench/test_all.csv"
DEFAULT_OUTPUT_ROOT = "output/experiments/medcalc_bench"


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    return " ".join(text.split())


def normalize_split_name(split: str) -> str:
    normalized = split.strip().lower()
    if normalized not in VALID_SPLITS:
        raise ValueError(f"Unsupported split '{split}'")
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MedCalc-Bench-Verified HF dataset to a normalized CSV"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET_ID,
        help="Hugging Face dataset id",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to load: train, test, or one_shot",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
        help="Output CSV path",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=0,
        help="Optional sample size (0 means full split)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed",
    )
    return parser.parse_args()


# The Hugging Face `data/` parquet at this commit is byte-identical to the committed
# datasets/generated/medcalc_bench/test_all.csv every published run read. The benchmark exists in
# three copies that disagree on a few dozen rows (GitHub CSV, HF top-level CSV, HF parquet), and
# the HF main branch can move, so every load pins this revision unless the caller overrides it.
DEFAULT_DATASET_REVISION = "5488179295e0493424dadf584adc730a5eea7417"


def load_hf_rows(dataset_id: str, split: str, revision: str | None = DEFAULT_DATASET_REVISION) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'datasets'. Install with: pip install datasets"
        ) from exc

    normalized_split = normalize_split_name(split)
    if Path(dataset_id).is_dir():
        # A local dataset directory (one an adapter wrote, e.g. adapters/riskqa_adapter.py) has no
        # Hub revision to pin; its provenance travels in its own provenance.json instead.
        ds = load_dataset(dataset_id, split=normalized_split)
    else:
        ds = load_dataset(dataset_id, split=normalized_split, revision=revision)
    rows = [dict(row) for row in ds]
    if not rows:
        raise ValueError(f"No MedCalc-Bench rows found for split '{normalized_split}'")
    return rows


def local_dataset_provenance(dataset_id: str) -> Dict[str, Any]:
    """Source repo, commit and license of a local dataset directory, from its provenance.json.

    Empty for a Hub dataset id or a directory without one, so a MedCalc-Bench run's manifest is
    byte-identical to what it was before this existed."""
    path = Path(dataset_id) / "provenance.json"
    if not Path(dataset_id).is_dir() or not path.is_file():
        return {}
    import json

    return dict(json.loads(path.read_text()))


def build_row_id(row: Dict[str, Any]) -> str:
    note_id = clean_text(row.get("Note ID", ""))
    row_number = clean_text(row.get("Row Number", ""))
    if note_id and row_number:
        return f"{note_id}:{row_number}"
    if row_number:
        return row_number
    return note_id


def convert_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    converted: List[Dict[str, str]] = []
    required = [
        "Patient Note",
        "Question",
        "Relevant Entities",
        "Ground Truth Answer",
        "Ground Truth Explanation",
        "Calculator Name",
        "Category",
        "Output Type",
        "Note Type",
    ]

    for row in rows:
        missing = [field for field in required if not clean_text(row.get(field, ""))]
        if missing:
            raise ValueError(f"Missing required MedCalc fields: {', '.join(missing)}")

        converted.append(
            {
                "id": build_row_id(row),
                "case_text": clean_text(row.get("Patient Note", "")),
                "question": clean_text(row.get("Question", "")),
                "relevant_entities": clean_text(row.get("Relevant Entities", "")),
                "ground_truth_answer": clean_text(row.get("Ground Truth Answer", "")),
                "lower_limit": clean_text(row.get("Lower Limit", "")),
                "upper_limit": clean_text(row.get("Upper Limit", "")),
                "ground_truth_explanation": clean_text(
                    row.get("Ground Truth Explanation", "")
                ),
                "calculator_name": clean_text(row.get("Calculator Name", "")),
                "category": clean_text(row.get("Category", "")),
                "output_type": clean_text(row.get("Output Type", "")),
                "note_type": clean_text(row.get("Note Type", "")),
            }
        )

    return converted


def filter_case_ids(rows: List[Dict[str, str]], path: str) -> List[Dict[str, str]]:
    """Keep the rows whose `id` is listed in the CSV at `path` (column `id`), in the file's order.
    Raises when an id in the file is absent from the loaded split, so a sample built against one
    split cannot silently run on another."""
    import csv

    with open(path, encoding="utf-8") as handle:
        wanted = [str(r["id"]).strip() for r in csv.DictReader(handle) if str(r.get("id", "")).strip()]
    by_id = {str(r.get("id", "")): r for r in rows}
    missing = [i for i in wanted if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} ids in {path} are not in the loaded split, e.g. {missing[:3]}")
    return [by_id[i] for i in wanted]


def maybe_sample(rows: List[Dict[str, str]], sample_size: int, seed: int) -> List[Dict[str, str]]:
    if sample_size <= 0 or sample_size >= len(rows):
        return rows

    rng = random.Random(seed)
    return rng.sample(rows, sample_size)


def save_csv(rows: List[Dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "case_text",
        "question",
        "relevant_entities",
        "ground_truth_answer",
        "lower_limit",
        "upper_limit",
        "ground_truth_explanation",
        "calculator_name",
        "category",
        "output_type",
        "note_type",
    ]

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def build_default_output_path(
    split: str,
    sample_size: int,
    seed: int,
    dataset_id: str = DEFAULT_DATASET_ID,
    *,
    calculator_subset: str = "all",
    case_ids_file: str = "",
) -> Path:
    normalized_split = normalize_split_name(split)
    sample_label = "all" if sample_size <= 0 else f"n{sample_size}_seed{seed}"
    qualifiers: List[str] = []
    if calculator_subset and calculator_subset != "all":
        qualifiers.append(re.sub(r"[^A-Za-z0-9._-]+", "_", calculator_subset).strip("_"))
    if case_ids_file:
        case_path = Path(case_ids_file)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", case_path.stem).strip("_") or "cases"
        digest = (
            hashlib.sha256(case_path.read_bytes()).hexdigest()[:8]
            if case_path.is_file()
            else hashlib.sha256(str(case_ids_file).encode("utf-8")).hexdigest()[:8]
        )
        qualifiers.append(f"{stem}_{digest}")
    if qualifiers:
        sample_label = f"{'_'.join(qualifiers)}_{sample_label}"
    namespace = Path(dataset_id).name if Path(dataset_id).is_dir() else "medcalc_bench"
    return Path(f"datasets/generated/{namespace}/{normalized_split}_{sample_label}.csv")


def resolve_local_output_root(dataset_id: str, output_root: str | None,
                               default_root: str = DEFAULT_OUTPUT_ROOT) -> str:
    """A local dataset directory gets its own output root, named after it, so a run never lands in
    MedCalc-Bench's tree; an explicit override is honoured but refused if it still points at
    MedCalc-Bench's own default while the dataset is local."""
    if output_root is not None:
        if Path(dataset_id).is_dir() and Path(output_root) == Path(default_root):
            raise ValueError(f"--dataset {dataset_id} is a local directory; refusing --output-root="
                              f"{default_root!r}, MedCalc-Bench's own default. Pass a dataset-specific root.")
        return output_root
    return f"output/experiments/{Path(dataset_id).name}" if Path(dataset_id).is_dir() else default_root


def resolve_dataset_revision(dataset_id: str, revision: str) -> str | None:
    """A local dataset directory has no Hub revision; its provenance.json carries that instead
    (local_dataset_provenance), so the manifest should not repeat the unrelated pinned Hub commit."""
    return None if Path(dataset_id).is_dir() else revision


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    if output_path == Path(DEFAULT_OUTPUT):
        output_path = build_default_output_path(
            split=args.split,
            sample_size=args.sample_size,
            seed=args.seed,
        )

    rows = load_hf_rows(args.dataset, args.split)
    converted = convert_rows(rows)
    sampled = maybe_sample(converted, args.sample_size, args.seed)
    save_csv(sampled, output_path)

    print(f"Wrote {len(sampled)} rows to {output_path}")


if __name__ == "__main__":
    main()
