"""Launch-time inventory of the placebo formula blocks (issue #42).

The harness stores only sha256 prompt hashes and word-count proxies, so formula token accounting is impossible
after the fact. This writes, before any run:

  inventory.csv        every calculator x mode: rendered text, word count and token count under each model's
                       tokenizer (Qwen2.5-7B, Mistral-7B-v0.3, and o200k_base for gpt-4.1 when tiktoken is installed)
  sibling_mapping.csv  the realised sibling_wrong mapping for each mapping seed, with the forced pairs flagged

and asserts that every calculator gets a non-empty formula in every mode (an empty string silently degrades an
open-book prompt to plain chain of thought).

  python analysis/placebo_inventory.py [--out-dir output/experiments/medcalc_placebo]
Run from gpt_and_med_lm_evaluation/. Tokenizers load from the local Hugging Face cache; a missing one is written as
an empty column and named on stdout, never silently dropped.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import calculator_formulas as cf  # noqa: E402

TOKENIZERS = {"qwen2_5_7b_tokens": "Qwen/Qwen2.5-7B-Instruct", "mistral_7b_v03_tokens": "mistralai/Mistral-7B-Instruct-v0.3"}
SIBLING_SEEDS = (0, 1, 2)          # seed 0 on all 55; seeds 1 and 2 only on the pre-specified 20-calculator subset


def load_counters() -> dict:
    counters, missing = {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from transformers import AutoTokenizer
        except Exception:                                    # pragma: no cover - environment dependent
            AutoTokenizer = None
        for column, repo in TOKENIZERS.items():
            tok = None
            for loader in ("auto", "fast"):
                try:
                    if loader == "auto":
                        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
                    else:   # Mistral ships tokenizer.json but its slow class needs sentencepiece: read the fast file
                        from transformers import PreTrainedTokenizerFast
                        tok = PreTrainedTokenizerFast.from_pretrained(repo)
                    break
                except Exception:
                    tok = None
            if tok is None:
                missing.append(repo)
            else:
                counters[column] = lambda text, tok=tok: len(tok.encode(text, add_special_tokens=False))
        try:
            import tiktoken
            enc = tiktoken.get_encoding("o200k_base")
            counters["gpt41_o200k_tokens"] = lambda text, enc=enc: len(enc.encode(text))
        except Exception:
            missing.append("tiktoken o200k_base (gpt-4.1)")
    if missing:
        print("tokenizers not available, columns left empty:", ", ".join(missing))
    return counters


def build(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    counters = load_counters()
    cats = cf.calculator_categories()
    rows = []
    for name in sorted(cats):
        for mode in cf.FORMULA_MODES:
            for seed in (SIBLING_SEEDS if mode == "sibling_wrong" else (0,)):
                text, prov = cf.render_formula(name, mode, seed)
                assert text.strip(), f"empty formula: {name} / {mode} / seed {seed}"
                row = dict(calculator=name, category=cats[name], mode=mode, mapping_seed=seed,
                           source_calculator=prov["formula_source_calculator"], forced=prov["formula_forced_mapping"],
                           name_tokens_replaced=prov["formula_name_tokens_replaced"], words=prov["formula_word_count"])
                for column in (*TOKENIZERS, "gpt41_o200k_tokens"):
                    row[column] = counters[column](text) if column in counters else ""
                row.update(text_hash=prov["formula_text_hash"], text=text)
                rows.append(row)
    inventory = pd.DataFrame(rows)
    mapping = []
    for seed in SIBLING_SEEDS:
        for target, v in cf.sibling_mapping(seed).items():
            mapping.append(dict(mapping_seed=seed, target=target, category=v["category"], source=v["source"],
                                forced=v["forced"], same_formula_string=cf.CALCULATOR_FORMULAS[target] == cf.CALCULATOR_FORMULAS[v["source"]]))
    mapping = pd.DataFrame(mapping)
    assert not mapping.same_formula_string.any() and (mapping.target != mapping.source).all()
    out_dir.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(out_dir / "inventory.csv", index=False)
    mapping.to_csv(out_dir / "sibling_mapping.csv", index=False)
    return inventory, mapping


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="output/experiments/medcalc_placebo")
    args = ap.parse_args(argv)
    inventory, mapping = build(Path(args.out_dir))
    print(inventory.groupby("mode").agg(rows=("calculator", "size"), words_min=("words", "min"),
                                        words_median=("words", "median"), words_max=("words", "max")).to_string())
    print(f"sibling mapping: {len(mapping)} rows, forced pairs: {sorted(set(mapping[mapping.forced].target))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
