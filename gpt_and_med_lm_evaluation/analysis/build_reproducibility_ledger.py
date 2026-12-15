"""Reproducibility ledger: one row per served checkpoint, read from every committed run manifest.

For each of the ten checkpoints the paper reports (nine open-weight models and gpt-oss-120b) plus
Qwen2-7B-Instruct (the counterfactual-edit checkpoint), this collects what the run manifests under
output/experiments/ record about how the runs were served and which code produced them, and joins the
Hugging Face snapshot each checkpoint was served from on the cluster:

  checkpoint, model_id, hf_snapshot_sha     the served model and its cache snapshot
  n_manifests, n_result_dirs, seeds         how many runs back the row
  vllm_versions, gpu_names                  server side, as each manifest recorded it
  python/torch/transformers/openai versions client side
  n_commits, commit_shas                    git.commit_sha of every manifest (12 characters)
  dirty_worktree_manifests, null_commit_manifests
  max_tokens, tool_program_max_tokens, tool_extraction_max_tokens, max_case_words
                                            every value the manifests record for that checkpoint
  dataset_revisions, precision

A field a manifest predates is counted as "not recorded", never guessed. The snapshot SHAs live in
analysis/hf_snapshot_revisions.json (model id -> snapshot), refreshed from a cache listing with
--orcd-json <listing.json>, which reads its `hf_cache_revisions` block.

Zero model calls. Usage, from gpt_and_med_lm_evaluation/:
  python analysis/build_reproducibility_ledger.py [--out output/experiments/reproducibility_ledger.csv]
                                                  [--orcd-json listing.json]
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

PKG = Path(__file__).resolve().parents[1]
EXP = PKG / 'output' / 'experiments'
SNAPSHOTS = PKG / 'analysis' / 'hf_snapshot_revisions.json'
DEFAULT_OUT = EXP / 'reproducibility_ledger.csv'

# (checkpoint key, display name, Hugging Face id), in the paper's checkpoint order.
CHECKPOINTS = [
    ('qwen', 'Qwen2.5-7B', 'Qwen/Qwen2.5-7B-Instruct'),
    ('qwen32b', 'Qwen2.5-32B-AWQ', 'Qwen/Qwen2.5-32B-Instruct-AWQ'),
    ('mistral', 'Mistral-7B-v0.3', 'mistralai/Mistral-7B-Instruct-v0.3'),
    ('phi35', 'Phi-3.5-mini', 'microsoft/Phi-3.5-mini-instruct'),
    ('qwencoder', 'Qwen2.5-Coder-7B', 'Qwen/Qwen2.5-Coder-7B-Instruct'),
    ('qwen72b', 'Qwen2.5-72B-AWQ', 'Qwen/Qwen2.5-72B-Instruct-AWQ'),
    ('llama', 'Llama-3.1-8B', 'meta-llama/Llama-3.1-8B-Instruct'),
    ('medgemma4b', 'MedGemma-4B', 'google/medgemma-4b-it'),
    ('medgemma27b', 'MedGemma-27B', 'google/medgemma-27b-text-it'),
    ('gptoss', 'gpt-oss-120b', 'openai/gpt-oss-120b'),
    ('qwen2', 'Qwen2-7B', 'Qwen/Qwen2-7B-Instruct'),
]
NOT_RECORDED = 'not recorded'


def precision_of(model_id: str) -> str:
    """What vLLM loads under --dtype auto, from the checkpoint's own quantization."""
    if model_id.endswith('-AWQ'):
        return 'float16 activations, 4-bit AWQ weights (checkpoint default)'
    if model_id.startswith('openai/gpt-oss'):
        return 'bfloat16 activations, MXFP4 expert weights (checkpoint default)'
    return 'bfloat16 (checkpoint default)'


def _fmt(values) -> str:
    vals = sorted({NOT_RECORDED if v is None or v == '' else str(v) for v in values},
                  key=lambda s: (s == NOT_RECORDED, len(s), s))
    return '; '.join(vals) if vals else NOT_RECORDED


def load_snapshots(path: Path = SNAPSHOTS) -> dict:
    return json.loads(Path(path).read_text()) if Path(path).is_file() else {}


def snapshots_from_listing(listing: Path) -> dict:
    """{model id: snapshot sha} for the ledger's checkpoints, from a cache listing's hf_cache_revisions."""
    d = json.loads(Path(listing).read_text())
    out = {}
    for key, rev in d.get('hf_cache_revisions', {}).items():
        name = key.rsplit(':', 1)[-1]
        if not name.startswith('models--'):
            continue
        model_id = name[len('models--'):].replace('--', '/', 1)
        sha = rev.get('ref_main') or (rev.get('snapshots') or [None])[0]
        if any(model_id == mid for _, _, mid in CHECKPOINTS) and sha:
            out[model_id] = sha
    return dict(sorted(out.items()))


def iter_manifests(root: Path = EXP):
    for f in sorted(glob.glob(str(Path(root) / '**' / 'run_manifest_*.json'), recursive=True)):
        if 'quarantine' in Path(f).parts:
            continue
        try:
            yield f, json.loads(Path(f).read_text())
        except (OSError, json.JSONDecodeError):
            continue


def build(root: Path = EXP, snapshots: dict | None = None) -> pd.DataFrame:
    snapshots = load_snapshots() if snapshots is None else snapshots
    by_model = {mid: key for key, _, mid in CHECKPOINTS}
    acc = defaultdict(lambda: defaultdict(list))
    for f, m in iter_manifests(root):
        serving = m.get('serving') or {}
        model_id = m.get('model') or serving.get('served_model_arg') or ''
        key = by_model.get(model_id)
        if key is None:
            continue
        env = m.get('environment') or {}
        cfg = m.get('config') or {}
        git = m.get('git') or {}
        ds = m.get('dataset') or {}
        a = acc[key]
        a['paths'].append(f)
        a['dirs'].append(str(Path(f).parent))
        a['seeds'].append(cfg.get('seed'))
        a['vllm'].append(env.get('vllm_version'))
        gpus = env.get('gpu_names')
        a['gpu'].append('; '.join(gpus) if isinstance(gpus, list) else gpus)
        a['python'].append(env.get('python_version'))
        a['torch'].append(env.get('torch_version'))
        a['transformers'].append(env.get('transformers_version'))
        a['openai'].append(env.get('openai_client_version'))
        sha = git.get('commit_sha')
        a['commit'].append(sha[:12] if isinstance(sha, str) and sha else None)
        a['dirty'].append(bool(git.get('dirty_worktree')))
        a['max_tokens'].append(cfg.get('max_tokens'))
        a['tool_program_max_tokens'].append(cfg.get('tool_program_max_tokens'))
        a['tool_extraction_max_tokens'].append(cfg.get('tool_extraction_max_tokens'))
        a['max_case_words'].append(cfg.get('max_case_words'))
        rev = ds.get('revision')
        if not rev and str(ds.get('dataset_id', '')).startswith('datasets/'):
            rev = 'local dataset (provenance.json)'
        a['dataset_rev'].append(rev)
    rows = []
    for key, name, model_id in CHECKPOINTS:
        a = acc.get(key)
        if not a:
            continue
        commits = [c for c in a['commit'] if c]
        seeds = sorted({int(s) for s in a['seeds'] if s is not None})
        rows.append(dict(
            checkpoint=key, name=name, model_id=model_id,
            hf_snapshot_sha=snapshots.get(model_id, NOT_RECORDED),
            n_manifests=len(a['paths']), n_result_dirs=len(set(a['dirs'])),
            seeds='; '.join(str(s) for s in seeds) if seeds else NOT_RECORDED,
            vllm_versions=_fmt(a['vllm']), gpu_names=_fmt(a['gpu']),
            python_versions=_fmt(a['python']), torch_versions=_fmt(a['torch']),
            transformers_versions=_fmt(a['transformers']), openai_client_versions=_fmt(a['openai']),
            n_commits=len(set(commits)), commit_shas='; '.join(sorted(set(commits))) or NOT_RECORDED,
            dirty_worktree_manifests=int(sum(a['dirty'])),
            null_commit_manifests=int(sum(1 for c in a['commit'] if not c)),
            max_tokens=_fmt(a['max_tokens']), tool_program_max_tokens=_fmt(a['tool_program_max_tokens']),
            tool_extraction_max_tokens=_fmt(a['tool_extraction_max_tokens']),
            max_case_words=_fmt(a['max_case_words']), dataset_revisions=_fmt(a['dataset_rev']),
            precision=precision_of(model_id),
        ))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--orcd-json', default=None,
                    help='cache listing with an hf_cache_revisions block; refreshes analysis/hf_snapshot_revisions.json')
    args = ap.parse_args(argv)
    if args.orcd_json:
        snaps = snapshots_from_listing(Path(args.orcd_json))
        SNAPSHOTS.write_text(json.dumps(snaps, indent=2, sort_keys=True) + '\n')
        print(f'wrote {SNAPSHOTS.relative_to(PKG)} ({len(snaps)} checkpoints)')
    df = build()
    missing = [mid for _, _, mid in CHECKPOINTS if mid not in set(df.model_id)]
    if missing:
        print('no manifests for:', ', '.join(missing))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(df[['checkpoint', 'model_id', 'hf_snapshot_sha', 'n_manifests', 'vllm_versions', 'n_commits']].to_string(index=False))
    print('wrote', out)


if __name__ == '__main__':
    main()
