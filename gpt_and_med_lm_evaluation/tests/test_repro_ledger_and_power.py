"""Reproducibility ledger, calculator-level permutation p, power projection and table-builder fixes
(#180, #265)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL / 'analysis'))
import build_reproducibility_ledger as brl  # noqa: E402
import build_supplement_tables as bst  # noqa: E402
import note_budget_entity_none as nbe  # noqa: E402
import paper_paired_stats as pps  # noqa: E402

EXP = EVAL / 'output' / 'experiments'


def _manifest(path, model, seed, commit='abc123def4567890', vllm='0.28.0', dirty=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        'model': model,
        'dataset': {'dataset_id': 'nsk7153/MedCalc-Bench-Verified', 'revision': 'r' * 40},
        'config': {'seed': seed, 'max_tokens': 4096, 'tool_program_max_tokens': 2048,
                   'tool_extraction_max_tokens': 512, 'max_case_words': 0},
        'environment': {'vllm_version': vllm, 'torch_version': '2.13.0', 'transformers_version': '5.16.1',
                        'python_version': '3.12.14', 'openai_client_version': '3.6.0', 'gpu_names': None},
        'serving': {'served_model_arg': model},
        'git': {'commit_sha': commit, 'dirty_worktree': dirty},
    }))


def test_ledger_aggregates_manifests_per_checkpoint_and_joins_snapshots(tmp_path):
    root = tmp_path / 'exp'
    _manifest(root / 'a' / 'run_manifest_1.json', 'Qwen/Qwen2.5-7B-Instruct', 42)
    _manifest(root / 'a' / 'run_manifest_2.json', 'Qwen/Qwen2.5-7B-Instruct', 43, commit=None, vllm=None, dirty=True)
    _manifest(root / 'quarantine' / 'run_manifest_3.json', 'Qwen/Qwen2.5-7B-Instruct', 44)
    _manifest(root / 'b' / 'run_manifest_4.json', 'gpt-4.1-nano', 42)
    df = brl.build(root, snapshots={'Qwen/Qwen2.5-7B-Instruct': 'f' * 40})
    assert list(df.checkpoint) == ['qwen']
    r = df.iloc[0]
    assert r.n_manifests == 2 and r.seeds == '42; 43'
    assert r.hf_snapshot_sha == 'f' * 40
    assert r.vllm_versions == '0.28.0; not recorded'
    assert r.null_commit_manifests == 1 and r.dirty_worktree_manifests == 1 and r.n_commits == 1


def test_snapshots_from_listing_keeps_only_ledger_checkpoints(tmp_path):
    listing = tmp_path / 'listing.json'
    listing.write_text(json.dumps({'hf_cache_revisions': {
        '/x/hub:models--Qwen--Qwen2-7B-Instruct': {'ref_main': 'a' * 40, 'snapshots': ['a' * 40]},
        '/x/hub:models--facebook--bart-large': {'ref_main': 'b' * 40, 'snapshots': []},
        '/x/hub:models--google--medgemma-4b-it': {'ref_main': None, 'snapshots': ['c' * 40]},
    }}))
    assert brl.snapshots_from_listing(listing) == {'Qwen/Qwen2-7B-Instruct': 'a' * 40,
                                                    'google/medgemma-4b-it': 'c' * 40}


def test_committed_ledger_covers_ten_checkpoints_and_qwen2_with_snapshots():
    led = pd.read_csv(EXP / 'reproducibility_ledger.csv')
    assert list(led.checkpoint) == [k for k, _, _ in brl.CHECKPOINTS]
    assert led.hf_snapshot_sha.str.fullmatch(r'[0-9a-f]{40}').all()
    assert (led.n_manifests > 0).all()


def test_cluster_signflip_floor_and_symmetry():
    cm = np.array([1.0, 1.0, 1.0]); cn = np.array([20, 20, 20])
    p = pps.cluster_signflip_pvalue(cm, cn, obs=1.0, draws=20000, seed=0)
    assert p == pytest.approx(2 / 8, abs=0.02)
    assert pps.cluster_signflip_pvalue(cm, cn, obs=1.0, draws=2000, seed=0) == \
        pps.cluster_signflip_pvalue(-cm, cn, obs=-1.0, draws=2000, seed=0)
    assert pps.cluster_signflip_pvalue(np.array([]), np.array([]), obs=0.0) == 1.0


def test_cluster_stats_do_not_change_paired_gap_and_se_matches_mde():
    rng = np.random.default_rng(3)
    ids = [f'c{i}' for i in range(40)]
    calc = [f'k{i % 8}' for i in range(40)]
    a = pd.DataFrame({'id': ids, 'seed': 42, 'calculator': calc, 'correct': rng.random(40) > 0.4})
    b = pd.DataFrame({'id': ids, 'seed': 42, 'calculator': calc, 'correct': rng.random(40) > 0.5})
    g1 = pps.paired_gap(a, b, draws=500)
    cs = pps.cluster_stats(a, b, draws=500)
    g2 = pps.paired_gap(a, b, draws=500)
    assert g1 == g2 and 'cluster_perm_p' not in g1
    assert round((1.959964 + 0.841621) * cs['se_cluster'], 2) == g1['mde80_cluster']
    assert 0 < cs['cluster_perm_p'] <= 1


def test_committed_paired_stats_carry_cluster_perm_p():
    p = pd.read_csv(EXP / 'paper_paired_stats.csv')
    assert {'cluster_perm_p', 'se_cluster'} <= set(p.columns)
    assert p.cluster_perm_p.between(1 / 10001, 1).all()
    # A calculator-level null can only be less extreme than the case-level one on these data.
    e4 = p[(p.solver == 'E4') & (p.reference == 'A3') & (p.leaf == 'all')]
    assert (e4.cluster_perm_p >= e4.perm_p).all()


def test_power_projection_uses_the_unrounded_mde():
    rows = bst.power_rows(str(EXP / 'paper_paired_stats.csv')).set_index(['family', 'solver'])
    r = rows.loc[('mistral', 'E4')]
    assert round(r.mde80_exact, 2) == r.mde80 == 12.95
    assert bst.calcs_needed(55, r.mde80_exact) == 370
    t = bst.s_power(str(EXP / 'paper_paired_stats.csv'))
    assert '---' not in t


def test_whole_note_open_book_is_labelled_whole_note_and_held_fixed_none():
    assert nbe.ARMS['a3'][1] == 0
    assert bst.ENTITY_GAPS['a3_minus_none250'][0] == 'none'
    arms = pd.read_csv(EXP / 'note_budget' / 'entity_none_arms.csv')
    assert (arms[arms.arm == 'a3'].note_words == 0).all()


def test_supplement_has_no_triple_hyphen_cells_or_prose_double_hyphens():
    text = (EXP / 'supplement_tables.tex').read_text()
    assert '---' not in text
    # '--' is the empty-cell marker inside tabular rows; prose (captions and notes) never uses it.
    prose = [ln for ln in text.splitlines() if '\\caption{' in ln or '\\emph{Note.}' in ln]
    assert prose and not [ln for ln in prose if ' -- ' in ln]
