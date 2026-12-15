"""family_roots.arm_root: one tree per family, except gpt-oss-120b's matched-budget arms."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'analysis'))
import external_dataset_gaps  # noqa: E402
import repair_recovery  # noqa: E402
import testb_gaps  # noqa: E402
from family_roots import ARM_ROOTS, LADDER, arm_root  # noqa: E402


def test_open_weight_families_use_one_tree():
    for fam in ('qwen', 'qwen32b', 'mistral', 'phi35', 'qwencoder', 'qwen72b', 'llama', 'medgemma4b', 'medgemma27b'):
        for arm in ('A3', 'E4', 'E1', 'E4R', 'A5'):
            assert arm_root(fam, arm) == LADDER.format(fam=fam)


def test_gptoss_matched_budget_arms():
    assert arm_root('gptoss', 'A3').endswith('medcalc_bench_decomp_ladder_gptoss_a3_fullnote')
    assert arm_root('gptoss', 'E4').endswith('medcalc_bench_decomp_ladder_gptoss_e4_p8192')
    assert arm_root('gptoss', 'E1').endswith('medcalc_bench_decomp_ladder_gptoss_e1_p8192')
    assert arm_root('gptoss', 'E4R').endswith('medcalc_bench_decomp_ladder_gptoss_e4r_p8192')
    # arms without a matched-budget rerun stay in the August ladder
    assert arm_root('gptoss', 'A5') == LADDER.format(fam='gptoss')


def test_only_gptoss_is_overridden_and_readouts_list_it():
    assert set(ARM_ROOTS) == {'gptoss'}
    for mod in (testb_gaps, repair_recovery, external_dataset_gaps):
        assert 'gptoss' in mod.FAMILIES
