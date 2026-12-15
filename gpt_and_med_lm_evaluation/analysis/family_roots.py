"""Where a family's test-set arms live.

Every open-weight family keeps all of its arms in one tree, medcalc_bench_decomp_ladder_<family>.
gpt-oss-120b does not: the arms at the budgets that line up with the other families were run later
and sit in their own trees (#234, #238), next to the August ladder, whose Open-book arm has a
250-word note and an older formula catalogue and whose Program-Solve arm stops at 2,048 program
tokens. The read-outs that put a family's test-set gap next to another set (Test-B, CMedCalc-Bench,
MIMIC-IV, the repair turn) ask here, so the gpt-oss comparator is the whole-note Open-book arm and
Program-Solve at 8,192 program tokens, the flags its external runs used.
"""
LADDER = 'output/experiments/medcalc_bench_decomp_ladder_{fam}'

ARM_ROOTS = {
    'gptoss': {
        'A3': LADDER.format(fam='gptoss_a3_fullnote'),
        'E4': LADDER.format(fam='gptoss_e4_p8192'),
        'E1': LADDER.format(fam='gptoss_e1_p8192'),
        'E4R': LADDER.format(fam='gptoss_e4r_p8192'),
    },
}


def arm_root(fam, arm):
    """Tree holding `arm` of `fam` on the MedCalc-Bench test set."""
    return ARM_ROOTS.get(fam, {}).get(arm, LADDER.format(fam=fam))
