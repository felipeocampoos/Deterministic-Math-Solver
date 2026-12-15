"""How much the five seeds actually move a greedy arm, and what they control.

Review 3 asked what the five seeds are, given that the main arms decode
greedily. Reading the runner rather than guessing:

  * run_medcalc_bench_free_text.py's request body is built in call_model,
    which passes only model, messages, temperature and max_tokens. There is
    no seed field, so --seed never reaches the server.
  * --seed reaches maybe_sample (prepare_hf_medcalc_bench.py), which is a
    no-op for these runs: every one has sample_size 0, the full 1,100.
  * --seed reaches build_eval_batches (eval_batching.py) as random_seed. In
    unique mode that is ds.sample(frac=1.0, random_state=seed), so the seed
    fixes the order in which the 1,100 cases are sent, nothing else.
  * --seed names the checkpoint file and the run id, so two seeds cannot
    overwrite one another.
  * The worked example is chosen by a separate flag, --icl-seed, in
    select_icl_example. Every arm on disk pins it to 42 except the two Note
    only arms (A1, A2), whose manifests carry icl_seed equal to the run seed,
    so only those two change their worked example across seeds.
  * Sampling exists only in the vote arms: _generate_program calls the model
    at args.candidate_temperature (0.7) when --program-votes is above one,
    and the recalled Extract-Solve arm samples three candidates the same way.
    Those draws are unseeded, because the request carries no seed field.

So for the greedy arms the five runs are repeated greedy decodes over a
reshuffled case order, not five samples from a distribution. This script
measures what is left: per family and arm, the share of cases whose is_correct
is identical across all five seeds, and the mean pairwise per-case agreement.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/seed_agreement.py [out.csv]
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import result_files

FAMS = [('qwen', 'Qwen2.5-7B'), ('qwen32b', 'Qwen2.5-32B-AWQ'), ('mistral', 'Mistral-7B-v0.3'), ('phi35', 'Phi-3.5-mini')]
# The greedy arms: every one decodes at temperature 0. A1 and A2 are the note
# arms whose worked example changes with the seed.
ARMS = ['A1', 'A2', 'A3', 'A5', 'E1', 'E4', 'E5']
# The arms whose worked example moves with the seed, from the run manifests'
# config.icl_seed.
ICL_VARIES = {'A1', 'A2'}


def matrix(fam, arm, leaf='all'):
    """Cases by seeds, 1 where the row scored correct. Only cases every seed
    has are kept, so a pair of columns is always comparable."""
    paths = result_files(f'output/experiments/medcalc_bench_decomp_ladder_{fam}', arm, leaf)
    if not paths:
        return None
    d = pd.concat([pd.read_csv(p, usecols=['id', 'seed', 'is_correct']) for p in paths])
    d = d.drop_duplicates(['seed', 'id'], keep='last')
    d['is_correct'] = d.is_correct.astype(bool).astype(int)
    m = d.pivot(index='id', columns='seed', values='is_correct').dropna()
    return m.astype(int) if len(m.columns) > 1 else None


def summarize(fam, arm, m):
    a = m.to_numpy()
    n, k = a.shape
    identical = (a == a[:, :1]).all(axis=1)
    pairs = [(a[:, i] == a[:, j]) for i, j in combinations(range(k), 2)]
    per_case_pair = np.mean(pairs, axis=0)
    per_seed_acc = a.mean(axis=0) * 100
    return dict(family=fam, arm=arm, seeds=k, seed_list=', '.join(str(s) for s in m.columns), n_cases=n,
                acc_mean=round(float(per_seed_acc.mean()), 2),
                acc_seed_sd=round(float(per_seed_acc.std(ddof=1)), 2),
                identical_pct=round(100 * float(identical.mean()), 2),
                pairwise_pct=round(100 * float(per_case_pair.mean()), 2),
                always_right_pct=round(100 * float((a == 1).all(axis=1).mean()), 2),
                always_wrong_pct=round(100 * float((a == 0).all(axis=1).mean()), 2),
                varies_pct=round(100 * float((~identical).mean()), 2),
                worked_example='changes with the seed' if arm in ICL_VARIES else 'fixed across seeds')


def main(out='output/experiments/seed_agreement.csv'):
    rows = []
    for fam, _ in FAMS:
        for arm in ARMS:
            m = matrix(fam, arm)
            if m is None:
                continue
            rows.append(summarize(fam, arm, m))
    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.set_option('display.width', 220); pd.set_option('display.max_columns', 20)
    print(df.to_string(index=False))
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/seed_agreement.csv')
