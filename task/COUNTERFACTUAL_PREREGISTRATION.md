# Preregistration: counterfactual single-variable edits (issue #41)

Committed before any counterfactual run. Changes after the first run starts go in a dated Amendments
section at the end; the text above it is not edited.

## 1. Question

When one input value in a case is edited so the correct answer provably changes, does the model
recompute, or return the answer that was correct before the edit? A stale answer on an edited case is
evidence that the model recalls a note-to-answer pair rather than computing.

## 2. Suite (built by `adapters/counterfactual_adapter.py`, `datasets/medcalc_counterfactual_v130/`)

Source: MedCalc-Bench Verified test split at revision `5488179295e0493424dadf584adc730a5eea7417`.
Gold for edited cases: the upstream reference implementations (ncbi-nlp/MedCalc-Bench
`calculator_implementations`, commit `20b10f9`). Rules, in order:

1. Gate: the upstream implementation on the row's own entities reproduces the published answer
   exactly. 1,065 of 1,100 rows pass (24 mismatch, all Caprini, APACHE II and HEART; 11 more fall inside
   the band but not exactly). The issue text's 1,100 of 1,100 does not hold on the Verified split.
2. The first numeric non-age entity whose literal value occurs exactly once in the note.
3. Value x 1.30, rounded to the literal's decimal places, written into the note and the entities.
4. Kept if the recomputed answer changes and the old and new tolerance bands are disjoint (decimal
   +-5%, integer and date exact).

Result: 605 cases over 44 calculators (502 decimal, 83 integer, 20 date); the edit lies within the
first 120 note words in 335 cases and within 250 in 508. `edits.csv` holds per case the entity, old and
new values and gold, the word index and the text around the edit. Audit: for 491 of the 565 edits with
a unit (86.9%) the unit follows the number within 15 characters; the inspected misses are correct
mentions written another way (blood pressure as "140/80 mmHg", a value in parentheses, degrees as
"°C"), so the rule rarely edits the wrong number, but it is not verified by hand for every case.

`original/` holds the same 605 cases unedited. Both directories carry the unedited Verified `one_shot`
split, so the worked example is identical across variants.

## 3. Runs

Both variants are run on the same server, the same runner commit and the same flags, so the paired
contrast is free of code, catalogue and serving-stack drift (the lesson of #234). The committed ladder
runs are not reused as the original arm.

| Arm | Method and flags (copied from the committed ladder manifests) | What reaches the model |
|---|---|---|
| A1 Note only | `one_shot_cot`, `--entity-mode none`, `--max-case-words 250` (the one-shot cap makes it 120), `--max-tokens 4096`, `--icl-seed $SEED` | the note only; the edit is visible in 335 cases |
| A3 Open-book arithmetic | `medcalc_open_book`, gold entities, `--max-case-words 0`, `--max-tokens 4096` | formula, edited entities, whole note |
| E4 Program-Solve | `medcalc_tool_program_solve --program-open-book`, gold entities, `--tool-program-max-tokens 2048` | formula, edited entities, whole note |

Models: Qwen2.5-7B-Instruct (Hub 2024-09-16, after MedCalc-Bench appeared on arXiv on 2024-06-17) and
Mistral-7B-Instruct-v0.3 (Hub 2024-05-22, before it). Mistral is the pre-release anchor. Seeds 42 to 46.
2 models x 3 arms x 2 variants x 5 seeds = 60 runs of 605 cases, `slurm/counterfactual_arms.slurm`.

## 4. Estimands

- **Stale-answer rate** (primary), per model and arm: among (case, seed) pairs correct on the original
  variant, the fraction whose edited-variant prediction falls inside the original band and outside the
  new one. Numerator and denominator printed; Clopper-Pearson 95% interval and one-sided 95% upper bound.
- **Accuracy drop**: original minus edited accuracy, paired on (id, seed), calculator-cluster bootstrap
  (`paired_gap`, 10,000 draws, seed 0), with the case-level interval beside it.
- **Strata**: A1 by edit inside or outside the first 120 words (outside, only a stale answer is
  possible if the model ignores the note, so this separates memory from not reading); output type
  (decimal against integer and date).

## 5. Verdict rules

- Memorisation signal: A1 stale-answer rate for Qwen2.5 above Mistral's, both on edits inside the
  window, with non-overlapping intervals. Equal rates mean the perturbation, not memory, drives any drop.
- A3 and E4 receive the edited entities directly; a stale-answer rate there with an upper bound below
  5% is reported as "the model recomputes from supplied inputs".
- A null is stated as an upper bound, never as "no contamination".

## 6. Known limits

The anchor is one model; release-date ordering is the only contamination proxy. Edits are x1.30 and can
cross clinical thresholds, which is distribution shift as well as a test of memory. 44 of 55 calculators
are covered; boolean-only calculators cannot be edited this way.

## Amendments

### Amendment 1 (2026-11-10), before any counterfactual prediction is read

Responds to the review of `3503183` on #239. State when written: the 60 runs are in progress (servers
cancelled on 8 Nov at 21:25 after about 1.5 h, resubmitted on 10 Nov, resuming from checkpoints). Only
checkpoint row counts were looked at; no prediction, accuracy or stale count from any counterfactual
run has been read. The numbers below come from the committed ladder runs (Qwen2.5-7B and Mistral-7B,
A1/A3/E4, 5 seeds) restricted to the 605 suite ids, and from `edits.csv`. The analysis is fixed in code
in `analysis/counterfactual_readout.py` (tests in `tests/test_counterfactual_readout.py`), committed
with this amendment. Sections 1 to 6 stand except where replaced here.

**A1.1 Interval for the stale-answer rate (replaces Clopper-Pearson over pairs in section 4).** Seeds
are not independent: on these ids all five seeds agree on 93.6 to 94.9% of cases for A3 and E4 and on
58.5 to 71.6% for A1 (the ICL seed changes the worked example), and the calculator design effect on
accuracy is 6.1 to 12.7. The rate is still computed over (case, seed) pairs, but its interval is a
calculator-cluster bootstrap (whole calculators with all their cases and seeds, ratio estimator, 10,000
draws, seed 0). Every rate is printed with stale pairs, denominator pairs, distinct cases and
calculators. With a zero numerator the bootstrap is degenerate and the bound is Clopper-Pearson on
distinct cases. Stale means the edited-variant answer, scored by the runner's `score_prediction`
against the original gold and band, is correct there.

**A1.2 Primary contrast and verdict wording (replaces section 5, rule 1).** One confirmatory test:
Qwen2.5 minus Mistral stale rate, A1, edit inside the first 120 words, with one joint calculator draw
for both models per bootstrap replicate. If the 95% interval excludes 0 the result is stated as "Qwen2.5
returns the pre-edit answer more often than Mistral", reported as consistent with memorisation and not
as proof of it: the two models also differ in capability and in original-variant accuracy, which is the
denominator, so release date is not the only difference between them. Otherwise it is stated as "no
resolved difference in stale-answer rate" with the interval. The sentence "Equal rates mean the
perturbation, not memory, drives any drop" is withdrawn.

**A1.3 A1 outside the window is a control.** With the edit past word 120 the A1 prompt should be
identical in both variants (checked through `primary_prompt_hash`; cases where the hashes differ move
to the inside-window stratum), so the stale rate there should be close to 100% by construction; it
measures run to run reproducibility, not memory. It is read first as a pipeline check; a value well below 100% stops the
read-out until explained.

**A1.4 Multiplicity.** Confirmatory family: A1.2 only. Secondary family: the four A3/E4 statements per
model, each a one-sided 98.75% bound (Bonferroni over four); "the model recomputes from supplied
inputs" requires the bound below 5%. Accuracy drop (original minus edited, `paired_gap`): six model x
arm comparisons, Holm-adjusted permutation p beside the raw p. Everything else (output type, the
sensitivity sets, per-calculator rates, A1.3) is exploratory, labelled so and not adjusted.

**A1.5 Power.** Expected denominators for A1 inside the window, from the committed ladder: Qwen2.5 616
correct pairs on 172 distinct cases, Mistral 336 on 153. At a Mistral stale rate of 10, 25 or 50% that
is about 34, 84 or 168 stale pairs (15, 38 or 76 cases). Smallest Qwen2.5 minus Mistral difference
detectable with 80% power at two-sided 5%, using distinct cases: 9.3 to 15.6 pp with no clustering, 18.7
to 31.1 pp at a design effect of 4, 29.5 to 49.2 pp at 10 (the range spans base rates 10 to 50%). The
design effect for stale rates is not known in advance; on accuracy it is 8 to 13 for A1. The primary
contrast can therefore resolve only large differences, and a null is reported as the interval on the
difference, never as equal rates. For A3 and E4, zero stale cases give one-sided 98.75% bounds of 0.9%
(Qwen2.5) to 1.8% (Mistral E4); five stale cases on Mistral E4 already reach about 5.1%.

**A1.6 Per-calculator floor.** Per-calculator rates are shown only for calculators with at least 10
edited cases (32 of 44, covering 558 of 605 cases); the other 12 calculators are pooled as one row.

**A1.7 Sensitivity sets (exploratory), `datasets/medcalc_counterfactual_v130/sensitivity_sets.csv`.**
S1, 12 cases: an unedited alternate-unit mention sits next to the edit (for example `usmle-1002:4`,
"105 kg (231 lb)" with 105 edited to 136; weights in lb, heights in ft/in or inches, temperatures in
°F, albumin in g/L). S2, 40 cases: S1 plus the 35 weight or height edits whose note states a BMI that
the edit leaves unchanged (Cockcroft-Gault, ideal and adjusted body weight, maintenance fluids, free
water deficit, body surface area; BMI is not these calculators' output, so the leak check passed, but
it still contradicts the edit). S3, 67 cases:
the x1.30 edit gives a physiologically implausible value (temperature above 43 °C or 109.4 °F: 28;
chloride above 140: 22; sodium above 180: 11; heart rate above 220: 6), which invites the model to doubt
the value independently of memory. The review counted 20 alternate-unit cases; the detector here
finds 12, and any id from the review not in S1 is added to S1 before the read-out.

**A1.8 Hand check, `datasets/medcalc_counterfactual_v130/hand_check_50.csv`.** 50 rows read against the
note: 25 of the 74 that fail the automatic unit check and 25 of the rest (`random_state=0`). In 50 of 50
the edited literal is the mention of the named entity. The 25 failures are unit spellings, not wrong
numbers: mmol/L for mEq/L, "°C" or "°F" attached, "milligrams per deciliter", systolic written as
"130/80", no unit ("Tm 99", "Cl 95,"). One row (`pmc-6713257-1:20`) is in S2 and 15 are in S3. The first
read was AI-assisted; a human second read is open (column `second_reader`).

**A1.9 Process.** The client launcher now checks that the shared endpoint file names the node of the
current server and that the endpoint answers before starting clients, so a server replacement cannot
point in-flight clients at a dead endpoint.

### Amendment 2 (2026-11-10), after the 60 runs finished and before the read-out is run

Factual corrections from the 60 run manifests; no estimand, rule or threshold changes.

- All 60 runs: runner commit `3503183`, vLLM 0.28.0, 605 unique ids and one seed per file, seeds 42 to
  46 per model x arm x variant, flags identical between the two variants. Manifests record
  `git.dirty_worktree: true` (untracked logs in the ORCD worktree) and leave
  `dataset.checkpoint_revision` null; the model revisions are the single snapshots in the shared ORCD
  HF cache, `a09a35458c702b33eeacc393d103063234e8bc28` (Qwen2.5-7B-Instruct) and
  `c170c708c41dac9275d15a8fff4eca08d52bab71` (Mistral-7B-Instruct-v0.3), each with `refs/main` on it.
- Section 3 says E4 sees the whole note. It ran with `--max-case-words 250` (the runner default, the
  same as the committed ladder E4), so E4 sees the first 250 words plus the edited gold entities. The
  edited value reaches E4 through the entities in every case.
- Section 3 says the flags are copied from the committed ladder manifests. For E4 the committed
  open-weights ladder manifests (`medcalc_bench_decomp_ladder_{qwen,mistral}/E4/.../all`) record
  `entity_mode: none`, while these runs use gold entities, as section 3's table states. The E4
  denominators and bounds in A1.5 therefore come from a differently configured run and are indicative
  only. The original-versus-edited contrast is within these runs and is not affected.
- The servers were replaced once (8 Nov cancellation, 10 Nov resubmission); runs resumed from their
  checkpoints on the same commit and stack.

### Amendment 3 (2026-11-14), after the first read-out is known and before any Qwen2 run

Written with the first read-out in hand (`output/experiments/counterfactual_v130/RESULTS.md` at
3efd75f: Qwen2.5 3.70%, Mistral 8.50%, difference -4.81 pp, no resolved difference). Nothing above is
changed and the registered read-out (`readout.json`, `per_calculator_stale.csv`) is not rerun with new
inputs. This amendment adds one model and one contrast, both labelled as added after the primary
result. No Qwen2 prediction on this suite exists at the time of this commit.

**A3.1 Why.** The primary contrast compares a post-release model with a pre-release model from another
family, so family and capability differ along with release date (section 6, A1.2). An anchor from the
same family removes the family difference. It does not remove the capability difference.

**A3.2 Model.** `Qwen/Qwen2-7B-Instruct`, Hub repository created 2024-06-04, revision
`f2826a00ceef68f0f2b946d945ecc0477ce4450c`. MedCalc-Bench appeared on arXiv on 2024-06-17 (section 3),
13 days later. The Hub date bounds the release of the weights, not the content of the training data.

**A3.3 Runs.** Family tag `qwen2`. Same suite, arms (A1, A3, E4), variants, seeds 42 to 46, flags,
runner code and serving stack (vLLM 0.28.0, `--max-model-len 8192`) as the Qwen2.5 and Mistral runs: 30
runs of 605 cases. The run worktree is at 9c680b7, which is 3503183 plus result files with no code
difference; the manifests will record 9c680b7. Output under
`output/experiments/medcalc_counterfactual_v130_qwen2/`.

**A3.4 Added contrast.** Qwen2.5 minus Qwen2 stale rate, A1, edit inside the first 120 words, estimator
and joint calculator bootstrap as in A1.1 and A1.2 (10,000 draws, seed 0), using the committed Qwen2.5
runs. It is a secondary contrast added after the primary result was seen; the primary result and its
wording stand whatever this shows. Two between-model contrasts now exist, so the interval is given at
95% and at 97.5% (Bonferroni over two), and a difference is called resolved only if the 97.5% interval
excludes 0. Wording: "Qwen2.5 returns the pre-edit answer more often than Qwen2", the reverse, or "no
resolved difference in stale-answer rate". A resolved excess for Qwen2.5 is consistent with
memorisation and is not proof of it.

**A3.5 Other Qwen2 statements.** A3 and E4 stale-rate upper bounds are given at the registered 98.75%
and at 99.17% (one-sided, Bonferroni over the six A3/E4 statements of three models); "recomputes from
supplied inputs" for Qwen2 uses the 99.17% bound below 5%. The four existing statements keep their
registered level. Accuracy drops for the three Qwen2 arms: `paired_gap`, Holm within these three.
Output type and the sensitivity sets S1 to S3 are exploratory.

**A3.6 Control.** The A1 outside-window rate is listed first in the output and reported for both Qwen
models. The first read-out showed that it measures how often a correct answer is reproduced between
runs and is not near 100% (RESULTS.md, "Order of reading and the control"), so no stop rule is tied to
its value. The pipeline checks before reading are: 30 result files of 605 rows, seeds 42 to 46 in each
arm and variant, manifests on the registered revision, and no pair outside the window with differing
A1 prompt hashes.

**A3.7 Power and limits.** No power claim is made. The in-window A1 denominator is the number of pairs
Qwen2 answers correctly on the original variant, which is not known in advance and may be smaller than
Qwen2.5's 622; the interval is reported with that denominator. Three 7B checkpoints still cannot
separate release date from capability or training recipe. Qwen2 and Qwen2.5 were released three months
apart and may share training data from before the preprint.

**A3.8 Code.** `analysis/counterfactual_readout.py --same-family` writes `readout_qwen2.json`. The
default invocation is unchanged and regenerates the committed `readout.json` and
`per_calculator_stale.csv` byte for byte (checked at this commit).
