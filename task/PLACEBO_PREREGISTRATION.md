# Preregistration: wrong-formula and name-obfuscated placebo arms (issue #42)

Committed before any placebo run. The commit hash of this file is quoted in the issue. Any change after the first
run starts is a dated amendment at the end of this file, never an edit of the text above it.

## 1. Question

Is the open-book formula gain caused by the formula's **content**, or by formula-shaped text that cues retrieval of
an already-memorised procedure? The claim "formula access helps" is otherwise correlational, and the first reviewer
question is whether any formula-shaped block would do the same.

## 2. Design

All arms are the single-call `medcalc_open_book` method: one call per case, temperature 0, `--max-tokens 4096`,
`--max-case-words 250`, default `--entity-mode gold`, 1,100 test cases, seeds 42 to 46, one output root per arm
(`output/experiments/medcalc_placebo/<mode>/...`). The only thing that differs between arms is the text of the
"Calculator formula:" block, which `calculator_formulas.render_formula(calculator, mode, mapping_seed)` produces.

| Arm | Formula block |
|---|---|
| `correct` | the calculator's own formula (rerun at this protocol; nothing is reused) |
| `sibling_wrong` | the formula of a same-category calculator with a different formula string; a derangement within each category; `dosage` is forced (two members) and flagged |
| `unrelated_fluent` | a real formula of another category, word count within max(5, 25%) of the target's. Primary scaffolding control |
| `name_obfuscated` | the correct formula with calculator-name tokens and eponyms replaced by `SCORE X` (54 of 55 formulas change; Steroid Conversion has no name token). Tests only whether the name must be attached to the formula text: per the issue, 54 of 55 questions name the calculator and the entities name the variables, so this arm cannot remove the recall cue |
| `shuffled_tokens` | the correct formula's tokens in a seeded random order. **Exploratory only**: a scrambled block is behaviourally indistinguishable from an ignored one, and word counts are not tokenizer-token counts |
| `no_formula` | **existing**, not rerun: the ladder `A3b` (same open-book template, formula suppressed, 250-word note, gold entities, 5 seeds) is the primary baseline; `zero_shot_cot` at 250 words (`medcalc_bench_lenmatch_*`) is a secondary baseline (its prompt ends "Final answer:", not "Reasoning:") |

Models: Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3 (L40S); gpt-4.1-nano and gpt-4.1-mini only if the
project owner approves the API spend at launch. No gpt-oss, no gpt-5 model.

Known limits of the arms, from `inventory.csv`: the longest formula (APACHE II, 402 words) has no other-category
formula of its length, so `unrelated_fluent` is shorter there (its longest block is 170 words, median 32 as in the
other arms); `name_obfuscated` and `sibling_wrong` leave word counts essentially equal. gpt-4.1 token counts are
not in the inventory (tiktoken is not installed in the project environment).

Mapping seeds: seed 0 on all 55 calculators is the primary `sibling_wrong`; seeds 1 and 2 are run only on the fixed
20-calculator subset in `mapping_subset.csv` (drawn with seed 20261107, `dosage` excluded because its mapping cannot
vary with the seed). `unrelated_fluent` and `shuffled_tokens` use seed 0.

## 3. Predictions

If **content** drives the effect: `sibling_wrong`, `unrelated_fluent` and `shuffled_tokens` all collapse toward
`no_formula`; `name_obfuscated` stays near `correct`. If **scaffolding** drives it: `unrelated_fluent` and
`shuffled_tokens` stay near `correct`. A third outcome is pre-committed as reportable: the recovery fraction is
indistinguishable from both ends, in which case the honest statement is that the design cannot resolve the question
at n = 1,100 with 55 clusters, quoted against the realised MDE.

## 4. Primary estimand and verdict rules

Recovery fraction `R = (arm - no_formula) / (correct - no_formula)`, accuracy means over seeds 42 to 46, with a
calculator-cluster bootstrap CI on the ratio (10,000 resamples of the 55 calculators, all 20 cases of a calculator
carried together). Verdict per arm: **collapses** if the upper CI bound of R is below 0.5 and the point estimate is at
most 0.25; **retained** if the lower CI bound is above 0.5 and the point estimate is at least 0.75; otherwise
**intermediate or unresolved**. If `correct - no_formula` has a calculator-cluster CI that includes 0 for a model, R
is not reported for that model.

## 5. Inference

- Unit of analysis: the calculator. The manipulation is assigned once per calculator, so a case-level bootstrap is
  anticonservative (design effect about 2.4 on comparable contrasts). The case-level interval is reported beside the
  clustered one, labelled anticonservative.
- Sign-flip permutation test at the calculator level, not the case level.
- Contrast family, Holm-corrected within model: each of the four placebo arms against `correct` and against
  `no_formula` (8 contrasts). `shuffled_tokens` contrasts are labelled exploratory.
- Equivalence: TOST at a **6 pp** margin on `correct - sibling_wrong`. The realised clustered MDE at 80% power is
  printed next to every non-significant result and a failed two-sided test is never reported as no effect. For the 7B
  models the paired SE of an arm contrast measured on existing data is about 4 pp (`note_budget_lenmatch.csv`, Qwen
  zero-shot against open-book: cluster CI [-31.95, -15.25]), an MDE near 12 pp, so a 6 pp equivalence verdict will
  usually be unavailable for them; the rule is: an equivalence verdict is stated only when the realised MDE is at most
  6 pp, otherwise the result is reported as unresolved at that margin.
- Trend: a linear contrast across {`no_formula`, `shuffled_tokens`, `correct`} on the 55 calculator-level means with
  a permutation null over calculators (exploratory).
- Mapping sensitivity: `sibling_wrong` under mapping seeds 0, 1 and 2 on the 20-calculator subset; the verdict must
  hold for all three, otherwise it is reported as mapping-dependent.
- High-gain subgroup: the 15 calculators with the largest `correct - no_formula` delta. No matched `correct` and
  `no_formula` pair exists on main for the 7B models (the 250-word open-book runs are not committed), so the
  subgroup is selected **inside this experiment**: delta from seeds 42 and 43 picks the 15, and the placebo contrasts
  on that subgroup are evaluated on seeds 44 to 46 only, which avoids selecting on the outcome being tested. The
  full-sample top 15 is reported as descriptive.
- Gates reported before any contrast, per arm: blank-prediction rate (must stay under 1%), numeric parse rate,
  rendered formula word count against the inventory, 1,100 rows per seed.

## 6. Mechanism metrics (scoped)

- Mismatch-flag rate: the fraction of `sibling_wrong` responses whose text flags the formula as inconsistent with the
  question. The keyword regex is validated first on 100 hand-labelled responses (precision and recall reported); an
  unvalidated rate is not reportable. Clustered CI. A null on `sibling_wrong` has two explanations (the model
  ignored the formula, or it noticed and used the right one) and this rate is the only thing that separates them.
- Faithfulness rate: the fraction of `sibling_wrong` answers closer to the value the injected formula implies than to
  the true answer. Measurable only on a designated subset of calculators that have a deterministic implementation and
  whose injected sibling is computable from the case's own entities (BMI, Body Surface Area, Estimated Due Date,
  Estimated Gestational Age, the four QTc variants and Serum Osmolality, 9 calculators, 180 rows). The sibling pairs
  for these 9 are pinned by hand in a dated amendment before launch; n is stated next to every rate.

## 7. Deviations from the issue text, and why

1. The issue asks for a rerun of `correct` for every model; this plan reruns it for all (it is one arm per model)
   but reuses `A3b` and `zero_shot_cot` as `no_formula`, because both already exist for Qwen and Mistral with the
   same protocol and seeds, and `A3b` shares the open-book template exactly.
2. The issue's 20 h server job is replaced by 12 h `mit_preemptable` jobs; checkpoint and resume are merged.
3. The issue's "high-gain 15 in existing data" is replaced by the split-sample rule above (no matched pair on main).
4. The issue's "14 distinct formula strings in lab test" no longer holds: after the alias fixes all 55 formulas are
   distinct (19 in lab test). The sibling constraint (never an identical string) is kept and tested.

## 8. Files

`calculator_formulas.py` (`render_formula`, `calculator_categories.json`), `run_medcalc_bench_free_text.py`
(`--formula-mode`, `--formula-mapping-seed`, five provenance columns), `analysis/placebo_inventory.py`
(`inventory.csv`, `sibling_mapping.csv`), `analysis/placebo_prompt_identity.py` (`prompt_identity.csv`: for all 1,100
cases a placebo prompt differs from `correct` only inside the formula block), `analysis/placebo_subset.py`
(`mapping_subset.csv`), tests in `tests/test_formula_modes.py`.

## Amendments

### Amendment 1, 2026-11-10 (after the runs, before this analysis was committed)

Recorded because the preregistration above is not edited. None of these changes a design choice made before the runs;
they record what the analysis script (`analysis/placebo_analysis.py`) does where the text was open, and facts about the
launch.

1. **Launch provenance.** The runs were launched on 7 Nov from commits `b2f169f` (code and preregistration) and
   `8ed84e8` (SLURM units, which adds only the unit script to `b2f169f`). All 70 manifests (50 placebo, 20 mapping)
   record `commit_sha=8ed84e8` and `dirty_worktree: true`. A check on 10 Nov showed no modified tracked file in the
   launch worktree, only untracked files (the runs' own output directories, a smoke-test directory and the analysis
   script), so the flag reflects untracked files; the state at the moment of launch is not recorded beyond the flag.
   The formula catalogue (`calculator_formulas.py`) at the launch commit has git blob
   `b0a6fb7d88db4a0ece42b2efda356c7c50e71356`. All 70 runs (50 placebo, 20 mapping) ran on vLLM 0.26.0, as each manifest records. The manifests do not record the GPU; the unit scripts (`slurm/placebo_unit.slurm`, `slurm/placebo_map_unit.slurm`) requested one L40S.
2. **`correct` is not the paper's Open-book arm.** `correct` reads 250 words; the paper's Open-book arm (A3) reads the
   whole note. Measured on the same ids and seeds (calculator-cluster bootstrap, 10,000 draws): `correct` minus ladder A3
   is -0.55 pp [-1.93, 0.82] for Qwen2.5-7B and +0.04 pp [-3.71, 3.51] for Mistral-7B, no resolved difference. This holds
   for these two models with gold entities. The catalogue is the same: the fingerprint of `CALCULATOR_FORMULAS` and
   `FORMULA_ALIASES` (sha256 of the sorted JSON, first 12 hex digits) is `44da838a4e51` with 83 texts at the ladder
   A3 commits (`a0e4ab1` Qwen, `0bd8a85` Mistral) and at the launch commits (`b2f169f`, `8ed84e8`), computed with the
   fixed guard of #242. The file blob differs (`488bec33` against `b0a6fb7d`) only because #236 added `render_formula`
   and the mode code, not formula texts.
3. **`no_formula` is ladder A3b** (same open-book template, formula suppressed, 250-word note, gold entities, 5 seeds),
   as section 2 states; its manifests are read from `medcalc_bench_decomp_ladder_{qwen,mistral}/A3b`. Those manifests
   (August) do not record `vllm_version`, so the serving stack of `no_formula` is not known, while the placebo arms ran
   on 0.26.0. This drift cannot touch `correct - sibling_wrong` (same runs) but it enters R and the four placebo minus
   `no_formula` contrasts. It is sized by the same-stack check proposed in #245 (`no_formula`, `correct` and
   `sibling_wrong` on one server); until that is read, the limit stands.
4. **Sign-flip test.** The p-value is a sign-flip permutation over the 55 calculators (calculator-level mean differences,
   10,000 draws), as section 5 requires, not the case-level flip inside `paper_paired_stats.paired_gap`; the case-level
   interval is printed beside the clustered one and labelled anticonservative.
5. **TOST.** A verdict of non-equivalence is stated when the whole 90% calculator-cluster interval of
   `correct - sibling_wrong` lies beyond the 6 pp margin, whatever the MDE; the "unresolved at 6 pp" rule applies only when
   the interval straddles the margin and the realised MDE exceeds 6 pp.
6. **Trend.** Operationalised as the slope on scores 0, 1, 2 across `no_formula`, `shuffled_tokens`, `correct` over the
   calculator means, with a permutation null that shuffles the three arm values within each calculator (exploratory).
7. **Mapping subset.** The 20 names in `mapping_subset.csv` are catalogue names; nine differ from the dataset's
   `calculator_name`. The 400 ids (`mapping_subset_ids.csv`) are selected through each row's
   `formula_source_calculator` column, which gives 20 calculators with 20 cases each. Mapping seeds 1 and 2 were run on
   those ids (`slurm/placebo_map_unit.slurm`, output in `medcalc_placebo_mapping/`); seed 0 is the primary run restricted
   to the same ids.
8. **Not run.** The gpt-4.1-nano and gpt-4.1-mini arms (no valid API key, spend not approved), the 100 hand-labelled
   responses, and with them the mismatch-flag and faithfulness metrics of section 6. They are reported as not done.
9. **High-gain subgroup ordering.** The first committed `placebo_highgain.csv` ordered calculators by delta with an
   unkeyed `sort_values`, so a tie at the 15th place (Mistral: FeverPAIN and Wells' PE, 32.5 pp) was resolved by the
   pandas version. The order is now delta descending, then calculator name ascending (`ranked()`, with a test), and the
   table is regenerated: Qwen is unchanged in content; Mistral's subgroup takes FeverPAIN, giving `correct` 65.11,
   `no_formula` 14.11 and `sibling_wrong` R -0.011 (it was 66.11, 15.00, -0.026 with Wells). The confirmatory tables do
   not use this subgroup.
