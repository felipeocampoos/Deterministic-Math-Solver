# Scientific-notation rescore replay (#261)

Zero-GPU replay of the parser fix on the committed per-case results. The committed CSVs are not modified.

## Scope

- Result files read: 1507 (skipped for missing columns: 0).
- Rows whose raw_prediction contains a digit followed by an exponent: 977.
- Rows whose parsed value or verdict changes: 852.
- Verdict changes: 66; correct to incorrect (false positives removed): 66; incorrect to correct (false negatives fixed): 0.
- Of the verdict changes, 59 are rows whose tool_answer is in exponent notation and 7 are rows where the model wrote the exponent in its own answer.
- Changed rows whose committed is_correct disagrees with the pre-fix rescore: 0.

## Largest per-directory shift (mean over seeds)

- gpt_and_med_lm_evaluation/output/experiments/riskcalcs_core150_mistral/E4/test/openai_compatible/free_text/medcalc_tool_program_solve/mistralai_Mistral-7B-Instruct-v0.3/all: 51.2000 to 50.5333 (-0.6667 pp).
- Largest shift on an E4 directory: gpt_and_med_lm_evaluation/output/experiments/riskcalcs_core150_mistral/E4/test/openai_compatible/free_text/medcalc_tool_program_solve/mistralai_Mistral-7B-Instruct-v0.3/all: 51.2000 to 50.5333 (-0.6667 pp).

## Directories with a verdict change (mean over seeds)

| directory | seeds | rows changed | old acc | new acc | delta pp |
|---|---|---|---|---|---|
| gpt_and_med_lm_evaluation/output/experiments/riskcalcs_core150_mistral/E4/test/openai_compatible/free_text/medcalc_tool_program_solve/mistralai_Mistral-7B-Instruct-v0.3/all | 5 | 5 | 51.2000 | 50.5333 | -0.6667 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_counterfactual_v130_mistral/original/E4/test/openai_compatible/free_text/medcalc_tool_program_solve/mistralai_Mistral-7B-Instruct-v0.3/all | 5 | 6 | 34.3140 | 34.1157 | -0.1983 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench_decomp_ladder_qwen/E1F/test/openai_compatible/free_text/medcalc_tool_program_solve/Qwen_Qwen2.5-7B-Instruct/all | 5 | 10 | 71.4182 | 71.2364 | -0.1818 |
| gpt_and_med_lm_evaluation/output/experiments/cmedcalc_numeric_mistral/E1/test/openai_compatible/free_text/medcalc_tool_program_solve/mistralai_Mistral-7B-Instruct-v0.3/all | 5 | 7 | 6.8966 | 6.7178 | -0.1788 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench_decomp_ladder_llama/E1/train/openai_compatible/free_text/medcalc_tool_program_solve/meta-llama_Llama-3.1-8B-Instruct/testb_ids_all | 5 | 6 | 22.6460 | 22.5365 | -0.1095 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench_decomp_ladder_medgemma4b/A3/train/openai_compatible/free_text/medcalc_open_book/google_medgemma-4b-it/testb_ids_all | 5 | 5 | 45.7482 | 45.6569 | -0.0912 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench_decomp_ladder_mistral/E4/test/openai_compatible/free_text/medcalc_tool_program_solve/mistralai_Mistral-7B-Instruct-v0.3/all | 5 | 5 | 31.4364 | 31.3455 | -0.0909 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench_decomp_ladder_mistral/E4R/test/openai_compatible/free_text/medcalc_tool_program_solve/mistralai_Mistral-7B-Instruct-v0.3/all | 5 | 5 | 36.2727 | 36.1818 | -0.0909 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench_decomp_ladder_medgemma27b/E4/test/openai_compatible/free_text/medcalc_tool_program_solve/google_medgemma-27b-text-it/all | 5 | 4 | 83.4727 | 83.4000 | -0.0727 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_counterfactual_v130_mistral/edited/E4/test/openai_compatible/free_text/medcalc_tool_program_solve/mistralai_Mistral-7B-Instruct-v0.3/all | 5 | 2 | 30.8760 | 30.8099 | -0.0661 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_counterfactual_v130_qwen/original/E4/test/openai_compatible/free_text/medcalc_tool_program_solve/Qwen_Qwen2.5-7B-Instruct/all | 5 | 2 | 80.8926 | 80.8264 | -0.0661 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench/test/openai/free_text/medcalc_open_book_bodhi/gpt-4-1-nano/all | 5 | 2 | 69.4364 | 69.4000 | -0.0364 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench_decomp_ladder_medgemma27b/E4R/test/openai_compatible/free_text/medcalc_tool_program_solve/google_medgemma-27b-text-it/all | 5 | 2 | 85.9273 | 85.8909 | -0.0364 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench_decomp_ladder_mistral/E5/test/openai_compatible/free_text/medcalc_tool_program_solve/mistralai_Mistral-7B-Instruct-v0.3/all | 5 | 2 | 26.9455 | 26.9091 | -0.0364 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench_decomp_ladder_qwen/E4/test/openai_compatible/free_text/medcalc_tool_program_solve/Qwen_Qwen2.5-7B-Instruct/all | 5 | 2 | 75.3091 | 75.2727 | -0.0364 |
| gpt_and_med_lm_evaluation/output/experiments/medcalc_bench_decomp_ladder_qwen/E4R/test/openai_compatible/free_text/medcalc_tool_program_solve/Qwen_Qwen2.5-7B-Instruct/all | 5 | 1 | 76.0909 | 76.0727 | -0.0182 |

## Verdict changes by calculator

| calculator | rows |
|---|---|
| Fibrosis-4 (FIB-4) Index for Liver Fibrosis | 54 |
| 嗜中性粒细胞绝对值 | 7 |
| Liver Stiffness Measurement-Spleen Diameter to Platelet Ratio Score (LSPS) Calculator | 5 |

Accuracies are percentages over all rows of a directory and seed; delta pp is new minus old. Full tables: replay_summary.csv and affected_rows.csv.
