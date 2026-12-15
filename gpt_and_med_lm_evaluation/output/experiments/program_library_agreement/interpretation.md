# Program-vs-library output agreement on covered cases

Each stored Program-Solve program was re-executed with its own embedded case-specific literals. The validated library was separately run on gold `relevant_entities`. Because the sandboxed programs do not accept an input bag, this is not a same-input semantic equivalence test: it includes literal transcription as well as formula execution.

The five confusion categories compare benchmark correctness verdicts. Output agreement is a separate check within the coarser answer's displayed rounding precision (canonical exact match for nonnumeric outputs). The validated library is correct on every row; consequently `agree-wrong` and `disagree-program-correct` are zero.

- **qwen:** Program-Solve 84.23% correct; library 100.00%; 82.77% output agreement. 32 passing rows (1.73% of Program-Solve passes; case-clustered 95% CI 0.61–3.06%) were numerically different.
- **qwen32b:** Program-Solve 98.64% correct; library 100.00%; 97.95% output agreement. 15 passing rows (0.69% of Program-Solve passes; case-clustered 95% CI 0.00–1.61%) were numerically different.
- **mistral:** Program-Solve 41.23% correct; library 100.00%; 38.91% output agreement. 51 passing rows (5.62% of Program-Solve passes; case-clustered 95% CI 2.85–8.84%) were numerically different.
- **phi35:** Program-Solve 69.18% correct; library 100.00%; 68.05% output agreement. 25 passing rows (1.64% of Program-Solve passes; case-clustered 95% CI 0.40–3.14%) were numerically different.

## Clinical-validity interpretation

Final-answer accuracy alone is insufficient evidence of correct clinical reasoning. Across checkpoints, 123/6452 passing rows (1.91%; case-clustered 95% CI 1.14–2.80%) were numerically different from the library. They represent 26 unique cases across 7 calculators; 79 (64.2%) differ by under 1% (median 0.526%, maximum 4.333%). These are candidates for semantic review, not demonstrated wrong-reason cases. The current sandbox exposes only a final value, so intermediate-behaviour comparison is deferred; establishing logic divergence requires counterfactual parameterized execution or blinded source annotation.
