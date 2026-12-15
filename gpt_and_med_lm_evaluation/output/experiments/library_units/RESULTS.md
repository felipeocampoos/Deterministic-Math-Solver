# Library unit handling (#249): what the fix changes

No model calls. `analysis/library_unit_replay.py` runs the current library on the gold variables of
both splits and on the extractions stored in the committed Extract-Solve (A5) rows.

Validation of the replay: with the library as it was before this change, the replay reproduces the
committed answer on 11,000 of 11,000 covered A5 rows (five families, five seeds) and gives 440 of 440
on the test set and 436 of 440 on Test-B.

## Gold variables

| Split | Covered cases | Correct before | Correct after |
|---|---|---|---|
| Test set | 440 | 440 | 440 |
| Test-B | 440 | 436 | 439 |

The case still wrong on Test-B is `usmle-286:6205` (Anion Gap, electrolytes given in mEq/dL). The
library returns 11; the benchmark's gold answer is 110, from a dL to L conversion of what looks like a
labelling error in the source. Left as it is and listed as a benchmark label question.

## Committed Extract-Solve extractions, test set

The model's own extraction sometimes writes a unit the library did not know (`pounds`, `gm/L`,
`umol/L`). Before the fix those values were read on the wrong scale.

| Family | Covered rows | Rows whose answer changes | Wrong to right | Right to wrong | Now abstains | Covered rows, committed | Covered rows, re-scored | Full set, committed | Full set, re-scored |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 2,200 | 10 | 10 | 0 | 0 | 97.09 | 97.55 | 38.84 | 39.02 |
| Qwen2.5-32B-AWQ | 2,200 | 10 | 10 | 0 | 0 | 97.50 | 97.95 | 39.00 | 39.18 |
| Mistral-7B-v0.3 | 2,200 | 10 | 10 | 0 | 0 | 87.23 | 87.68 | 34.89 | 35.07 |
| Phi-3.5-mini | 2,200 | 5 | 5 | 0 | 0 | 87.59 | 87.82 | 35.04 | 35.13 |
| gpt-oss-120b | 2,200 | 0 | 0 | 0 | 0 | 97.23 | 97.23 | 38.89 | 38.89 |

Accuracy in percent. The full set is all 1,100 cases over five seeds (5,500 rows); the uncovered rows do not go through the
library and keep their committed score.

Each changed row is one case repeated over five seeds (two cases for the first three families, one
for Phi-3.5). The committed A5 result files are not rewritten; the paper's Extract-Solve numbers are
the committed ones and understate the arm by these rows.

## Router on Test-B

`router_testb/*.csv` are regenerated with the fixed library. The agree and disagree tiers do not
change (`router_testb_replication.csv` is identical). The library tier and the points that include it
move: C1 at 7B from 94.97 to 95.37 on answered rows, at 32B from 97.29 to 97.62.

## What changed in the code

- New unit spellings: weight in g, gm, gram(s), pound(s), kgs, kilogram(s), oz; creatinine in mg/L,
  umol/L, micromol/L, mmol/L; albumin in gm/dL and gm/L; height in centimeter(s), meter(s), metre(s),
  inch, ft, feet.
- A unit the map does not know now raises `ValueError`, so Extract-Solve abstains instead of
  computing on the wrong scale. A variable with no unit is read as canonical, as before.
- Not changed: electrolytes are read without units (the Anion Gap case above).
