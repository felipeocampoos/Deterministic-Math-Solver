# CMedCalc-Bench numeric subset

783 cases (387 decimal over 32 equation calculators, 396 integer over 20 scores) built by
`adapters/cmedcalc_adapter.py` from github.com/Zhihong-Zhu/CMedCalc-Bench at commit
`3212ff1d3606012581129aa79760ef90574ea605` (`data/equation.json`, `data/score.json`). Counts and drops
are in `report.json`; the mapping rule and source are in `provenance.json`.

**Terms.** Research evaluation only. The source repository has no licence file; its README (Ethics &
Disclaimer) restricts the data to research evaluation and describes it as curated from publicly
available case materials and anonymised clinician-authored vignettes, without PHI. On 1 Nov 2026
(#220) the project owner decided to keep this subset in the repository under that statement without
contacting the authors. Any other use (commercial use, model training, redistribution outside this
repository) needs the authors' permission.

**Cite.** If you use these cases, cite the source:

```bibtex
@inproceedings{zhang2025cmedcalc,
  title     = {{CMedCalc-Bench}: A Fine-Grained Benchmark for {Chinese} Medical Calculations in {LLM}},
  author    = {Zhang, Yunyan and Zhu, Zhihong and Wu, Xian},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  pages     = {25661--25670},
  year      = {2025},
  doi       = {10.18653/v1/2025.emnlp-main.1302}
}
```
