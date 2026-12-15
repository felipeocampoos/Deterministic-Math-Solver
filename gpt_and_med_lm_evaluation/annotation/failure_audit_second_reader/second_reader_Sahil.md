<!-- source: https://github.com/felipeocampoos/BODHI-Medcalc-NeurIPS/issues/151#issuecomment-6922150731 (sahilk873, 2026-11-16T16:21:01Z); body verbatim below -->

Second read of `second_reader_queue.csv` (9 rows, 7 distinct cases; `usmle-8066:306` and `pmc-8628097-1:483` each appear under two seeds). Checked against the patient notes in the E4 results files.

**Changes**
- `17:917` s44 (GCS, Qwen2.5-7B): **wrong branch**, not wrong variables. The note says the eyes stayed closed when quietly addressed and opened "only after repeated, louder calling of his name", which is the to-voice grade 3. The program's own comment reads "Eyes opened to verbal command", then assigns 2, the to-pain grade, although the supplied formula gives `3=to voice`. Verbal (unintelligible mumbling, 2) and motor (outward straightening of the limbs, extension, 2) match gold. The finding was read correctly and the points table was applied wrongly; that one item is the whole 6 vs 7 gap.
- `usmle-6356:308` s46 (Centor, Qwen2.5-32B): category stands, but the justification needs correcting. Cough is not mentioned and the program assumes it absent (+1), as gold does. The extra point is exudate/swelling scored present "inferred from erythematous oropharynx"; the note says "erythematous oropharynx with posterior cervical lymphadenopathy" and mentions no exudate or tonsillar swelling. Age, fever (38.2 °C) and nodes (posterior, so 0) match gold. Not underspecified; `uncertain` can be cleared.

**Confirmed, with a flag**
- The 7 cough rows (Centor: `usmle-8066:306` s43/s46, `pmc-4327960-1:310` s45, `usmle-4327:316` s43; FeverPAIN: `usmle-1375:493` s44, `pmc-8628097-1:483` s42/s45): wrong variables or units, agreed. All 7 should carry `formula_underspecified=True`: the Centor and FeverPAIN formula texts do not state the rule for an unmentioned item (the GCS text does), so the model had to choose, and scoring an undocumented cough as 0 is defensible. `uncertain` can be cleared on all 7.

Correction to the 8 Sep count: 7 of the 9 rows are cough rows, not 8; `usmle-6356:308` goes the other way.

Net: 7 wrong variables or units (all 7 cough rows underspecified), 1 wrong variables or units (exudate inferred from erythema), 1 wrong branch.

