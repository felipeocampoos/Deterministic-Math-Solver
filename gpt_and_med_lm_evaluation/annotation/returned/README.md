# Returned manual reviews (as received, unchanged)

| File | What | From | Received |
|---|---|---|---|
| `BODHI_manual_review_Feras.xlsx` | combined workbook: tab 151 (failure audit, 9 rows), 176 (RiskCalcs audit, 30), 167 rater 2 (reference bands, 27) | Feras Fayez | 12 Dec 2026 |
| `band_crossing_merged_Kaan_Feras.xlsx` | correct-but-crossing check: readers A (Angelo) and B (Urvik) merged by Kaan, X1 adjudicated by Feras ("Feras review" tab) | Kaan / Feras | 12 Dec 2026 |
| `band_crossing_key.csv` | model, arm and case-seed rows behind each blinded item (the `key` tab of the unblinding sheet; never shown to readers) | ours | 2 Dec 2026 |
| `247_Angelo.md`, `247_Tjasa.md` | verbatim #247 comments (band template), source URL and timestamp in the first line | Consalvo000, zaletelt | 18 Nov, 11 Dec 2026 |

Feras's workbook is an earlier build of `../BODHI_manual_review.xlsx` (no "176 Cross-check" tab, 16 columns on 176).
Angelo's resent band-crossing file was blank (identical to the template) and is not kept; his answers are in the merged
sheet. Tables and agreement: `analysis/clinician_reviews.py`; write-up: `task/CLINICIAN_REVIEWS.md`.
