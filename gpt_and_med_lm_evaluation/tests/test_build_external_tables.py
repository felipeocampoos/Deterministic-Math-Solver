"""The five supplement tables once typed by hand are built from CSVs and equal the journal's text (#180).

The fixture holds the table bodies as they stand in the journal draft (`journal/supplement_tables.tex`).
A table whose source CSV is not on the branch (the MIMIC-IV ones until their PRs merge) is skipped, not failed."""
import json
import sys
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL / 'analysis'))
import build_external_tables as bet  # noqa: E402

EXP = EVAL / 'output' / 'experiments'
JOURNAL = json.loads((EVAL / 'tests' / 'fixtures' / 'journal_external_table_bodies.json').read_text())


def _body(tex):
    lines = tex.splitlines()
    return lines[lines.index('\\midrule') + 1:lines.index('\\bottomrule')]


@pytest.mark.parametrize('label', list(bet.TABLES))
def test_table_body_equals_the_journal(label):
    built, skipped = bet.build_tables(EXP)
    if label in skipped:
        pytest.skip(f'source not on this branch: {skipped[label]}')
    assert _body(built[label]) == JOURNAL[label]


def test_every_table_has_nine_checkpoints_and_a_caption():
    assert set(bet.CAPTIONS) == set(bet.TABLES) == set(JOURNAL)
    assert all(len(rows) == 9 for rows in JOURNAL.values())


def test_missing_source_is_skipped_not_raised(tmp_path):
    built, skipped = bet.build_tables(tmp_path)
    assert built == {} and set(skipped) == set(bet.TABLES)


def test_captions_are_within_fifty_words():
    for label, cap in bet.CAPTIONS.items():
        text = cap[0] if isinstance(cap, tuple) else cap
        assert bet.caption_words(text) <= bet.MAX_CAPTION_WORDS, label


def test_a_long_caption_is_rejected():
    with pytest.raises(ValueError, match='caption has 51 words'):
        bet._wrap([], ' '.join(['word'] * 51), 'tab:x', False)


def _span_columns(header_line):
    """Columns covered by each cell of a LaTeX header row, multicolumn spans counted by their width."""
    import re
    cells = [c.strip() for c in header_line.rstrip().rstrip('\\').rstrip().split('&')]
    widths = []
    for c in cells:
        m = re.search(r'\\multicolumn\{(\d+)\}', c)
        widths.append(int(m.group(1)) if m else 1)
    return cells, widths


def test_testb_header_spans_line_up_with_the_body_columns():
    built, skipped = bet.build_tables(EXP)
    if 'tab:s-testb' in skipped:
        pytest.skip('Test-B source not on this branch')
    lines = built['tab:s-testb'].splitlines()
    top = lines[lines.index('\\toprule') + 1]
    cells, widths = _span_columns(top)
    assert sum(widths) == 8
    # Test-B spans Open-book, Program, Gap, CI (columns 2 to 5); the test set spans 6 to 7; the Blind gap,
    # measured on Test-B, is column 8 with its own Test-B header.
    assert widths == [1, 4, 2, 1]
    assert 'Test-B' in cells[1] and 'MedCalc-Bench test' in cells[2] and 'Test-B' in cells[3]
    assert '\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}' in lines


def test_external_split_note_explains_output_type_and_meld_na():
    cap = bet.CAPTIONS['tab:s-external-split']
    assert isinstance(cap, tuple) and len(cap) == 2
    assert bet.caption_words(cap[0]) <= bet.MAX_CAPTION_WORDS
    tex = bet._wrap([], cap, 'tab:s-external-split', False)
    assert '\\emph{Note.}' in tex
    assert 'output\\_type' in tex
    assert 'MELD-Na' in tex
