"""Captions are held to 50 words; what does not fit goes in a note under the table."""
import sys
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR / 'analysis'))
import build_supplement_tables as bst  # noqa: E402


def test_caption_words_counts_like_a_reader():
    assert bst.caption_words('Accuracy (\\%), five seeds, with $\\pm5\\%$ tolerance; see Table~\\ref{tab:s5-paired}.') == 9
    assert bst.caption_words('\\texttt{paper\\_paired\\_stats.csv} and 1{,}100 cases') == 4


def test_table_rejects_a_caption_over_the_limit():
    long = ' '.join(['word'] * (bst.MAX_CAPTION_WORDS + 1))
    with pytest.raises(ValueError, match='caption has 51 words'):
        bst.table(long, 'tab:x', ['a'], [['1']], 'l')


def test_note_is_set_under_the_table_and_outside_the_caption():
    t = bst.table(('Short caption.', 'The longer detail.'), 'tab:x', ['a'], [['1']], 'l')
    assert '\\caption{Short caption.}' in t and '\\emph{Note.} The longer detail.' in t
    assert t.index('\\label{tab:x}') < t.index('\\emph{Note.}') < t.index('\\end{table}')
    assert bst.captions_in(t) == [('tab:x', 'Short caption.')]


def test_every_caption_in_the_committed_supplement_is_within_the_limit():
    supp = MODULE_DIR / 'output/experiments/supplement_tables.tex'
    if not supp.exists():
        pytest.skip('supplement not in this checkout')
    caps = bst.captions_in(supp.read_text())
    assert len(caps) >= 30
    assert [(lab, bst.caption_words(c)) for lab, c in caps if bst.caption_words(c) > bst.MAX_CAPTION_WORDS] == []
