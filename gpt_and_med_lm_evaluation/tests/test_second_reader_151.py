"""The #151 second-reader agreement in Table S15b is read from the committed second read, not typed in."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import build_supplement_tables as bst  # noqa: E402


def test_second_reader_agreement_from_file():
    assert bst.second_reader_agreement() == (8, 9)
