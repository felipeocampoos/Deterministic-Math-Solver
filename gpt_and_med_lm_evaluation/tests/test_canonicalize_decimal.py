"""canonicalize_decimal must not raise on integers wider than the decimal context (a Coder run on
CMedCalc-Bench wrote 1E+50 and the whole seed crashed before any row was saved)."""
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_medcalc_bench_free_text import canonicalize_decimal  # noqa: E402


def test_ordinary_values_unchanged():
    assert canonicalize_decimal(Decimal("12.50")) == "12.5"
    assert canonicalize_decimal(Decimal("3.000")) == "3"
    assert canonicalize_decimal(Decimal("0")) == "0"


def test_huge_integer_does_not_raise():
    out = canonicalize_decimal(Decimal("1E+50"))
    assert out == "1" + "0" * 50
    assert canonicalize_decimal(Decimal("-2.5E+40")) == "-25" + "0" * 39
