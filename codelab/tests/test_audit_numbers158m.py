"""Negative tests of questions/largescale/audit_numbers158m.py: a printed value altered in its last digit (or a
reordered head list) must never come back as a match; the printed value as stored must. Runs only where the 158M
CodeLab results are present (the original machine); skipped elsewhere."""
import sys
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "questions" / "largescale"))
A = pytest.importorskip("audit_numbers158m")
pytestmark = pytest.mark.skipif(A.RESULTS is None or not (A.RESULTS / "largescale" / "m158_retention").exists(),
                                reason="158M CodeLab results not on this machine")

# (paper file, location substring, printed substring, altered substring)
CASES = [
    ("iclr2027", "App D.4 Table 4 (ICLR-14)", "0.505", "0.507"),
    ("iclr2027", "App D.4 Table 4b t-intervals", "+.084(0)[-.030,+.199]", "+.085(0)[-.030,+.199]"),
    ("iclr2027", "App D.4 Table 4b t-intervals", "idrep -.021,", "idrep -.022,"),
    ("iclr2027", "split by name length", "91.7%", "91.6%"),
    ("iclr2027", "split by name length", "n=15,267", "n=15,268"),
    ("iclr2027", "split by name length", "Sec 4.5: 90%", "Sec 4.5: 89%"),
    ("iclr2027", "App E Table 6", "low s2: L17H10 L17H3", "low s2: L17H3 L17H10"),
    ("iclr2027", "Sec 4.4 Fig 7A (ICLR-19)", ".191 ID low", ".193 ID low"),
    ("iclr2027", "App E.3 Table 7 (ICLR-23)", "+.046 [-.055, +.148]", "+.046 [-.055, +.150]"),
    ("iclr2027", "App E.3 attention vs correctness", "AUROC .80-.86", "AUROC .80-.87"),
    ("tinylm", "App poolvar (TL-S6)", "+.225 +- .020", "+.226 +- .020"),
    ("tinylm", "fig:absacc-large (TL-S5)", "halfvar .550 .469 .409", "halfvar .550 .470 .409"),
]


def _row(paper, location, printed):
    t = pd.read_csv(REPO / "papers" / paper / "numbers_realcode158m.csv", dtype=str, keep_default_na=False)
    hits = t[t.location.str.contains(location, regex=False) & t.printed_value.str.contains(printed, regex=False)]
    assert len(hits) >= 1, (paper, location, printed)
    return hits.iloc[0].copy()


@pytest.mark.parametrize("paper,location,printed,altered", CASES)
def test_printed_value_passes_and_altered_value_does_not(paper, location, printed, altered):
    r = _row(paper, location, printed)
    assert A.audit_row(r)[0].startswith("MATCHING EXACTLY"), A.audit_row(r)[0]
    r["printed_value"] = r.printed_value.replace(printed, altered, 1)
    status = A.audit_row(r)[0]
    assert not status.startswith("MATCHING EXACTLY"), status


def test_known_printed_last_digit_is_reported():
    r = _row("iclr2027", "App D.4 Table 4b item bootstrap", "[-.024,-.013]")
    status = A.audit_row(r)[0]
    assert status.startswith("MATCHING WITH ROUNDING (11/12 equal") and "-0.023489" in status, status
    r["printed_value"] = r.printed_value.replace("[-.050,-.039]", "[-.050,-.040]", 1)
    assert A.audit_row(r)[0].startswith("MATCHING WITH ROUNDING (10/12 equal")
