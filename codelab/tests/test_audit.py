"""codelab.audit: the matcher, last-digit tolerance and a negative test (an altered value must fail)."""
from types import SimpleNamespace

import pandas as pd

from codelab import audit


def test_matches_rounding_and_percent():
    assert audit.matches(".781", [(0.78149, None, False)]) == []
    assert audit.matches("78.1%", [(0.78149, None, False)]) == []
    assert audit.matches("[-.023, -.013]", [(-0.0234888, None, False), (-0.0131, None, False)]) == []


def test_matches_negative():
    assert audit.matches("[-.024, -.013]", [(-0.0234888, None, False), (-0.0131, None, False)]) != []
    assert audit.matches(".782", [(0.78149, None, False)]) != []


def _row(tmp_path, monkeypatch, printed, value, rule="R0"):
    run = tmp_path / "q" / "2026-12-14_000000_summary"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text('{"status": "done"}')
    pd.DataFrame({"arm": ["a"], "acc": [value]}).to_csv(run / "t.csv", index=False)
    monkeypatch.setattr(audit.profile, "load", lambda: {"results": str(tmp_path), "store": str(tmp_path)})
    r = SimpleNamespace(question="q", csv="t.csv", selector="arm == 'a'", column="acc",
                        aggregation="first", printed=printed, rule=rule)
    return audit.audit_row(r)[0]


def test_row_statuses(tmp_path, monkeypatch):
    assert _row(tmp_path, monkeypatch, ".781", 0.7814) == "MATCHING EXACTLY"


def test_row_last_digit(tmp_path, monkeypatch):
    assert _row(tmp_path, monkeypatch, ".782", 0.7814) == "MATCHING WITH ROUNDING"


def test_row_mismatch(tmp_path, monkeypatch):
    assert _row(tmp_path, monkeypatch, ".800", 0.7814).startswith("MISMATCH")


def test_row_r2(tmp_path, monkeypatch):
    assert _row(tmp_path, monkeypatch, ".80", 0.7814, rule="R2").startswith("WITHIN TOLERANCE R2")


def test_row_not_run(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.profile, "load", lambda: {"results": str(tmp_path), "store": str(tmp_path)})
    r = SimpleNamespace(question="none", csv="t.csv", selector="", column="acc", aggregation="first",
                        printed=".5", rule="R0")
    assert audit.audit_row(r)[0].startswith("NOT RUN")


def test_matcher_forms_found_in_the_iclr_tinypy_audit():
    """The 6 MISMATCH rows of the 15 Dec audit were matcher forms, not numbers."""
    import pandas as pd
    from codelab import audit
    assert audit.numbers("2%-100%") == [(2.0, 0, True), (100.0, 0, True)]          # a range
    assert audit.matches("2%-100%", [(0.02, None, False), (1.0, None, False)]) == []
    assert audit.heads_match("L9H12,L9H13,L9H14/15", ["L9H12 L9H13 L9H14", "L9H12 L9H13 L9H15"])
    assert not audit.heads_match("L9H12,L9H13,L9H15", ["L9H12 L9H13 L9H14"])
    assert not audit.heads_match("L9H12,L9H13", ["L9H12 L9H13 L9H14"])               # unprinted head
    op = audit.inequality(">0.80")
    assert audit.inequality_holds(*op, [(0.829, None, False), (0.95, None, False)])
    assert not audit.inequality_holds(*op, [(0.79, None, False), (0.95, None, False)])
    assert not audit.inequality_holds(*audit.inequality("<0.001"), [(0.0168, None, False)])
    counts = audit.values_of(pd.DataFrame(dict(x=[.1, .2, .3, -.1, -.2, -.5])), "x",
                             "count > 0 and count < 0")
    assert audit.matches("3 / 3", counts) == []


def test_tolerance_of_counts_per_1000(tmp_path, monkeypatch):
    assert _row(tmp_path, monkeypatch, "422", 432, rule="R2 per 1000").startswith("WITHIN TOLERANCE R2")
    assert _row(tmp_path, monkeypatch, "422", 460, rule="R2 per 1000").startswith("MISMATCH")
    assert _row(tmp_path, monkeypatch, "422", 432, rule="R0").startswith("MISMATCH")
