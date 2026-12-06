"""The eval's static checks: every task is complete and the report statistics are right. The graders themselves run the real flow and
are exercised by `python evals/run_eval.py --agent oracle|lazy` (see evals/README.md), not here."""
import json
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parents[1] / "evals"
sys.path.insert(0, str(EVALS))
import report  # noqa: E402

TASKS = sorted(p for p in (EVALS / "tasks").iterdir() if p.is_dir())


def test_there_are_ten_complete_tasks():
    assert len(TASKS) == 10
    for t in TASKS:
        meta = json.loads((t / "task.json").read_text())
        assert meta["id"] == t.name and meta["tier"] in {"plumbing", "repair", "optimization", "llm"} and meta["top"]
        for f in ("prompt.md", "grade.py"):
            assert (t / f).is_file(), (t.name, f)
        assert list((t / "start" / "design" / "src").glob("*.v")), t.name
        assert list((t / "start" / "design" / "tb").glob("*.v")), t.name
        assert (t / "ref" / "design").is_dir(), t.name                       # the oracle agent needs a reference


def test_mcnemar_and_wilson():
    assert report.mcnemar_exact(0, 0) == 1.0
    assert report.mcnemar_exact(8, 1) == pytest.approx(2 * 10 / 512)         # n=9: P(X<=1) = (1+9)/512, doubled
    assert report.mcnemar_exact(5, 5) == 1.0
    lo, hi = report.wilson(5, 5)
    assert lo == pytest.approx(0.5655, abs=1e-3) and hi == 1.0
    assert report.wilson(0, 0) == (0.0, 0.0)
