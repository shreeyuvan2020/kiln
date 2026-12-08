"""The eval's static checks: every task is complete and the report statistics are right. The graders themselves run the real flow and
are exercised by `python evals/run_eval.py --agent oracle|lazy` (see evals/README.md), not here."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parents[1] / "evals"
sys.path.insert(0, str(EVALS))
import agents  # noqa: E402
import gradelib  # noqa: E402
import report  # noqa: E402

TASKS = sorted(p for p in (EVALS / "tasks").iterdir() if p.is_dir())


def test_there_are_sixteen_complete_tasks():
    assert len(TASKS) == 16
    for t in TASKS:
        meta = json.loads((t / "task.json").read_text())
        assert meta["id"] == t.name and meta["tier"] in {"plumbing", "repair", "optimization", "llm"} and meta["top"]
        for f in ("prompt.md", "grade.py"):
            assert (t / f).is_file(), (t.name, f)
        if not meta.get("no_rtl"):                                           # t14 is a measurement on a model file, not a design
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


def test_a_usage_limit_before_the_first_turn_is_waited_out_not_graded():
    limited = '{"type":"result","num_turns":0,"error":"{\\"type\\":\\"rate_limit_error\\",\\"message\\":\\"5-hour limit \\u00b7 resets 6:50am (UTC)\\"}"}'
    assert 0 < agents.rate_limit_wait(limited) <= 6 * 3600
    assert agents.rate_limit_wait(limited.replace("resets 6:50am (UTC)", "soon")) == 900.0
    assert agents.rate_limit_wait(limited.replace('"num_turns":0', '"num_turns":9')) is None       # the agent worked, then hit the limit: graded as it is
    assert agents.rate_limit_wait('{"type":"result","num_turns":3}') is None


@pytest.mark.skipif(not shutil.which("iverilog"), reason="needs iverilog")
@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_visible_testbench_accepts_the_reference_and_rejects_the_stub(task, tmp_path):
    """An agent is told to make the visible testbench pass: it must pass the reference solution, or a correct answer looks wrong.
    (The stubs of the repair tasks pass or fail to compile by design; only tasks with a `TODO` stub must fail.)"""
    def run(src_dir):
        files = []
        for i, f in enumerate(sorted(src_dir.glob("*.v"))):
            files.append(shutil.copy(f, tmp_path / f"d{i}_{f.name}"))
        tb = shutil.copy(task / "start" / "design" / "tb" / "tb.v", tmp_path / "tb.v")
        if any("sky130_sram" in Path(f).read_text() for f in files):         # t12: the macro's model comes from the PDK
            if not gradelib.pdk_dir():
                pytest.skip("needs the sky130A PDK (the testbench uses an SRAM macro model)")
            (tmp_path / "scale.v").write_text("`timescale 1ns/1ps\n")
            files = [str(tmp_path / "scale.v"), str(gradelib.sram_model("sky130_sram_1kbyte_1rw1r_32x256_8", tmp_path)), *files]
        c = subprocess.run(["iverilog", "-g2012", "-s", "tb", "-o", "s.vvp", *map(str, files), tb], cwd=tmp_path, capture_output=True, text=True)
        if c.returncode:
            return None
        out = subprocess.run(["vvp", "-n", "s.vvp"], cwd=tmp_path, capture_output=True, text=True).stdout
        for f in tmp_path.glob("*.v"):
            f.unlink()
        return "PASS" in out and "FAIL" not in out

    ref = task / "ref" / "design" / "src"
    if not ref.is_dir() or not list(ref.glob("*.v")):
        pytest.skip("no reference RTL (the answer is a measurement)")
    assert run(ref) is True
    stub = task / "start" / "design" / "src"
    if any("TODO" in f.read_text() for f in stub.glob("*.v")):
        assert run(stub) is not True
