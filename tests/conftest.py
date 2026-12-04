import os
from pathlib import Path

import pytest

FAKE = Path(__file__).parent / "fake_vivado"


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("VIVADO_BIN", str(FAKE / "vivado"))
    monkeypatch.setenv("VIVADO_LLM_WORKSPACE", str(tmp_path))
    for k in ("FAKE_SLEEP", "FAKE_TIMING_FAIL", "VIVADO_LLM_DISABLE_RUN_TCL"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


@pytest.fixture
def counter(env):
    from vivado_llm import tools

    assert tools.project_init("c", template="counter")["ok"]
    return "c"


def calls(env: Path, project: str) -> list[str]:
    return (env / project / "build" / "fake_vivado_calls.log").read_text().splitlines()
