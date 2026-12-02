from vivado_llm import parse

UTIL = """
+-----------------+------+-------+------------+-----------+-------+
|    Site Type    | Used | Fixed | Prohibited | Available | Util% |
+-----------------+------+-------+------------+-----------+-------+
| Slice LUTs*     | 1234 |     0 |          0 |     20800 |  5.93 |
| Bonded IOB      |   10 |    10 |          0 |       210 | <0.01 |
+-----------------+------+-------+------------+-----------+-------+

+----------+------+---------------------+
| Ref Name | Used | Functional Category |
+----------+------+---------------------+
| FDRE     |    8 |        Flop & Latch |
+----------+------+---------------------+
"""


def test_utilization_ignores_primitive_table_and_strips_markers():
    u = parse.parse_utilization(UTIL)
    assert u["Slice LUTs"] == {"used": 1234, "available": 20800, "util_pct": 5.93}
    assert u["Bonded IOB"]["util_pct"] == 0.01
    assert "FDRE" not in u


def test_timing_failing_vs_met():
    hdr = "    WNS(ns)      TNS(ns)  TNS Failing Endpoints  TNS Total Endpoints  \n    -------      -------  ---------------------  -------------------  \n"
    bad = parse.parse_timing_summary(hdr + "     -1.234       -9.870                      7                   17  \n\nTiming constraints are not met.\n")
    assert bad["wns_ns"] == -1.234 and bad["tns_failing_endpoints"] == 7 and bad["timing_met"] is False
    ok = parse.parse_timing_summary(hdr + "      0.500        0.000                      0                   17  \n\nAll user specified timing constraints are met.\n")
    assert ok["wns_ns"] == 0.5 and ok["timing_met"] is True


def test_no_clock_is_flagged_not_reported_as_met():
    r = parse.parse_timing_summary("There are no user specified timing constraints.\n")
    assert r["timing_met"] is None and "create_clock" in r["warning"]


def test_messages_location_dedup_and_counts():
    log = (
        "ERROR: [VRFC 10-2989] 'x' is not declared [/p/src/a.v:7]\n"
        "ERROR: [VRFC 10-2989] 'x' is not declared [/p/src/a.v:7]\n"
        "WARNING: [Synth 8-1] w1\nWARNING: [Synth 8-1] w2\nCRITICAL WARNING: [Vivado 12-1] cw\n"
        "INFO: [x] ignored\n@@FATAL boom\n"
    )
    m = parse.parse_messages(log)
    assert m["errors"] == [{"id": "VRFC 10-2989", "message": "'x' is not declared", "file": "/p/src/a.v", "line": 7}]
    assert m["counts"] == {"errors": 1, "critical_warnings": 1, "warnings": 2}
    assert m["warning_ids"] == {"Synth 8-1": 2} and m["fatal"] == "boom"


def test_sim_verdict_fail_beats_pass_and_only_last_xsim_section_counts():
    text = "ERROR: from compile\n@@STEP xsim\nPASS: a\nFAIL: b\n"
    assert parse.parse_sim(text, r"\bPASS\b", r"\bFAIL\b")["verdict"] == "fail"
    assert parse.parse_sim("@@STEP xsim\nnothing\n", r"\bPASS\b", r"\bFAIL\b")["verdict"] == "no_verdict"
    assert parse.parse_sim("FAIL: earlier\n@@STEP xsim\nPASS\n", r"\bPASS\b", r"\bFAIL\b")["verdict"] == "pass"
