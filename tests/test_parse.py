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
        'ERROR: [XSIM 43-4099] "/p/src/top.v" Line 1. Module top doesn\'t have a timescale.\n'
    )
    m = parse.parse_messages(log)
    assert m["errors"] == [
        {"id": "VRFC 10-2989", "message": "'x' is not declared", "file": "/p/src/a.v", "line": 7},
        {"id": "XSIM 43-4099", "message": "Module top doesn't have a timescale.", "file": "/p/src/top.v", "line": 1},
    ]
    assert m["counts"] == {"errors": 2, "critical_warnings": 1, "warnings": 2}
    assert m["warning_ids"] == {"Synth 8-1": 2} and m["fatal"] == "boom"


def test_sim_verdict_fail_beats_pass_and_only_last_xsim_section_counts():
    text = "ERROR: from compile\n@@STEP xsim\nPASS: a\nFAIL: b\n"
    assert parse.parse_sim(text, r"\bPASS\b", r"\bFAIL\b")["verdict"] == "fail"
    assert parse.parse_sim("@@STEP xsim\nnothing\n", r"\bPASS\b", r"\bFAIL\b")["verdict"] == "no_verdict"
    assert parse.parse_sim("FAIL: earlier\n@@STEP xsim\nPASS\n", r"\bPASS\b", r"\bFAIL\b")["verdict"] == "pass"


def test_route_status_fully_routed_report_has_no_unrouted_line():
    # Vivado 2025.2 report_route_status of a fully routed design
    ok = """       # of routable nets..................... :           9 :
           # of fully routed nets............. :           9 :
       # of nets with routing errors.......... :           0 :
"""
    assert parse.parse_route_status(ok)["unrouted_nets"] == 0
    bad = ok.replace("fully routed nets............. :           9", "fully routed nets............. :           7")
    assert parse.parse_route_status(bad)["unrouted_nets"] == 2


# Vivado 2025.2 report_timing excerpt: one violated setup path, one unconstrained input-port path
PATHS = """Timing Report

Slack (VIOLATED) :        -3.183ns  (required time - arrival time)
  Source:                 amem_reg_2/CLKARDCLK
                            (rising edge-triggered cell RAMB36E2 clocked by clk  {rise@0.000ns fall@2.000ns period=4.000ns})
  Destination:            s1_part_reg[2][19]/D
                            (rising edge-triggered cell FDRE clocked by clk  {rise@0.000ns fall@2.000ns period=4.000ns})
  Path Group:             clk
  Path Type:              Setup (Max at Slow Process Corner)
  Requirement:            4.000ns  (clk rise@4.000ns - clk rise@0.000ns)
  Data Path Delay:        7.114ns  (logic 3.627ns (50.984%)  route 3.487ns (49.016%))
  Logic Levels:           23  (CARRY8=10 LUT2=7 LUT4=1 LUT6=5)
  Clock Path Skew:        -0.077ns (DCD - SCD + CPR)

Slack:                    inf
  Source:                 rst
                            (input port)
  Destination:            count_reg[0]/R
                            (rising edge-triggered cell FDRE clocked by clk  {rise@0.000ns fall@5.000ns period=10.000ns})
  Path Group:             (none)
  Path Type:              Setup (Max at Slow Process Corner)
  Data Path Delay:        0.973ns  (logic 0.000ns (0.000%)  route 0.973ns (100.000%))
  Logic Levels:           0
"""


def test_timing_paths_summary():
    bad, free = parse.parse_timing_paths(PATHS)
    assert bad["slack_ns"] == -3.183 and bad["met"] is False
    assert (bad["source"], bad["source_type"]) == ("amem_reg_2/CLKARDCLK", "RAMB36E2")
    assert (bad["destination"], bad["destination_type"]) == ("s1_part_reg[2][19]/D", "FDRE")
    assert bad["logic_levels"] == 23 and bad["logic_level_cells"]["CARRY8"] == 10
    assert (bad["data_path_delay_ns"], bad["logic_ns"], bad["route_ns"]) == (7.114, 3.627, 3.487)
    assert free["unconstrained"] and free["slack_ns"] is None and free["source_type"] == "input port"
    assert parse.parse_timing_paths("No timing paths found.") == []
