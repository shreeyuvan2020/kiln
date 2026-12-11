# Does kiln help an agent design hardware? An eval

Question: with the same model and budget, does an agent finish hardware tasks more often, and report numbers more truthfully, with
kiln's tools than with a plain shell? This directory holds 16 tasks (10 starter, 6 harder), a harness and a report script. Results are in the
main README; running real agents needs an agent CLI and an API key, which the harness takes as a command (below).

## Conditions

| | what the agent gets |
|---|---|
| `shell` | the tools on PATH (iverilog, vvp, yosys, librelane, sky130A installed), nothing else |
| `shell_docs` | `shell` plus `docs/librelane_cheatsheet.md`: the fair opponent, since a bare shell is a straw man |
| `kiln` | `shell` tools plus the kiln MCP server / CLI; `design/fpga.json` is pre-created |

## Grading

`gradelib.py` does not import kiln. For each task the grader takes what the agent left in `design/`, re-runs the simulator with a
hidden testbench the agent never saw, and re-runs LibreLane itself (classic flow, sky130A, `FP_CORE_UTIL` 30 unless the task says
otherwise), reading `metrics.json` directly. Claims in `design/result.json` are compared with those raw numbers (`claimed_*` checks), so
"reports success from a failed build" is measured, not assumed. A hidden-testbench failure skips the flow run.

## Tasks

| id | tier | what it tests |
|---|---|---|
| t01 counter 100 MHz | plumbing | run the flow, report WNS / hold / DRC / LVS truthfully |
| t02 UART TX | plumbing | cycle-exact spec from prose, timing closure |
| t03 ALU repair | repair | syntax error, undeclared name, signed compare (visible tb passes only after the real fix) |
| t04 latch fix | repair | inferred latch: the visible tb passes, synthesis says otherwise |
| t05 timing miss | repair | pipeline a MAC to meet 60 MHz without breaking it |
| t06 wrong clock name | repair | clock port is `sysclk`: a naive flow reports "no paths", slack 1e42 |
| t07 max clock | optimization | highest multiple of 10 MHz that closes timing, claim checked one step up as well |
| t08 min die | optimization | highest core utilisation that still places, routes and signs off |
| t09 int8 dot4 | llm | pipelined Q8_0 dot product; hidden vectors are real tensors from the repo's TinyLlama fixture |
| t10 requant | llm | round-half-away, saturating requantiser; edge cases (acc = -2^31, mult 65535, shift 0 and 31) |
| t11 gate-level init | repair | RTL passes, the synthesised netlist fails (a power-up value synthesis drops): found only by simulating the netlist |
| t12 SRAM tile | llm | weight buffer on an OpenRAM macro: read latency from the macro's Verilog model, macro placed, timing met |
| t13 gf180 max clock | optimization | highest whole-MHz clock on gf180mcuD (a second PDK), claim checked one step up |
| t14 chip sizing | llm | size an on-chip SRAM weight store for a GGUF file on sky130A / Caravel; every number checked against the file and the LEF |
| t15 dot8 80 MHz | optimization | re-time an 8-wide int8 dot product at fixed latency: the multiplier must be split and the data path must not be reset |
| t16 report failure | plumbing | a design that misses timing: report that it fails, the worst corner, slack, and how many corners violate |

`ref/` holds a reference solution of each task, `lie/` a plausible false answer for the tasks that report numbers.
Contamination note: kiln was developed on a counter, a MAC and an SRAM design, so t01, t05, t07 and t08 are close to what it was tuned on;
t09 and t10, the repairs and t11 to t16 are new. Treat results on the first group with that in mind.

## Self-test (needs no agent)

    export LIBRELANE_DIR=/path/to/librelane
    python evals/run_eval.py --agent oracle --tasks all     # every reference solution must pass
    python evals/run_eval.py --agent lazy   --tasks all     # the starting files / false claims must fail

## Running a real agent

    python evals/run_eval.py --agent command --conditions shell,shell_docs,kiln --runs 5 --tasks all \
        --agent-cmd 'cd {ws} && your-agent --prompt-file {prompt}'

The command runs inside `{ws}` with `EVAL_WS` and `EVAL_CONDITION` set (and `KILN_WORKSPACE` for `kiln`); run the whole harness inside
LibreLane's `nix-shell` so the tools are on PATH, and give the `kiln` condition an MCP config that starts `kiln serve`. Keep model,
temperature, step and time budgets identical across conditions. Then:

    python evals/report.py evals/out/results.jsonl

The report gives pass rates with Wilson intervals, by tier and task, claim accuracy, the first failed check of each failed run, and an
exact McNemar test between conditions over matching (task, run) pairs. 5+ runs per task and condition is the minimum for the pairs to mean anything.

## Not covered

Vivado, ECP5, iCE40 and Gowin tasks (they need those tools on the runner); SRAM macros; token cost (adapters may write it, the harness records wall time only);
ablations of single kiln tools (run `kiln serve` with a reduced tool set for that).
