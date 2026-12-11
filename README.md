# kiln

Lets an LLM agent design hardware through **MCP** or a plain **CLI**: FPGAs with **AMD Vivado** or the open-source
yosys + nextpnr flows (**Lattice ECP5**, **iCE40**, **Gowin**), and ASICs (RTL to GDSII on sky130A or gf180mcuD) with
[LibreLane](https://librelane.readthedocs.io). 19 tools, plus 3 optional ones for building hardware around a GGUF model.

The agent never writes Tcl or parses 50 KB logs. It writes RTL, calls `simulate` / `build`, and gets back small JSON:
errors (file and line), utilization, timing (WNS, `timing_met`), power, artifacts.

## Install

    uv venv && uv pip install -e .             # Python >= 3.10
    uv pip install -e '.[models]'              # optional: the GGUF / test-vector tools

The distribution is `kiln-eda` (`kiln` is taken on PyPI); the command and the Python package are `kiln`.
The old `VIVIENDO_WORKSPACE` / `VIVIENDO_DISABLE_RUN_TCL` variables still work as fallbacks for the `KILN_` ones.
`kiln serve --vivado-only` (or no `models` extra) leaves out the GGUF tools.

Each toolchain's programs are installed separately:

- **Vivado** (free WebPACK works for small devices): found via `VIVADO_BIN`, then `PATH`, then `/tools/Xilinx`,
  `/opt/Xilinx`, `~/Xilinx`; the newest version wins. On Linux xsim needs `libc6-dev`; if xelab fails with
  `cannot find crt1.o`, start the server with `LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`.
- **Open-source FPGA flows** (`environment_info(toolchain=...)` reports what is missing):

      apt install yosys nextpnr-ecp5 fpga-trellis openfpgaloader iverilog         # ecp5
      apt install yosys nextpnr-ice40 fpga-icestorm openfpgaloader iverilog       # ice40
      apt install yosys nextpnr-gowin openfpgaloader iverilog; pip install apycula==0.8.2   # gowin

  or the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build). `gowin_pack` (Apicula) must match
  nextpnr-gowin: Debian's 0.7 needs `apycula==0.8.2`.
- **ASIC**: see below.

## Use with an agent (MCP)

    {
      "mcpServers": {
        "kiln": {
          "command": "/path/to/kiln/.venv/bin/kiln",
          "args": ["serve"],
          "env": {"VIVADO_BIN": "/tools/Xilinx/Vivado/2024.2/bin", "KILN_WORKSPACE": "/path/to/workspace"}
        }
      }
    }

All projects live under `KILN_WORKSPACE` (default: the current directory); file tools cannot leave it.
CLI: `kiln tools`, `kiln call <tool> '<json args>'`, e.g. `kiln call build '{"project": "demo", "until": "impl"}'`.

## Toolchains

Set `"toolchain"` in `fpga.json` (or `project_init(..., toolchain="ice40")`).

| `toolchain` | Devices | `part` example | Constraints | Output | Tools |
|---|---|---|---|---|---|
| `vivado` (default) | AMD/Xilinx: 7 series, UltraScale(+), Zynq, Versal | `xck26-sfvc784-2LV-c` (`list_parts`) | `.xdc` | `.bit` | Vivado, xsim |
| `ecp5` | Lattice ECP5 | `25k-CABGA256-6` | `.lpf` | `.bit` | yosys, nextpnr-ecp5, ecppack |
| `ice40` | Lattice iCE40 | `up5k-sg48` | `.pcf` | `.bin` | yosys, nextpnr-ice40, icepack |
| `gowin` | Gowin GW1N / GW2A | `GW1N-9C:GW1NR-LV9QN88PC6/I5` | `.cst` | `.fs` | yosys, nextpnr-gowin, gowin_pack |
| `asic` | SkyWater sky130A; GlobalFoundries gf180mcuD (5 V, 5 metal layers, as on wafer.space) | `sky130A` or `gf180mcuD` (the PDK) | `.sdc` (optional) | GDSII | LibreLane |

Not supported: Quartus, Microchip, Efinix, Lattice Nexus. A new nextpnr family is a table row in `src/kiln/oss.py`.

`vivado` vs the open-source FPGA flows:

| | `vivado` | `ecp5` / `ice40` / `gowin` |
|---|---|---|
| Sources | Verilog, SystemVerilog, VHDL | Verilog, SystemVerilog |
| Clock | `create_clock` in the `.xdc` | `FREQUENCY` in the `.lpf` (ecp5), else `clock_mhz` in `fpga.json` |
| `build` results | utilization, WNS / `timing_met`, power | cell counts, resources, per-clock fmax and slack, `timing_met` (no power) |
| `get_report` | all kinds | `utilization`, `timing_summary`, `timing_paths` |
| `check_syntax`, `simulate` | xvlog, xsim (`run_for` works) | Icarus Verilog (the testbench ends with `$finish`) |
| `program_device` | Vivado hardware manager | openFPGALoader (`board` or `cable`, `flash`) |
| `run_tcl` | yes | no |

Verified with the real tools in this repo's tests: ECP5 (Icepi Zero blinky), iCE40 `up5k-sg48` and Gowin Tang Nano 9K
(counters). Pins left out of the constraints are placed by nextpnr (fine for experiments, not for a board).
`program_device` is untested on real hardware. Debian's openFPGALoader 0.13 does not know `icepi-zero`: use a newer
one or `cable="ft231X"`.

### ASIC: LibreLane on sky130A and gf180mcuD

Runs LibreLane's classic flow (lint, Yosys, place, CTS, route, STA on 9 corners, Magic / KLayout DRC, Netgen LVS,
antenna check). Install LibreLane with [Nix](https://librelane.readthedocs.io/en/stable/installation/nix_installation/),
clone `https://github.com/librelane/librelane`, and start the server with `LIBRELANE_DIR=/path/to/clone`: every command
then runs in its `nix-shell`, which also provides the `iverilog` for `check_syntax` / `simulate`. Alternatively start
the server from a shell where `librelane` is on `PATH`. The first build with a PDK downloads it (to `~/.ciel`; sky130A about 2 GB, gf180mcuD about 4 GB).

- `clock_mhz` sets the clock (the port must be named `clk`, or set `CLOCK_PORT`). Any other LibreLane variable goes in
  the `asic` object of `fpga.json`, e.g. `{"FP_CORE_UTIL": 30}` (numbers, booleans, plain words, lists of those;
  variables that `top`, `sources`, `defines`, `generics` or `clock_mhz` set are refused). A `constraints/*.sdc` replaces
  the generated constraints.
- `build(until=...)`: `rtl` = lint, `synth` = Yosys, `impl` = place, route, timing, `bitstream` = the whole flow;
  signed-off GDSII lands in `build/librelane/runs/run/final/` (`gds`, `lef`, `def`, `spice`, netlists, `render/*.png`).
- `results`: `area`, `timing` (`wns_ns` worst setup slack and `whs_ns` worst hold slack over all corners, positive is
  met; per-corner rows; `timing_met`), `power`, and `signoff` (DRC, LVS, antenna, slew / cap / fanout, Passed / Failed).
  Timing violations are not build errors. If detailed placement fails on a tiny design, lower `FP_CORE_UTIL`.
- `get_report`: `utilization`, `timing_summary`, `timing_paths`, `power`, `drc`, `lvs`, `antenna`, and `violations`: what is
  wrong with DRC / LVS / antenna in detail (Magic rules with counts and locations, worst antenna nets, LVS differences,
  routing DRC) with hints such as which variable to change. `{"clean": true}` when nothing is.
- `sweep(variable, values)` runs the flow once per value of `clock_mhz` or any LibreLane variable (`FP_CORE_UTIL`, ...)
  and returns each point with timing, area and power and the best one: the highest `clock_mhz` that met timing, or the
  smallest die that did. Up to 8 points, one after another in `build/sweep/<i>/`; a point that cannot be placed is reported,
  not fatal.
- `shuttle_check(shuttle)` checks the last build against a shuttle slot: `wafer.space/1x1`, `0p5x1`, `1x0p5`, `0p5x0p5`
  (gf180mcuD) or `chipignite/user_project_wrapper` (Caravel, sky130A): PDK, die size against the slot's core, top module name,
  full flow, DRC / LVS / antenna, timing. It never passes the pad ring and seal ring (those come from the shuttle's template
  and `precheck`): the result says so. Size a die to a slot with `asic` `{"FP_SIZING": "absolute", "DIE_AREA": [0, 0, w, h]}`.
- `simulate(gate_level="functional" | "timing")` runs the routed netlist with the PDK's cell models and your testbench
  (zero delay, or with the SDF of `sdf_corner`, default the PDK's `nom_tt` corner, annotated on the DUT; Icarus applies
  the delays but not setup / hold checks, which STA covers). Run `build(until="impl")` first.
- SRAM: on sky130A, `macros` in `fpga.json` places the PDK's OpenRAM macros, e.g.
  `{"sky130_sram_1kbyte_1rw1r_32x256_8": {"instances": {"u_ram": {"location": [60, 60]}}}}` (`list_parts` lists them; the
  instance name is the one in your RTL; the location is optional). They are big (1 KB is 0.19 mm^2). The die is sized
  around them, and the flow ends at KLayout's GDS and render: Magic cannot read OpenRAM's GDS, so DRC and LVS are not
  run (`results.signoff.not_run` says so). `check_syntax` and `simulate` include the macros' behavioural models.
- gf180mcuD: no SRAM macros yet, and no KLayout DRC deck in LibreLane, so DRC is Magic's only. Its 5 V cells are slower
  (the counter template runs at 50 MHz).
- Not applicable: VHDL, `out_of_context`, `program_device`, `run_tcl`, `sim_unisim`.

## Tools

| Group | Tools |
|---|---|
| Setup | `environment_info`, `list_parts`, `project_init`, `get_config`, `set_config` |
| Files | `write_file`, `read_file`, `list_files`, `clean` |
| Verify | `check_syntax`, `simulate`, `build(until=rtl\|synth\|impl\|bitstream)`, `sweep` (asic), `shuttle_check` (asic) |
| Analyse | `get_report`, `run_tcl` |
| Hardware | `program_device` (needs `confirm=true`) |
| Models (`[models]` extra) | `gguf_inspect`, `make_test_vectors`, `compare_vectors` |
| Jobs | `job_status`, `cancel_job` |

Long runs are background jobs: a call waits `wait_seconds` (default 45), then returns the result or
`{"status": "running", "job_id": ...}` to poll with `job_status`.

Project layout: `fpga.json` (part, top, source globs, generics, defines, directives, ...), `src/`, `tb/`,
`constraints/`, and generated `build/` (logs, reports, checkpoints, bitstream). Vivado runs in non-project batch mode,
so results depend only on files on disk.

## Model hardware: GGUF in, verified accelerator out

With the `models` extra, an agent can design hardware that runs a `.gguf` model; it writes the RTL, kiln supplies the
facts and a golden reference. Any Vivado device works; the Kria KV260 is the reference board.

- `gguf_inspect`: architecture, tensor shapes and quantization, bytes read per token, fit on `kv260` / `pynq_z2` or a
  board you describe (`ddr_gbps`, `ddr_gb`, `onchip_mb`), tokens/s ceiling from DDR bandwidth. For a custom chip, give
  `chip` (`sky130A` / `gf180mcuD` with `die_mm2`, or a shuttle slot such as `wafer.space/1x1`): whether the weights fit in
  on-chip SRAM, the die they need, the MAC units the rest of the die holds, and tokens/s from compute and from external
  memory (`ddr_gbps`, default 0.2). Planning figures from kiln's own measurements (SRAM density of the PDK's macros, die area and
  clock of an unpipelined 8x8 MAC), stated in the result.
- `make_test_vectors`: a NumPy forward pass with llama.cpp's math writes every intermediate stage (`embd`,
  `L<i>.attn_norm`, `q_rope`, `act`, `logits`, ...) for every position to `<project>/vectors/` as `.npy` and
  `$readmemh`-ready `.hex` (float32 bit patterns).
- `compare_vectors`: reads the testbench's dumps from `build/sim/dump/<stage>.hex` and names the first diverging stage
  with the worst elements by position, head and dimension.

Loop: write a block, `simulate` with a testbench that reads `../../vectors/*.hex` and dumps its outputs,
`compare_vectors`, fix the earliest failing stage. The reference supports `llama`-architecture models (Llama,
TinyLlama, stories*) in two modes:

- `activations="f32"`: float32 matmuls on dequantized weights; matches llama.cpp to ~1e-6 on the same F32 weights.
- `activations="q8_0"`: the hybrid hardware format. Each weight matmul quantizes its input to Q8_0 blocks and computes
  the block dot products exactly, rounded to float32 once; norms, RoPE, softmax and residuals stay float32. Matches
  llama.cpp's quantized path to ~1e-7 on small models; needs Q4_0/Q8_0 weights. Also writes each matmul's Q8_0 input
  and weights as hex (`matmuls` in `vectors/manifest.json`).

Over many layers tiny float differences flip occasional Q8_0 roundings, so two correct TinyLlama (22 layers)
implementations differ by ~0.5-1% in the logits. Compare stage by stage, where hardware is exact.

| Model | Weights | KV260 |
|---|---|---|
| stories260K (F32) | 1.2 MB | fits on-chip |
| stories15M (Q4_0) | 18 MB | DDR, ~875 tok/s ceiling |
| TinyLlama 1.1B (Q4_0, Q8_0 head) | 652 MB | DDR, ~19 tok/s ceiling |

## Limits

- The Vivado flow is tested against a fake Vivado and was checked by hand on a real one; `program_device` is untested on real hardware.
- The asic flow is exercised in CI on small designs (a counter, an SRAM macro design) on sky130A and gf180mcuD only.
  With SRAM macros DRC and LVS are skipped (Magic cannot read OpenRAM's GDS), and `shuttle_check` marks such a build as not ready.
- `gguf_inspect(chip=...)` and the `sweep` / `shuttle_check` tools give planning figures and screening checks, not signoff.
  The pad ring and seal ring of a shuttle slot are not checked.

## Evals

`evals/` holds 16 tasks, a harness and a report script that compare an agent with a plain shell (`shell`), a shell plus a
LibreLane cheat sheet (`shell_docs`), and kiln. An independent grader re-runs the simulator and the flow on what the agent left
and checks every number the agent reports. See [evals/README.md](evals/README.md).

Results so far (agents run through Amp, kiln reached as an MCP server; passes / valid runs, 95% Wilson intervals are wide at these sizes):

| model, tasks, runs per cell | shell | shell_docs | kiln | median agent time (shell / docs / kiln) |
|---|---|---|---|---|
| Claude Opus 5.5, t01-t10, 1 | 10/10 | 10/10 | 10/10 | 250 / 190 / 115 s |
| Claude Sonnet 5.5, t05 and t11-t16, 5 | 31/32 | 33/33 | 33/35 | 192 / 208 / 213 s |
| DeepSeek V4.1 Flash, t12, t13, t15, t16, 5 | 14/14 | 14/14 | 14/14 | 1185 / 967 / 1065 s |
| DeepSeek V4.1 Flash 1017, same tasks, 5 | 20/20 | 20/20 | 20/20 | 988 / 818 / 691 s |

- **Accuracy does not separate the conditions.** Every paired test gives p of 0.69 or more. These models close timing, report slack
  and pick the right clock in all three conditions; every claim the grader checked was correct (about 200 claims, no wrong one).
- **Speed is suggestive, not shown.** Kiln halved agent time on the 10 easy tasks (1 run each) and was about 30% faster on DeepSeek
  1017, but it was not faster for Sonnet or the first DeepSeek round.
- **Kiln is often not used.** Amp lists MCP tools as deferred ones the model finds with `tool_search` and calls through
  `code_exec`: 13 of 36 Sonnet kiln runs used kiln, 19 of 20 in the DeepSeek 1017 round.
- **Excluded runs.** 5 Sonnet runs (killed, or the machine's `/tmp` quota full) and 18 DeepSeek runs (Amp credit balance ran out)
  never ran properly and are left out. A Claude-subagent round (kiln through its CLI) gave 10/10, 10/10 and 9/10; the one miss was an
  ambiguous prompt (t05), since fixed.
- **Limits of this evidence.** All tasks are small, the models are strong (almost every cell passes), the first round has one run
  per cell, and only the Claude and DeepSeek families were run. A kiln advantage on weaker models or harder designs is untested.

## Safety

- Everything in `fpga.json` that reaches a script is validated; file paths are confined to the project (symlinks included).
- `run_tcl` is arbitrary Tcl (it can `exec`); disable it with `KILN_DISABLE_RUN_TCL=1`.
- `program_device` refuses to run without `confirm=true`.

## Tests

    uv pip install -e '.[dev]' && pytest

Tests run the generated Tcl through `tclsh` against a fake Vivado (`tests/fake_vivado`), so they check script
generation, job handling, parsing and the MCP server, not real Vivado (flows and parsers were checked by hand against
Vivado 2025.2 on Artix-7 and Zynq UltraScale+). The open-source and LibreLane flow tests run when their tools are
installed (`LIBRELANE_DIR` for the latter). `tests/fixtures/tiny_llama.gguf` is a tiny random GQA model with logits
recorded from llama.cpp; regenerate with `tests/fixtures/make_tiny_llama.py`.
