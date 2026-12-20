# kiln

Lets an LLM agent design hardware through **MCP** or a plain **CLI**: FPGAs with **AMD Vivado** or the open-source
yosys + nextpnr flows (**Lattice ECP5**, **iCE40**, **Gowin**), and ASICs (RTL to GDSII on sky130A or gf180mcuD) with
[LibreLane](https://librelane.readthedocs.io). 20 tools, plus 3 optional ones for building hardware around a GGUF model.

The agent never writes Tcl or parses 50 KB logs. It writes RTL, calls `simulate` / `build`, and gets back small JSON:
errors (file and line), utilization, timing (WNS, `timing_met`), power, artifacts.

## Install

    uv venv && uv pip install -e .             # Python >= 3.10
    uv pip install -e '.[models]'              # optional: the GGUF / test-vector tools

The distribution is `kiln-eda` (`kiln` is taken on PyPI); the command and package are `kiln`. The old `VIVIENDO_*`
variables still work as fallbacks for the `KILN_` ones. `kiln serve --vivado-only` leaves out the GGUF tools.

Each toolchain's programs are installed separately (`environment_info(toolchain=...)` reports what is missing):

- **Vivado** (free WebPACK works for small devices): found via `VIVADO_BIN`, then `PATH`, then `/tools/Xilinx`,
  `/opt/Xilinx`, `~/Xilinx`; the newest version wins. If xelab fails with `cannot find crt1.o`, install `libc6-dev` and
  start the server with `LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`.
- **Open-source FPGA flows**:

      apt install yosys nextpnr-ecp5 fpga-trellis openfpgaloader iverilog         # ecp5
      apt install yosys nextpnr-ice40 fpga-icestorm openfpgaloader iverilog       # ice40
      apt install yosys nextpnr-gowin openfpgaloader iverilog; pip install apycula==0.8.2   # gowin

  or the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build). `gowin_pack` (Apicula) must match nextpnr-gowin.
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
| `asic` | SkyWater sky130A; GlobalFoundries gf180mcuD (5 V, as on wafer.space) | `sky130A` or `gf180mcuD` | `.sdc` (optional) | GDSII | LibreLane |

Not supported: Quartus, Microchip, Efinix, Lattice Nexus. A new nextpnr family is a table row in `src/kiln/oss.py`.

The open-source FPGA flows differ from Vivado in a few ways: Verilog and SystemVerilog only (no VHDL); the clock comes
from `FREQUENCY` in the `.lpf` (ecp5) or `clock_mhz` in `fpga.json`; `build` reports cell counts, resources and per-clock
fmax and slack but no power; `get_report` has `utilization`, `timing_summary` and `timing_paths`; `check_syntax` and
`simulate` use Icarus Verilog (the testbench ends with `$finish`); `program_device` uses openFPGALoader; there is no `run_tcl`.

`results` for these flows is nextpnr's place-and-route report: `route_utilization` (the family's key resources),
`timing` with `fmax_mhz` achieved next to `target_mhz` and a slack per clock, and `pins`. `pins.assigned` is false when
the constraint file has no pin lines (only a clock, or no file at all), because nextpnr then places every port itself:
the build still succeeds and produces a bitstream, but `build` says in `hint` that it cannot be programmed meaningfully
on a board. Pins left out of the constraints are placed by nextpnr (fine for experiments, not for a board).

Verified with the real tools in this repo's tests: ECP5 (Icepi Zero blinky), iCE40 `up5k-sg48` and Gowin Tang Nano 9K
(counters).

### ASIC: LibreLane on sky130A and gf180mcuD

Runs LibreLane's classic flow (lint, Yosys, place, CTS, route, STA on 9 corners, Magic / KLayout DRC, Netgen LVS,
antenna check). Install LibreLane with [Nix](https://librelane.readthedocs.io/en/stable/installation/nix_installation/),
clone `https://github.com/librelane/librelane`, and start the server with `LIBRELANE_DIR=/path/to/clone`: every command
then runs in its `nix-shell`, which also provides `iverilog`. Or start the server from a shell where `librelane` is on
`PATH`. The first build with a PDK downloads it to `~/.ciel` (sky130A about 2 GB, gf180mcuD about 4 GB).

- **Config.** `clock_mhz` sets the clock (the port must be named `clk`, or set `CLOCK_PORT`). Any other LibreLane variable
  goes in the `asic` object of `fpga.json`, e.g. `{"FP_CORE_UTIL": 30}`; variables that `top`, `sources`, `defines`,
  `generics` or `clock_mhz` set are refused. A value LibreLane takes as an object, such as `KLAYOUT_DRC_DEFINES`, is
  passed through as one; strings that point at files (`dir::`, `expr::`, paths) are still refused. A `constraints/*.sdc`
  replaces the generated constraints.
- **The post-CTS resizer.** It iterates until it gives up, so a design that misses timing badly can spend half an hour
  growing a path it cannot fix. `build(until="cts")` shows whether the clock is right before that happens, and
  `{"RUN_POST_CTS_RESIZER_TIMING": false}` in the `asic` object skips the step entirely (it was 3 minutes on a 36k-cell
  design that met timing, and much longer on one that did not).
- **`build(until=...)`.** `rtl` = lint, `synth` = Yosys, `cts` = clock tree and the post-CTS timing report, `impl` = place, route,
  timing, `bitstream` = the whole flow. `cts` is the cheap place to find a clock that is too fast: the post-CTS `wns.max.rpt` has
  the answer before routing, DRC and LVS run, and before the post-CTS resizer spends its time on a path it cannot fix.
  Signed-off GDSII lands in `build/librelane/runs/run/final/`.
- **Resuming a killed flow.** A sky130A flow to `bitstream` takes hours on a large design, and `timeout_seconds` defaults
  to one: `build(until="bitstream", timeout_seconds=28800)` is the honest setting for anything past ~50k cells, and
  `build(..., resume=true)` continues from the step that did not finish instead of restarting from RTL. It keeps
  `build/librelane/runs/run`, drops `--overwrite`, and passes `--from <step>` — the id is read from the run's own
  `flow.log`, because an existing run only supplies LibreLane's starting state: without `--from` every step is
  executed again on top of it, which looks like a resume in the log ("Using existing run", "Using state at …") and
  is not one. A composite step logs its substeps too, and only the parent's id is a legal `--from` target, so
  the substep lines are skipped and `OpenROAD.RepairAntennas`, not `OpenROAD.DiodeInsertion`, is named; a log
  line whose directory was removed by hand is skipped as well. If the kill landed between steps, the last
  started top-level step is re-run rather than guessing the next one's id.
  `build(from_step="OpenROAD.DetailedRouting")` names the step yourself, which is how one step of a *finished*
  run is re-run with a changed setting — detailed routing with a higher `DRT_ANTENNA_REPAIR_ITERS`, say — for
  the cost of that step and the checks after it, not the flow. It passes that step's own `state_in.json` as
  `--with-initial-state`, because `--from` alone loads the newest `state_out.json` by mtime, which on a finished
  run is the final state: DRT would then re-route an already-routed ODB and fail placement. A resumed or re-run
  flow still needs a `timeout_seconds` that covers the remaining steps — resuming a run killed at Netgen LVS
  finished in 10 minutes, but only after a second 4-hour timeout caught the first attempt, and a re-run from DRT
  through DRC and LVS is hours rather than minutes.
  A run that times out returns `partial: true`, `missing_stages` and a hint, because the reports on disk then describe
  the steps that finished, not a signed-off chip: a killed run can carry area and power from a flow that never reached
  DRC and LVS.
- **Antenna repair can crash OpenROAD.** On a design with thousands of antenna nets (a 178k-cell layer: 2426
  jumpers, 1594 diodes) `OpenROAD.RepairAntennas` died with `[GRT-0183] Net …: heap underflow during 3D maze
  routing`, reproducibly on the same two-pin net. `GRT_ANTENNA_REPAIR_ITERS=1` and `GRT_ALLOW_CONGESTION=true`
  both failed identically; `GRT_ANTENNA_REPAIR_JUMPER_ONLY=true` gets past it, letting detailed routing do the
  diode repair under `DRT_ANTENNA_REPAIR_ITERS`. At 3 the flow reaches zero routing violations but stops with 11
  antenna violations because the cap runs out; at 6 it converges — 892, 196, 57, 14, 10, 0 violating nets over
  five iterations, 2182 to 12 diodes — and `OpenROAD.CheckAntennas` reports 0 nets and 0 pins. Both settings go
  in the `asic` object, and 6 is the number to start from on a design this size.
- **`results`.** `area`, `timing` (`wns_ns` and `whs_ns`, the worst setup and hold slack over all corners, positive is met;
  per-corner rows; `timing_met`), `power`, `signoff` (DRC, LVS, antenna, slew / cap / fanout). `power` names the corner
  it reports (`corner`, the typical one), gives every corner's total in `total_w_by_corner` and every corner's full row in
  `corners`, so a power figure is never quoted without saying which corner it is. Timing violations are not
  build errors. If detailed placement fails on a tiny design, lower `FP_CORE_UTIL`.
- **The `results` tool.** The same numbers, read back from disk without re-running, so a finished build can be
  inspected after the job's reply is gone. A run that stopped at `until="cts"` reports its post-CTS timing with
  `"stage": "cts"`; power and the signoff verdicts appear only after `impl` and `bitstream`.
- **`get_report`.** `utilization`, `timing_summary`, `timing_paths`, `power`, `drc`, `lvs`, `antenna`, and `violations`: what
  is wrong in DRC / LVS / antenna, with counts, locations and hints such as which variable to change.
- **`signoff`.** Runs only the checks — `KLayout.XOR`, `Magic.DRC`, `KLayout.DRC`, `Magic.SpiceExtraction`,
  `Netgen.LVS`, `Misc.ReportManufacturability` — starting from the last state the flow wrote, so a finished layout is
  re-checked for the cost of the checks rather than another place and route (8 minutes on a 27k-cell design). Use
  `build(from_step=...)` when a step before the checks has to run again.
- **`sweep(variable, values)`.** One flow per value of `clock_mhz` or any LibreLane variable (up to 8, in
  `build/sweep/<i>/`), with timing, area, power and the best point: the highest clock that met timing, or the smallest die.
- **`shuttle_check(shuttle)`.** Checks the last build against `wafer.space/1x1`, `0p5x1`, `1x0p5`, `0p5x0p5` (gf180mcuD) or
  `chipignite/user_project_wrapper` (Caravel, sky130A): PDK, die size, top module name, full flow, DRC / LVS / antenna,
  timing. It never passes the pad ring and seal ring. It counts the top's ports against the slot's pads, and for a top
  with Caravel's own port list it counts only `io_in` / `io_out` / `io_oeb`, which are one pad three ways, because the
  wishbone, logic-analyzer and analog bits connect inside the Caravel harness. A run that stopped before writing its
  final DEF warns instead of failing, since the port names are not known then. Size a die with `asic`
  `{"FP_SIZING": "absolute", "DIE_AREA": [0, 0, w, h]}`.
- **`simulate(gate_level="functional" | "timing")`.** Runs the routed netlist with the PDK's cell models and your
  testbench, at zero delay or with the SDF of `sdf_corner` (default `nom_tt`). Icarus applies the delays but not setup /
  hold checks, which STA covers. Run `build(until="impl")` first.
- **SRAM (sky130A).** `macros` in `fpga.json` places the PDK's OpenRAM macros, e.g.
  `{"sky130_sram_1kbyte_1rw1r_32x256_8": {"instances": {"u_ram": {"location": [60, 60]}}}}` (`list_parts` lists them; the
  instance name is the one in your RTL). They are big: 1 KB is 0.19 mm^2. Magic cannot read OpenRAM's GDS, so the flow ends
  at KLayout's GDS and render, and DRC and LVS are not run (`results.signoff.not_run` says so).
- **gf180mcuD.** No SRAM macros yet and no KLayout DRC deck, so DRC is Magic's only. Its 5 V cells are slower (the
  counter template runs at 50 MHz).
- **Caravel (chipIgnite) wrapper.** A `user_project_wrapper` for the slot needs the template's own DEF and PDN, not
  the flow's defaults. `FP_DEF_TEMPLATE` must be the stripped `fixed_dont_change/user_project_wrapper.def`: the full
  `def/user_project_wrapper.def` still holds `user_proj_example`, and `Odb.ApplyDEFTemplate` fails with `[ODB-0421]`
  on its unknown library cell. `FP_TEMPLATE_MATCH_MODE` must be `"permissive"` when the RTL has power pins, since
  `FP_TEMPLATE_COPY_POWER_PINS` in strict mode rejects a design with supply bterms. The default PDN grid interleaves
  every VDD and GND net, which does not match the slot's fixed grid, so give `PDN_CFG` its own script with separate
  `add_pdn_stripe -nets $VDD_NETS` and `-nets $GND_NETS` calls, the second offset by half a pitch; otherwise
  `OpenROAD.IRDropReport` reports PSM-0069 connectivity errors and the ring fails precheck's XOR. Set
  `STA_THREADS: 2`: unset, LibreLane runs one OpenROAD per STA corner in parallel, which is nine processes on a
  sky130A design and can exhaust a 31 GB machine. `shuttle_check` cannot see the fixed power ring — `cf precheck xor`
  is the real perimeter check.
- Not applicable: VHDL, `out_of_context`, `program_device`, `run_tcl`, `sim_unisim`.

## Tools

| Group | Tools |
|---|---|
| Setup | `environment_info`, `list_parts`, `project_init`, `get_config`, `set_config` |
| Files | `write_file`, `read_file`, `list_files`, `clean` |
| Verify | `check_syntax`, `simulate`, `build`, `signoff` (asic), `sweep` (asic), `shuttle_check` (asic) |
| Analyse | `results`, `get_report`, `run_tcl` |
| Hardware | `program_device` (needs `confirm=true`) |
| Models (`[models]` extra) | `gguf_inspect`, `make_test_vectors`, `make_model_vectors`, `compare_vectors` |
| Jobs | `job_status`, `cancel_job` |

Long runs are background jobs: a call waits `wait_seconds` (default 45), then returns the result or
`{"status": "running", "job_id": ...}` to poll with `job_status`.

Each job also writes `<project>/build/jobs/<id>.json` when it starts and again when it ends: status, start and end
times, the log path, the EDA process pid and the kiln process that owns it. `job_status` falls back to that record for
a job started by another process, which is what a `kiln call` that outlived its caller leaves behind. The reply then
says it is a record rather than a result, and whether the EDA process is still running after its wrapper died, since
that child starts its own session and can outlive it.

Project layout: `fpga.json`, `src/`, `tb/`, `constraints/`, and generated `build/`. Vivado runs in non-project batch
mode, so results depend only on files on disk.

## Model hardware: GGUF in, verified accelerator out

With the `models` extra, an agent can design hardware that runs a `.gguf` model; it writes the RTL, kiln supplies the
facts and a golden reference. Any Vivado device works; the Kria KV260 is the reference board.

- `gguf_inspect`: architecture, tensor shapes and quantization, bytes read per token, fit on `kv260` / `pynq_z2` or a
  board you describe (`ddr_gbps`, `ddr_gb`, `onchip_mb`), and the tokens/s ceiling from DDR bandwidth. For a custom chip,
  give `chip` (`sky130A` / `gf180mcuD` with `die_mm2`, or a shuttle slot such as `wafer.space/1x1`): whether the weights
  fit in on-chip SRAM, the die they need, the MAC units the rest of the die holds, and tokens/s from compute and from
  external memory (`ddr_gbps`, default 0.2). These are planning figures from kiln's own measurements, stated in the result.
- `make_test_vectors`: a NumPy forward pass with llama.cpp's math writes every intermediate stage (`embd`,
  `L<i>.attn_norm`, `q_rope`, `act`, `logits`, ...) for every position to `<project>/vectors/` as `.npy` and
  `$readmemh`-ready `.hex`.
- `make_model_vectors`: the flat layout a design that streams its own weights reads, rather than the per-stage
  reference: `vectors/flat/<Q,K,V,O,G,U,D,emb,out>.qs.hex` (one Q8_0 block of 32 weights per line, byte 0 least
  significant) with the block's fp16 scale in `.d.hex`, rows ordered `[layer][row][block]`, plus the RMSNorm weights,
  the RoPE tables, the attention scale and the token ids. A Q8_0 tensor keeps its own blocks.
- `compare_vectors`: reads the testbench's dumps from `build/sim/dump/<stage>.hex` (the directory `simulate` creates) and
  names the first diverging stage with the worst elements. With `split_dump`, a single combined dump is split into those
  files first: one `kind layer pos addr data` line per value, kind 0 `embd`, 1-8 `q_proj`, `k_proj`, `v_proj`, `q_rope`,
  `k_rope`, `attn`, `resid_attn`, `out` (per layer), 9 `out_norm`, 10 `logits`, data the float32 bits in hex.

Loop: write a block, `simulate` with a testbench that reads `../../vectors/*.hex` and dumps its outputs,
`compare_vectors`, fix the earliest failing stage. The reference supports `llama`-architecture models in two modes:
`activations="f32"` (float32 on dequantized weights; matches llama.cpp to ~1e-6 on F32 weights) and `"q8_0"` (the hardware
format: each matmul quantizes its input to Q8_0 blocks and computes the block dot products exactly; matches llama.cpp's
quantized path to ~1e-7 on small models; needs Q4_0/Q8_0 weights). Over many layers tiny float differences flip occasional
Q8_0 roundings, so two correct TinyLlama implementations differ by ~0.5-1% in the logits: compare stage by stage.

| Model | Weights | KV260 |
|---|---|---|
| stories260K (F32) | 1.2 MB | fits on-chip |
| stories15M (Q4_0) | 18 MB | DDR, ~875 tok/s ceiling |
| TinyLlama 1.1B (Q4_0, Q8_0 head) | 652 MB | DDR, ~19 tok/s ceiling |

## Limits

- The Vivado flow is tested against a fake Vivado and was checked by hand on a real one; `program_device` is untested on
  real hardware.
- The asic flow is exercised in CI on small designs (a counter, an SRAM macro design) on sky130A and gf180mcuD only.
- `gguf_inspect(chip=...)`, `sweep` and `shuttle_check` give planning figures and screening checks, not signoff.

## Evals

`evals/` holds 16 tasks, a harness and a report script that compare an agent with a plain shell (`shell`), a shell plus a
LibreLane cheat sheet (`shell_docs`), and kiln. An independent grader re-runs the simulator and the flow on what the agent
left and checks every number it reports. See [evals/README.md](evals/README.md).

Results (agents run through Amp, kiln as an MCP server; passes / valid runs, 5 runs per cell except the first row):

| model, tasks | shell | shell_docs | kiln | median agent time (shell / docs / kiln) |
|---|---|---|---|---|
| Claude Opus 5.5, t01-t10 (1 run) | 10/10 | 10/10 | 10/10 | 250 / 190 / 115 s |
| Claude Sonnet 5.5, t05, t11-t16 | 31/32 | 33/33 | 33/35 | 192 / 208 / 213 s |
| DeepSeek V4.1 Flash, t12, t13, t15, t16 | 14/14 | 14/14 | 14/14 | 1185 / 967 / 1065 s |
| DeepSeek V4.1 Flash 1017, same tasks | 20/20 | 20/20 | 20/20 | 988 / 818 / 691 s |

- **Accuracy does not separate the conditions** (every paired test p ≥ 0.69), and every claim the grader checked was correct.
- **Speed is suggestive, not shown.** Kiln halved agent time on the 10 easy tasks and was about 30% faster on DeepSeek 1017,
  but not on Sonnet or the first DeepSeek round.
- **Kiln often goes unused.** Amp defers MCP tools: 13 of 36 Sonnet kiln runs used kiln, 19 of 20 in the DeepSeek 1017 round.
- **Excluded:** 5 Sonnet runs (killed, or `/tmp` full) and 18 DeepSeek runs (Amp credits ran out) never ran properly.
- **Limits:** small tasks, strong models, one run per cell in the first row, only Claude and DeepSeek. A kiln advantage on
  weaker models or harder designs is untested.

## Safety

- Everything in `fpga.json` that reaches a script is validated; file paths are confined to the project (symlinks included).
- `run_tcl` is arbitrary Tcl (it can `exec`); disable it with `KILN_DISABLE_RUN_TCL=1`.
- `program_device` refuses to run without `confirm=true`.

## Tests

    uv pip install -e '.[dev]' && pytest

Tests run the generated Tcl through `tclsh` against a fake Vivado (`tests/fake_vivado`), so they check script
generation, job handling, parsing and the MCP server, not real Vivado. The open-source and LibreLane flow tests run when
their tools are installed (`LIBRELANE_DIR` for the latter). `tests/fixtures/tiny_llama.gguf` is a tiny random GQA model
with logits recorded from llama.cpp; regenerate with `tests/fixtures/make_tiny_llama.py`.
