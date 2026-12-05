# kiln

A wrapper around FPGA toolchains that lets an LLM agent design FPGAs: **AMD Vivado** (any AMD/Xilinx
device), and the open-source **yosys + nextpnr** flows for **Lattice ECP5** (Icepi Zero, ULX3S, OrangeCrab, ...),
**Lattice iCE40** (iCEBreaker, ...) and **Gowin** (Tang Nano, ...), plus an **ASIC** flow, RTL to GDSII with
[LibreLane](https://librelane.readthedocs.io) on the open sky130A PDK. It exposes them as 17 tools over **MCP**
(Model Context Protocol) and as a plain **CLI**; it works with any MCP-capable agent. Three more tools for
designing hardware around a GGUF model are optional (see below).

The agent never writes Tcl or parses 50 KB logs. It writes RTL, calls `simulate` / `build`,
and gets back small JSON with errors (file and line), utilization, timing (WNS, `timing_met`),
power and artifacts.

## Install

The project was called viviendo before; its `VIVIENDO_WORKSPACE` and `VIVIENDO_DISABLE_RUN_TCL` environment variables still work
as fallbacks for `KILN_WORKSPACE` and `KILN_DISABLE_RUN_TCL`. The distribution is named `kiln-eda` (`kiln` is taken on PyPI);
the command and the Python package are `kiln`.

    uv venv && uv pip install -e .             # the Vivado wrapper only; needs Python >= 3.10
    uv pip install -e '.[models]'              # optional: also the GGUF / test-vector tools

Without the `models` extra, or with `kiln serve --vivado-only`, only the 17 FPGA-flow tools (no GGUF / test-vector tools) are
exposed (also for `kiln tools` and `kiln call`).

For the Vivado toolchain, Vivado must be installed separately (free WebPACK/Standard edition works for small
devices). It is found via `VIVADO_BIN` (executable or `bin` dir), then `PATH`, then
`/tools/Xilinx`, `/opt/Xilinx` and `~/Xilinx` in both install layouts, `Vivado/<version>`
(up to 2024.2) and `<version>/Vivado` (2025.x); the newest version wins.

On Linux, xsim compiles and links each simulation with Vivado's bundled gcc. It needs
`libc6-dev` (Debian/Ubuntu). If xelab fails with `cannot find crt1.o` (seen with 2025.2 on
Debian 13), run the server with `LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`.

## Toolchains

Set `"toolchain"` in `fpga.json` (or `project_init(..., toolchain="ice40")`); every tool then does the right
thing for it. Not supported: Intel/Altera (Quartus), Microchip, Efinix, Lattice Nexus and other families
without an entry in `src/kiln/oss.py` (a family is a table row, plus its part-name pattern, if nextpnr
supports it).

| `toolchain` | Devices | `part` example | Constraints | Bitstream | Tools |
|---|---|---|---|---|---|
| `vivado` (default) | AMD/Xilinx: 7 series, UltraScale(+), Zynq, Versal | `xck26-sfvc784-2LV-c` (see `list_parts`) | `.xdc` | `.bit` | Vivado, xsim |
| `ecp5` | Lattice ECP5 | `25k-CABGA256-6` | `.lpf` | `.bit` | yosys, nextpnr-ecp5, ecppack |
| `ice40` | Lattice iCE40 | `up5k-sg48` | `.pcf` | `.bin` | yosys, nextpnr-ice40, icepack |
| `gowin` | Gowin GW1N / GW2A | `GW1N-9C:GW1NR-LV9QN88PC6/I5` | `.cst` | `.fs` | yosys, nextpnr-gowin, gowin_pack (Apicula) |
| `asic` | SkyWater sky130A (LibreLane) | `sky130A` (the PDK) | `.sdc` (optional) | GDSII | LibreLane: Yosys, OpenROAD, Magic, KLayout, Netgen |

Differences between `vivado` and the open-source ones:

| | `vivado` | `ecp5` / `ice40` / `gowin` |
|---|---|---|
| Sources | Verilog, SystemVerilog, VHDL | Verilog, SystemVerilog |
| Clock | `create_clock` in the `.xdc` | `FREQUENCY` in the `.lpf` (ecp5), else `clock_mhz` in `fpga.json` |
| `build` results | utilization, WNS / `timing_met`, power | cell counts, device resources, per-clock fmax and slack, `timing_met` (no power) |
| `get_report` | all report kinds | `utilization`, `timing_summary`, `timing_paths` (nextpnr's report: one path per clock domain) |
| `check_syntax`, `simulate` | xvlog, xsim (`run_for` works) | Icarus Verilog (the testbench ends with `$finish`) |
| `program_device` | Vivado hardware manager | openFPGALoader (`board` or `cable`, `flash`) |
| `run_tcl` | yes | no |

`environment_info(toolchain=...)` checks the tools and says how to install what is missing:

    apt install yosys nextpnr-ecp5 fpga-trellis openfpgaloader iverilog         # ecp5
    apt install yosys nextpnr-ice40 fpga-icestorm openfpgaloader iverilog       # ice40
    apt install yosys nextpnr-gowin openfpgaloader iverilog; pip install apycula==0.8.2   # gowin

or use the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build), which has matching versions of all of
them. `gowin_pack` from Apicula must match nextpnr-gowin: Debian's nextpnr-gowin 0.7 works with `apycula==0.8.2`;
newer Apicula releases reject its output.

Checked with the real tools in this repo's tests: ECP5 on the Icepi Zero blinky, iCE40 (`up5k-sg48`) and Gowin
(Tang Nano 9K, `GW1N-9C`) on a counter. With the open-source flows, pins left out of the constraints are placed by
nextpnr (fine for experiments, not for a board); `program_device` is untested on real hardware for all of them.
Debian's openFPGALoader 0.13 does not know `icepi-zero`: use a newer one, or `cable="ft231X"`.

### ASIC: LibreLane on sky130A

`toolchain: "asic"` runs LibreLane's classic flow (lint, Yosys, floorplan, place, CTS, route, STA on 9 corners,
Magic and KLayout DRC, Netgen LVS, antenna check) and reports what a chip designer looks at. Install LibreLane with
[Nix](https://librelane.readthedocs.io/en/stable/installation/nix_installation/), clone
`https://github.com/librelane/librelane`, and start the server with `LIBRELANE_DIR=/path/to/that/clone` (every command
then runs in the clone's `nix-shell`, which also provides the `iverilog` used by `check_syntax` and `simulate`). Or
start the server from a shell where `librelane` is already on `PATH`. The first build downloads the sky130A PDK
(about 2 GB, to `~/.ciel`); a small design takes under a minute.

- `part` is the PDK (`"sky130A"`), `clock_mhz` sets the clock (the port must be named `clk`, or set `CLOCK_PORT` below),
  and any other LibreLane variable goes in the `asic` object of `fpga.json`, e.g. `{"FP_CORE_UTIL": 30, "CLOCK_PORT": "clock"}`
  (values: numbers, booleans, plain words, lists of those; the variables that `top`, `sources`, `defines`, `generics`
  and `clock_mhz` set are refused). An optional `constraints/*.sdc` replaces the generated constraints.
- `build(until=...)`: `rtl` = lint, `synth` = Yosys, `impl` = place, route and timing analysis, `bitstream` = the whole
  flow, signed-off GDSII in `build/librelane/runs/run/final/` (`gds`, `lef`, `def`, `spice`, netlists, `render/*.png`).
- `results`: `area` (die / core / cell area, utilization), `timing` (`wns_ns` = worst setup slack and `whs_ns` = worst hold
  slack over all corners, positive is met, per-corner rows, `timing_met`), `power` (nom_tt corner, all corners' totals) and
  `signoff` (DRC, LVS, antenna, slew / cap / fanout counts and LibreLane's Passed / Failed verdict). Violations of
  setup or hold are not build errors: the flow finishes and `timing_met` is false. Detailed placement failing on a
  tiny design is the usual error; lower `FP_CORE_UTIL` (the `counter` template already does).
- `get_report`: `utilization` (synth: cell counts; route: area), `timing_summary`, `timing_paths`, `power`, `drc`, `lvs`, `antenna`.
- Not applicable: VHDL, `out_of_context`, `program_device`, `run_tcl`, `sim_unisim`.

## Use with an agent (MCP)

    {
      "mcpServers": {
        "kiln": {
          "command": "/path/to/kiln/.venv/bin/kiln",
          "args": ["serve"],
          "env": {
            "VIVADO_BIN": "/tools/Xilinx/Vivado/2024.2/bin",
            "KILN_WORKSPACE": "/path/to/fpga-workspace"
          }
        }
      }
    }

All projects live under `KILN_WORKSPACE` (default: the current directory). File
tools cannot leave it.

## Tools

| Group | Tools |
|---|---|
| Setup | `environment_info`, `list_parts`, `project_init`, `get_config`, `set_config` |
| Files | `write_file`, `read_file`, `list_files`, `clean` |
| Verify | `check_syntax` (xvlog/xvhdl, or iverilog), `simulate` (xsim, or iverilog),  `build(until=rtl\|synth\|impl\|bitstream)` |
| Analyse | `get_report` (utilization, timing_paths, power, drc, cdc, ...), `run_tcl` |
| Hardware | `program_device` (needs `confirm=true`) |
| Models (optional, `[models]` extra) | `gguf_inspect`, `make_test_vectors`, `compare_vectors` |
| Jobs | `job_status`, `cancel_job` |

Long runs are background jobs. A call waits `wait_seconds` (default 45) and either returns
the result or `{"status": "running", "job_id": ...}`, to be polled with `job_status`.

## Optional: model hardware, GGUF in, verified accelerator out

Install with `.[models]`. The goal: given a `.gguf` model, an agent designs FPGA hardware that runs it. These tools give it
the facts and the correctness loop. Any AMD/Xilinx device Vivado supports works: the part is just a field in `fpga.json`; the Kria KV260 is
the reference board. The agent writes the RTL; this repo provides the tools and the golden reference.

- `gguf_inspect`: architecture, hyperparameters, tensor shapes and quantization formats, bytes
  read per token, and fit on `kv260` / `pynq_z2`, or on any board you describe with `ddr_gbps`, `ddr_gb`
  and `onchip_mb` (on-chip vs DDR, tokens/s ceiling from DDR bandwidth).
- `make_test_vectors`: a NumPy forward pass with llama.cpp's math writes every intermediate stage
  (`embd`, `L<i>.attn_norm`, `q_proj` ... `q_rope` ... `act`, `ffn_down`, `out`, `logits`) for every
  position to `<project>/vectors/` as `.npy` and `$readmemh`-ready `.hex` (float32 bit patterns).
- `compare_vectors`: reads the testbench's dumps from `build/sim/dump/<stage>.hex` and reports the
  first stage that diverges, with the worst elements located by position, head and dimension.

The loop: write a block -> `simulate` with a testbench that reads `../../vectors/*.hex` and dumps
its outputs -> `compare_vectors` -> fix the earliest failing stage.

The reference supports the `llama` architecture (Llama, TinyLlama, stories*, ...) in two modes:

- `activations="f32"`: float32 matmuls on dequantized weights. Matches llama.cpp to ~1e-6 when
  llama.cpp runs the same weights in F32.
- `activations="q8_0"`: the **hybrid hardware format**. Each weight matmul quantizes its input to
  Q8_0 blocks (as llama.cpp's CPU backend does) and computes the block dot products exactly, rounding
  to float32 once; norms, RoPE, softmax and residuals stay float32. Matches llama.cpp's own quantized
  path to ~1e-7 on small models. Needs Q4_0/Q8_0 weights. It also writes each matmul's Q8_0 input and
  weight blocks as hex (listed under `matmuls` in `vectors/manifest.json`).

Over many layers, tiny float differences flip occasional Q8_0 roundings, so on TinyLlama (22 layers)
any two correct implementations differ by ~0.5-1% in the logits (measured: perturbing the reference's
own input by 1e-7 moves its logits that much). Compare stage by stage, where hardware is exact.

## What fits on a KV260

| Model | Weights | KV260 |
|---|---|---|
| stories260K (F32) | 1.2 MB | fits on-chip |
| stories15M (Q4_0) | 18 MB | DDR, ~875 tok/s ceiling |
| TinyLlama 1.1B (Q4_0, Q8_0 head) | 652 MB | DDR, ~19 tok/s ceiling |

## Project layout

    my_design/
      fpga.json          part, top, sources globs, generics, defines, directives, ...
      src/  tb/  constraints/
      build/             generated: logs/, reports/, *.dcp, <top>.bit

Flows run in Vivado non-project batch mode, so the result depends only on files on disk.

## CLI

    kiln tools
    kiln call project_init '{"project": "demo", "template": "counter"}'
    kiln call simulate     '{"project": "demo"}'
    kiln call build        '{"project": "demo", "until": "impl"}'

## Safety

- Everything in `fpga.json` that reaches a Tcl script is validated, and file paths are
  confined to the project (symlinks included).
- `run_tcl` is arbitrary Tcl (it can `exec`). Disable it with `KILN_DISABLE_RUN_TCL=1`.
- `program_device` refuses to run without `confirm=true`.

## Tests

    uv pip install -e '.[dev]' && pytest

`tests/fixtures/tiny_llama.gguf` is a tiny random GQA model (F32/Q8_0/Q4_0) with logits
recorded from llama.cpp (F32 copy and quantized). Regenerate both with `tests/fixtures/make_tiny_llama.py`.

Tests run the generated Tcl through `tclsh` against a fake Vivado (`tests/fake_vivado`),
so they check script generation, job handling, parsing and the MCP server. They do **not**
prove behavior against real Vivado. The flows and report parsers were checked by hand against
Vivado 2025.2 (Artix-7 and Zynq UltraScale+ parts).
