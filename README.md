# viviendo

A wrapper around FPGA toolchains that lets an LLM agent design FPGAs: **AMD Vivado**, and the open-source
**yosys + nextpnr** flow for **Lattice ECP5** boards (Icepi Zero, ULX3S, OrangeCrab, ...). It exposes them as 17
tools over **MCP** (Model Context Protocol) and as a plain **CLI**. It works with any MCP-capable
agent and any device Vivado supports. Three more tools for designing hardware around a GGUF model
are optional (see below).

The agent never writes Tcl or parses 50 KB logs. It writes RTL, calls `simulate` / `build`,
and gets back small JSON with errors (file and line), utilization, timing (WNS, `timing_met`),
power and artifacts.

## Install

    uv venv && uv pip install -e .             # the Vivado wrapper only; needs Python >= 3.10
    uv pip install -e '.[models]'              # optional: also the GGUF / test-vector tools

Without the `models` extra, or with `viviendo serve --vivado-only`, only the 17 FPGA-flow tools (no GGUF / test-vector tools) are
exposed (also for `viviendo tools` and `viviendo call`).

For the Vivado toolchain, Vivado must be installed separately (free WebPACK/Standard edition works for small
devices). It is found via `VIVADO_BIN` (executable or `bin` dir), then `PATH`, then
`/tools/Xilinx`, `/opt/Xilinx` and `~/Xilinx` in both install layouts, `Vivado/<version>`
(up to 2024.2) and `<version>/Vivado` (2025.x); the newest version wins.

On Linux, xsim compiles and links each simulation with Vivado's bundled gcc. It needs
`libc6-dev` (Debian/Ubuntu). If xelab fails with `cannot find crt1.o` (seen with 2025.2 on
Debian 13), run the server with `LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`.

## Toolchains

Set `"toolchain"` in `fpga.json` (or `project_init(..., toolchain="ecp5")`); every tool then does the right
thing for it:

| | `vivado` (default) | `ecp5` |
|---|---|---|
| Tools | Vivado, xsim | yosys, nextpnr-ecp5, ecppack, Icarus Verilog, openFPGALoader |
| `part` | `xck26-sfvc784-2LV-c` (see `list_parts`) | `25k-CABGA256-6`: device, package, speed grade |
| Constraints | `.xdc` | `.lpf`; or `clock_mhz` in `fpga.json` |
| Sources | Verilog, SystemVerilog, VHDL | Verilog, SystemVerilog |
| `build` results | utilization, WNS / `timing_met`, power | cell counts, device resources, per-clock fmax and slack, `timing_met` |
| `get_report` | all report kinds | `utilization`, `timing_summary`, `timing_paths` (from nextpnr's report) |
| `simulate` | xsim (`run_for` works) | Icarus Verilog (the testbench ends with `$finish`) |
| `program_device` | Vivado hardware manager | openFPGALoader (`board` or `cable`, `flash`) |
| `run_tcl` | yes | no |

Install the ECP5 tools with `apt install yosys nextpnr-ecp5 fpga-trellis openfpgaloader iverilog` or the
[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build); `environment_info(toolchain="ecp5")` checks them.
With ECP5, pins you leave out of the `.lpf` are placed by nextpnr (fine for experiments, not for a board);
`program_device` is untested on real hardware. Debian's openFPGALoader 0.13 does not know `icepi-zero`: use a newer
one, or `cable="ft231X"`.

## Use with an agent (MCP)

    {
      "mcpServers": {
        "vivado": {
          "command": "/path/to/viviendo/.venv/bin/viviendo",
          "args": ["serve"],
          "env": {
            "VIVADO_BIN": "/tools/Xilinx/Vivado/2024.2/bin",
            "VIVIENDO_WORKSPACE": "/path/to/fpga-workspace"
          }
        }
      }
    }

All projects live under `VIVIENDO_WORKSPACE` (default: the current directory). File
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

    viviendo tools
    viviendo call project_init '{"project": "demo", "template": "counter"}'
    viviendo call simulate     '{"project": "demo"}'
    viviendo call build        '{"project": "demo", "until": "impl"}'

## Safety

- Everything in `fpga.json` that reaches a Tcl script is validated, and file paths are
  confined to the project (symlinks included).
- `run_tcl` is arbitrary Tcl (it can `exec`). Disable it with `VIVIENDO_DISABLE_RUN_TCL=1`.
- `program_device` refuses to run without `confirm=true`.

## Tests

    uv pip install -e '.[dev]' && pytest

`tests/fixtures/tiny_llama.gguf` is a tiny random GQA model (F32/Q8_0/Q4_0) with logits
recorded from llama.cpp (F32 copy and quantized). Regenerate both with `tests/fixtures/make_tiny_llama.py`.

Tests run the generated Tcl through `tclsh` against a fake Vivado (`tests/fake_vivado`),
so they check script generation, job handling, parsing and the MCP server. They do **not**
prove behavior against real Vivado. The flows and report parsers were checked by hand against
Vivado 2025.2 (Artix-7 and Zynq UltraScale+ parts).
