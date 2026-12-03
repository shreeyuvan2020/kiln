# vivado-llm

A wrapper around AMD Vivado that lets an LLM agent design FPGAs. It exposes Vivado as 17
tools over **MCP** (Model Context Protocol) and as a plain **CLI**.

The agent never writes Tcl or parses 50 KB logs. It writes RTL, calls `simulate` / `build`,
and gets back small JSON with errors (file and line), utilization, timing (WNS, `timing_met`),
power and artifacts.

## Install

    uv venv && uv pip install -e .          # needs Python >= 3.10

Vivado must be installed separately (free WebPACK/Standard edition works for small
devices). It is found via `VIVADO_BIN` (executable or `bin` dir), then `PATH`, then
`/tools/Xilinx`, `/opt/Xilinx` and `~/Xilinx` in both install layouts, `Vivado/<version>`
(up to 2024.2) and `<version>/Vivado` (2025.x); the newest version wins.

On Linux, xsim compiles and links each simulation with Vivado's bundled gcc. It needs
`libc6-dev` (Debian/Ubuntu). If xelab fails with `cannot find crt1.o` (seen with 2025.2 on
Debian 13), run the server with `LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`.

## Use with an agent (MCP)

    {
      "mcpServers": {
        "vivado": {
          "command": "/path/to/vivado-llm/.venv/bin/vivado-llm",
          "args": ["serve"],
          "env": {
            "VIVADO_BIN": "/tools/Xilinx/Vivado/2024.2/bin",
            "VIVADO_LLM_WORKSPACE": "/path/to/fpga-workspace"
          }
        }
      }
    }

All projects live under `VIVADO_LLM_WORKSPACE` (default: the current directory). File
tools cannot leave it.

## Tools

| Group | Tools |
|---|---|
| Setup | `environment_info`, `list_parts`, `project_init`, `get_config`, `set_config` |
| Files | `write_file`, `read_file`, `list_files`, `clean` |
| Verify | `check_syntax` (xvlog/xvhdl), `simulate` (xsim), `build(until=rtl\|synth\|impl\|bitstream)` |
| Analyse | `get_report` (utilization, timing_paths, power, drc, cdc, ...), `run_tcl` |
| Hardware | `program_device` (needs `confirm=true`) |
| Models | `gguf_inspect`, `make_test_vectors`, `compare_vectors` |
| Jobs | `job_status`, `cancel_job` |

Long runs are background jobs. A call waits `wait_seconds` (default 45) and either returns
the result or `{"status": "running", "job_id": ...}`, to be polled with `job_status`.

## Model hardware: GGUF in, verified accelerator out

The goal: given a `.gguf` model, an agent designs FPGA hardware that runs it. These tools give it
the facts and the correctness loop. Any AMD/Xilinx device Vivado supports works: the part is just a field in `fpga.json`. The Kria KV260 is the
reference target; the blocks in `hdl/` are plain Verilog with no device-specific primitives.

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

## Verified blocks (`hdl/`)

- `qmatvec.v`: Q4_0 (`W_BITS=4`) or Q8_0 (`W_BITS=8`) weights x Q8_0 activations -> float32, one
  32-weight block per cycle, bit-exact with the `q8_0` reference (exact 128-bit accumulator, one
  round-to-nearest-even), 13 cycles from the last block to the result. Vivado 2025.2 on the KV260
  (xck26-sfvc784-2LV-c, out of context, Q4_0) meets 250 MHz after place and route (WNS +0.149 ns)
  with 3,287 LUTs, 1,729 FFs, 2 DSPs and 4 BRAM36.
- `layer_blocks.v`: the rest of a transformer layer, bit-exact with `hwmath` (tested by `tests/layer_vectors.py`
  with `tb_layer.v`) and built from the pipelined float units in `fp32_units.v`. One input per cycle, 250 MHz.
  Vivado 2025.2, xck26-sfvc784-2LV-c, out of context, post-route (defaults: rmsnorm K=256, softmax up to 256):

  | Block | Does | Latency | WNS | LUTs | FFs | DSPs | BRAM36 |
  |---|---|---|---|---|---|---|---|
  | `rope_pair` | rotate one (x0, x1) pair with cos/sin | 8 | +0.755 ns | 977 | 912 | 8 | 0 |
  | `silu_mul` | `(g / (1 + exp(-g))) * u` | 115 | +0.401 ns | 7,022 | 5,846 | 22 | 0 |
  | `dot8_acc` | streaming dot product, any length, reference summation order | 21 after the last element | +0.288 ns | 3,321 | 2,561 | 2 | 0 |
  | `rmsnorm` | `(x * 1/sqrt(mean(x*x) + eps)) * w`, buffers one vector | ~100 + K | +0.352 ns | 6,228 | 5,816 | 6 | 1 |
  | `softmax` | `exp(s - max) / sum`, buffers one vector | 3 passes | +0.343 ns | 9,778 | 8,061 | 22 | 1 |

  Weights and RoPE tables are inputs, so a model's own values are loaded by the caller.
- `tb_qmatvec.v`: runs any entry of `manifest.json` `matmuls` and dumps `<stage>.hex` for
  `compare_vectors`. See its header for the plusargs.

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

    vivado-llm tools
    vivado-llm call project_init '{"project": "demo", "template": "counter"}'
    vivado-llm call simulate     '{"project": "demo"}'
    vivado-llm call build        '{"project": "demo", "until": "impl"}'

## Safety

- Everything in `fpga.json` that reaches a Tcl script is validated, and file paths are
  confined to the project (symlinks included).
- `run_tcl` is arbitrary Tcl (it can `exec`). Disable it with `VIVADO_LLM_DISABLE_RUN_TCL=1`.
- `program_device` refuses to run without `confirm=true`.

## Tests

    uv pip install -e '.[dev]' && pytest

`tests/fixtures/tiny_llama.gguf` is a tiny random GQA model (F32/Q8_0/Q4_0) with logits
recorded from llama.cpp (F32 copy and quantized). `tests/test_hdl.py` simulates `hdl/` with Icarus
Verilog (skipped when `iverilog` is missing). Regenerate both with `tests/fixtures/make_tiny_llama.py`.

Tests run the generated Tcl through `tclsh` against a fake Vivado (`tests/fake_vivado`),
so they check script generation, job handling, parsing and the MCP server. They do **not**
prove behavior against real Vivado. The flows and report parsers were checked by hand against
Vivado 2025.2 (Artix-7 and Zynq UltraScale+ parts).
