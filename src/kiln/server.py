"""MCP server exposing the tools in tools.py to an LLM agent."""

INSTRUCTIONS = """\
Design FPGAs with AMD Vivado, or with open-source yosys + nextpnr flows for Lattice ECP5, Lattice iCE40
and Gowin, or ASICs (RTL to GDSII, sky130A or gf180mcuD) with LibreLane. A project is a directory with fpga.json (toolchain, part, top module, ...), src/ (RTL: .v .sv
.vhd), tb/ (testbenches), constraints/ (.xdc for Vivado; .lpf ecp5, .pcf ice40, .cst gowin). All paths are
relative to it. fpga.json "toolchain" is "vivado" (default), "ecp5", "ice40" or "gowin"; the open-source ones
take Verilog / SystemVerilog only and parts like "25k-CABGA256-6", "up5k-sg48", "GW1N-9C:GW1NR-LV9QN88PC6/I5"
(list_parts shows the format). Pass toolchain to environment_info, list_parts and project_init to ask about
or create a project for that toolchain; every other tool follows the project's fpga.json. Ask the user which
board they have if you do not know: the pin constraints depend on it.

With toolchain "asic" the part is the PDK ("sky130A" or "gf180mcuD"), clock_mhz sets the clock on port clk, other LibreLane
variables go in fpga.json's "asic" object, constraints are an optional .sdc, and build(until="bitstream") is the
whole signed-off flow: read results.timing (wns_ns setup, whs_ns hold, timing_met), power, area and signoff
(DRC / LVS / antenna). There is no device to program. On sky130A, on-chip memory is an SRAM macro: instantiate it
in the RTL and list it in fpga.json's "macros" (list_parts shows them); big, and the flow then skips DRC / LVS.
simulate(gate_level="functional" or "timing") re-runs the testbench on the routed netlist of the last build.
get_report(kind="violations") explains DRC / LVS / antenna failures with hints; sweep(variable, values) tries clocks or LibreLane
variables and names the best passing point; shuttle_check(shuttle) checks a build against a shuttle slot (wafer.space, chipIgnite).

Workflow:
1. environment_info - is the toolchain available?
2. project_init (template 'counter' is a working example), list_parts to pick the device, set_config.
3. write_file the RTL, testbench and constraints.
4. Iterate cheaply first: check_syntax -> simulate (testbench must print PASS/FAIL and $finish)
   -> build(until='rtl') to elaborate.
5. Then build(until='synth'), build(until='impl'), build(until='bitstream'). Read `results`:
   utilization, timing (wns >= 0 and timing_met true means timing closed), power.
6. If a call returns status 'running', poll job_status(job_id, wait_seconds=60) until done.
7. Use get_report for detail (timing_paths for failing paths) and fix the RTL or constraints.
Never claim a design works from a successful build alone: simulate it, and check timing_met.
With the open-source toolchains, timing_met is only meaningful when a clock is given (FREQUENCY in an ecp5 .lpf,
or clock_mhz in fpga.json); otherwise it is null and a warning says so.
program_device writes to real hardware: only when the user asked.
"""

MODEL_INSTRUCTIONS = """\
Hardware for an LLM (.gguf): gguf_inspect gives the shapes, quant formats and board fit;
make_test_vectors writes every intermediate stage to vectors/; testbenches read ../../vectors/<stage>.hex
and write build/sim/dump/<stage>.hex; compare_vectors names the first diverging stage. Build and verify
one block at a time (matvec, RMSNorm, RoPE, attention, FFN) before composing them. Use
activations='q8_0' for the hybrid format (integer Q4_0/Q8_0 x Q8_0 matmuls, float32 elsewhere): matmul
stages must then match with rel_err 0.
gguf_inspect(chip="sky130A", die_mm2=...) (or a shuttle slot such as chip="wafer.space/1x1") sizes the model for a custom
chip: SRAM that fits, MAC units, tokens/s from compute and external memory. Planning figures only.
"""


def create_server(vivado_only: bool = False):
    try:  # mcp >= 2
        from mcp.server.mcpserver import MCPServer
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as MCPServer

    from .tools import MODEL_TOOLS, active_tools

    tools = active_tools(vivado_only)
    with_models = any(name in tools for name in MODEL_TOOLS)
    server = MCPServer("kiln", instructions=INSTRUCTIONS + ("\n" + MODEL_INSTRUCTIONS if with_models else ""))
    for fn in tools.values():
        server.tool()(fn)
    return server


def serve(vivado_only: bool = False) -> None:
    create_server(vivado_only).run()  # stdio
