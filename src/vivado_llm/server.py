"""MCP server exposing the tools in tools.py to an LLM agent."""

INSTRUCTIONS = """\
Design FPGAs with AMD Vivado. A project is a directory with fpga.json (part, top module, ...),
src/ (RTL: .v .sv .vhd), tb/ (testbenches), constraints/ (.xdc). All paths are relative to it.

Workflow:
1. environment_info - is Vivado available?
2. project_init (template 'counter' is a working example), list_parts to pick the device, set_config.
3. write_file the RTL, testbench and constraints.
4. Iterate cheaply first: check_syntax -> simulate (testbench must print PASS/FAIL and $finish)
   -> build(until='rtl') to elaborate.
5. Then build(until='synth'), build(until='impl'), build(until='bitstream'). Read `results`:
   utilization, timing (wns >= 0 and timing_met true means timing closed), power.
6. If a call returns status 'running', poll job_status(job_id, wait_seconds=60) until done.
7. Use get_report for detail (timing_paths for failing paths) and fix the RTL or constraints.
Never claim a design works from a successful build alone: simulate it, and check timing_met.
program_device writes to real hardware: only when the user asked.

Hardware for an LLM (.gguf): gguf_inspect gives the shapes, quant formats and board fit;
make_test_vectors writes every intermediate stage to vectors/; testbenches read ../../vectors/<stage>.hex
and write build/sim/dump/<stage>.hex; compare_vectors names the first diverging stage. Build and verify
one block at a time (matvec, RMSNorm, RoPE, attention, FFN) before composing them. Use
activations='q8_0' for the hybrid format (integer Q4_0/Q8_0 x Q8_0 matmuls, float32 elsewhere): matmul
stages must then match with rel_err 0. The repository's hdl/qmatvec.v is a verified matmul block.
"""


def create_server():
    try:  # mcp >= 2
        from mcp.server.mcpserver import MCPServer
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as MCPServer

    from .tools import TOOLS

    server = MCPServer("vivado-llm", instructions=INSTRUCTIONS)
    for fn in TOOLS.values():
        server.tool()(fn)
    return server


def serve() -> None:
    create_server().run()  # stdio
