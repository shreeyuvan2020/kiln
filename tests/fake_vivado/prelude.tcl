# Stub Vivado commands. Calls are logged to fake_vivado_calls.log (cwd) so tests can inspect them.
set ::calls [open fake_vivado_calls.log a]
proc rec {name args} { puts $::calls "$name $args"; flush $::calls }
proc fileopt {args} { set i [lsearch -exact $args -file]; return [lindex $args [expr {$i + 1}]] }
proc touch {f} { set fh [open $f w]; puts $fh "fake"; close $fh }
proc slurp {f} { set fh [open $f]; set d [read $fh]; close $fh; return $d }
proc spew {f text} { set fh [open $f w]; puts $fh $text; close $fh }
proc maybe_sleep {} { if {[info exists ::env(FAKE_SLEEP)]} { after [expr {int($::env(FAKE_SLEEP) * 1000)}] } }

proc set_param {args} { rec set_param {*}$args }
proc read_verilog {args} {
  rec read_verilog {*}$args
  set f [lindex $args end]
  if {[string first SYNTAXERROR [slurp $f]] >= 0} {
    puts "ERROR: \[Synth 8-2715\] syntax error near ';' \[$f:3\]"
    error "read_verilog failed"
  }
  puts "INFO: \[Common 17-206\] read $f"
}
proc read_vhdl {args} { rec read_vhdl {*}$args }
proc read_xdc {args} { rec read_xdc {*}$args }
proc synth_design {args} {
  rec synth_design {*}$args
  if {[lsearch -exact $args -part] < 0} { error "no part" }
  maybe_sleep
  puts "WARNING: \[Synth 8-3331\] design top has unconnected port en"
  puts "INFO: \[Synth 8-7080\] done"
}
proc opt_design {args} { rec opt_design {*}$args }
proc place_design {args} { rec place_design {*}$args }
proc phys_opt_design {args} { rec phys_opt_design {*}$args }
proc route_design {args} { rec route_design {*}$args }
proc write_checkpoint {args} { rec write_checkpoint {*}$args; touch [lindex $args end] }
proc open_checkpoint {f} { rec open_checkpoint $f; if {![file exists $f]} { error "no checkpoint $f" } }
proc write_bitstream {args} { rec write_bitstream {*}$args; touch [lindex $args end] }
proc get_parts {pat} {
  set all {xc7a35ticsg324-1L xc7a35tcpg236-1 xc7a100tcsg324-1 xczu3eg-sbva484-1-e}
  set out {}
  foreach p $all { if {[string match $pat $p]} { lappend out $p } }
  return $out
}
proc report_utilization {args} {
  rec report_utilization {*}$args
  spew [fileopt {*}$args] {
1. Slice Logic
--------------

+-------------------------+------+-------+------------+-----------+-------+
|        Site Type        | Used | Fixed | Prohibited | Available | Util% |
+-------------------------+------+-------+------------+-----------+-------+
| Slice LUTs*             |   12 |     0 |          0 |     20800 |  0.06 |
|   LUT as Logic          |   12 |     0 |          0 |     20800 |  0.06 |
| Slice Registers         |    8 |     0 |          0 |     41600 |  0.02 |
| Block RAM Tile          |    0 |     0 |          0 |        50 |  0.00 |
| DSPs                    |    0 |     0 |          0 |        90 |  0.00 |
+-------------------------+------+-------+------------+-----------+-------+

7. Primitives
-------------

+----------+------+---------------------+
| Ref Name | Used | Functional Category |
+----------+------+---------------------+
| FDRE     |    8 |        Flop & Latch |
| LUT2     |   12 |                 LUT |
+----------+------+---------------------+
}
}
proc report_timing_summary {args} {
  rec report_timing_summary {*}$args
  if {[info exists ::env(FAKE_TIMING_FAIL)]} {
    set wns "-1.234"; set tns "-9.870"; set fail 7; set msg "Timing constraints are not met."
  } else {
    set wns "3.456"; set tns "0.000"; set fail 0; set msg "All user specified timing constraints are met."
  }
  spew [fileopt {*}$args] "
    WNS(ns)      TNS(ns)  TNS Failing Endpoints  TNS Total Endpoints      WHS(ns)      THS(ns)  THS Failing Endpoints  THS Total Endpoints  
    -------      -------  ---------------------  -------------------      -------      -------  ---------------------  -------------------  
      $wns       $tns                      $fail                   17        0.123        0.000                      0                   17  

$msg
"
}
proc report_power {args} {
  rec report_power {*}$args
  spew [fileopt {*}$args] {
| Total On-Chip Power (W)  | 0.072        |
| Design Power Budget (W)  | Unspecified* |
| Junction Temperature (C) | 25.5         |
| Confidence Level         | Low          |
}
}
proc report_drc {args} {
  rec report_drc {*}$args
  spew [fileopt {*}$args] {
| Rule    | Severity | Description              | Violations |
| NSTD-1  | Warning  | Unspecified I/O Standard | 1          |
}
}
proc report_route_status {args} {
  rec report_route_status {*}$args
  spew [fileopt {*}$args] "       # of routable nets..................... :           9 :\n           # of fully routed nets............. :           9 :\n       # of nets with routing errors.......... :           0 :"
}
proc report_timing {args} {
  rec report_timing {*}$args
  spew [fileopt {*}$args] {Timing Report

Slack (MET) :             7.866ns  (required time - arrival time)
  Source:                 count_reg[0]/C
                            (rising edge-triggered cell FDRE clocked by clk  {rise@0.000ns fall@5.000ns period=10.000ns})
  Destination:            count_reg[7]/D
                            (rising edge-triggered cell FDRE clocked by clk  {rise@0.000ns fall@5.000ns period=10.000ns})
  Path Group:             clk
  Path Type:              Setup (Max at Slow Process Corner)
  Requirement:            10.000ns  (clk rise@10.000ns - clk rise@0.000ns)
  Data Path Delay:        2.064ns  (logic 0.876ns (42.442%)  route 1.188ns (57.558%))
  Logic Levels:           2  (LUT5=1 LUT6=1)
}
}
foreach c {report_clocks report_cdc report_methodology report_io report_clock_interaction report_high_fanout_nets report_control_sets} {
  proc $c {args} "rec $c {*}\$args; spew \[fileopt {*}\$args\] \"fake $c report\""
}
source [lindex $argv 0]
