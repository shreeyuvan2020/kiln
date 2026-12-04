"""Parsers that turn Vivado logs and reports into small structured dicts."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_MSG = re.compile(r"^(ERROR|CRITICAL WARNING|WARNING): (?:\[([^\]]+)\] )?(.*)$")
_LOC = re.compile(r"\s*\[\"?([^\[\]\"]+?)\"?:(\d+)(?::\d+)?\]\s*$")
_LOC_XSIM = re.compile(r'^"([^"]+)" Line (\d+)\.\s*')  # xelab: ERROR: [XSIM 43-4099] "f.v" Line 1. msg
_SEV = {"ERROR": "errors", "CRITICAL WARNING": "critical_warnings", "WARNING": "warnings"}


def _num(s: str) -> float | int | None:
    s = s.strip().lstrip("<>~")
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return None


def parse_messages(text: str, root: Path | None = None, max_each: int = 30) -> dict[str, Any]:
    """Collect Vivado ERROR / CRITICAL WARNING / WARNING lines, de-duplicated."""
    out: dict[str, list] = {"errors": [], "critical_warnings": [], "warnings": []}
    counts = {"errors": 0, "critical_warnings": 0, "warnings": 0}
    warn_ids: dict[str, int] = {}
    seen: set[tuple] = set()
    fatal = None
    for line in text.splitlines():
        if line.startswith("@@FATAL"):
            fatal = line[len("@@FATAL"):].strip()
            continue
        m = _MSG.match(line)
        if not m:
            continue
        sev, mid, msg = m.groups()
        bucket = _SEV[sev]
        entry: dict[str, Any] = {"id": mid, "message": msg.strip()}
        loc = _LOC.search(msg) or _LOC_XSIM.match(msg)
        if loc:
            f = loc.group(1)
            if root:
                try:
                    f = str(Path(f).resolve().relative_to(root))
                except (ValueError, OSError):
                    pass
            rest = msg[: loc.start()] if loc.re is _LOC else msg[loc.end():]
            entry.update(message=rest.strip(), file=f, line=int(loc.group(2)))
        key = (bucket, mid, entry["message"], entry.get("file"), entry.get("line"))
        if key in seen:
            continue
        seen.add(key)
        counts[bucket] += 1
        if bucket == "warnings":
            warn_ids[mid or "?"] = warn_ids.get(mid or "?", 0) + 1
        if len(out[bucket]) < max_each:
            out[bucket].append(entry)
    res: dict[str, Any] = {
        "errors": out["errors"],
        "critical_warnings": out["critical_warnings"],
        "warnings": out["warnings"][:10],
        "counts": {"errors": counts["errors"], "critical_warnings": counts["critical_warnings"], "warnings": counts["warnings"]},
        "warning_ids": dict(sorted(warn_ids.items(), key=lambda kv: -kv[1])[:15]),
    }
    if fatal:
        res["fatal"] = fatal
    return res


def stages_done(text: str) -> list[str]:
    return re.findall(r"^@@STAGE_DONE (\S+)", text, re.M)


def parse_utilization(text: str) -> dict[str, dict[str, Any]]:
    """Rows of every 'Site Type | Used | ... | Available | Util%' table, keyed by resource name."""
    out: dict[str, dict[str, Any]] = {}
    header: list[str] | None = None
    for line in text.splitlines():
        if not line.startswith("|"):
            if not line.startswith("+"):
                header = None  # blank line or section title: the table ended
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] in ("Site Type", "Ref Name"):
            header = cells if cells[0] == "Site Type" else None
            continue
        if not header or len(cells) != len(header):
            continue
        rec = dict(zip(header, cells))
        name = rec["Site Type"].rstrip("*").strip()
        used, avail, pct = _num(rec.get("Used", "")), _num(rec.get("Available", "")), _num(rec.get("Util%", ""))
        if used is None or name in out:
            continue
        out[name] = {"used": used, "available": avail, "util_pct": pct}
    return out


def parse_timing_summary(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    res: dict[str, Any] = {}
    for i, line in enumerate(lines):
        if "WNS(ns)" in line and "TNS(ns)" in line:
            hdr = re.split(r"\s{2,}", line.strip())
            for nxt in lines[i + 1 : i + 5]:
                vals = nxt.split()
                if vals and not set(nxt.strip()) <= set("- "):
                    if len(vals) == len(hdr):
                        for h, v in zip(hdr, vals):
                            res[re.sub(r"[^a-z0-9]+", "_", h.lower()).strip("_")] = None if v == "NA" else _num(v)
                    break
            break
    low = text.lower()
    if "all user specified timing constraints are met" in low:
        res["timing_met"] = True
    elif "timing constraints are not met" in low:
        res["timing_met"] = False
    else:
        res["timing_met"] = None
    if "no user specified timing constraints" in low or "no clocks" in low:
        res["warning"] = "No clock constraints: timing was not analysed. Add create_clock to an .xdc file."
    return res


def parse_timing_paths(text: str) -> list[dict[str, Any]]:
    """One summary per path of a report_timing report (the per-cell delay table is left out)."""
    paths = []
    for block in re.split(r"^(?=Slack)", text, flags=re.M)[1:]:
        def field(pat: str) -> re.Match | None:
            return re.search(pat, block, re.M)

        m = field(r"^Slack(?: \((\w+)\))?\s*:\s*(\S+?)(?:ns)?\s")
        if m.group(2) == "inf":  # unconstrained path (e.g. from an input port without set_input_delay)
            p: dict[str, Any] = {"slack_ns": None, "met": None, "unconstrained": True}
        else:
            p = {"slack_ns": _num(m.group(2)), "met": None if not m.group(1) else m.group(1) == "MET"}
        for key, label in (("source", "Source"), ("destination", "Destination")):
            f = field(rf"^\s+{label}:\s+(\S+)\s*\n\s+\(([^)]*)")
            if f:
                p[key] = f.group(1)
                cell = re.search(r"\bcell (\S+)", f.group(2))
                p[f"{key}_type"] = cell.group(1) if cell else f.group(2).split(" clocked by")[0]
        for key, label in (("path_group", "Path Group"), ("path_type", "Path Type")):
            f = field(rf"^\s+{label}:\s+(.+?)\s*$")
            if f:
                p[key] = f.group(1)
        for key, label in (("requirement_ns", "Requirement"), ("clock_path_skew_ns", "Clock Path Skew"),
                           ("clock_uncertainty_ns", "Clock Uncertainty")):
            f = field(rf"^\s+{label}:\s+(-?[\d.]+)ns")
            if f:
                p[key] = _num(f.group(1))
        f = field(r"^\s+Data Path Delay:\s+([\d.]+)ns\s+\(logic ([\d.]+)ns.*?route ([\d.]+)ns")
        if f:
            p.update(data_path_delay_ns=_num(f.group(1)), logic_ns=_num(f.group(2)), route_ns=_num(f.group(3)))
        f = field(r"^\s+Logic Levels:\s+(\d+)\s*(?:\(([^)]*)\))?")
        if f:
            p["logic_levels"] = int(f.group(1))
            p["logic_level_cells"] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", f.group(2) or "")}
        paths.append(p)
    return paths


def parse_power(text: str) -> dict[str, Any]:
    keys = r"Total On-Chip Power \(W\)|Dynamic \(W\)|Device Static \(W\)|Junction Temperature \(C\)|Design Power Budget \(W\)|Confidence Level|Effective \S+JA \(C/W\)"
    out = {}
    for m in re.finditer(rf"\|\s*({keys})\s*\|\s*([^|]+?)\s*\|", text):
        v = m.group(2)
        out[m.group(1)] = _num(v) if _num(v) is not None else v
    return out


def parse_drc(text: str) -> list[dict[str, Any]]:
    rows = []
    for m in re.finditer(r"^\|\s*([A-Z0-9]+-\d+)\s*\|\s*(Error|Critical Warning|Warning|Advisory)\s*\|\s*(.*?)\s*\|\s*(\d+)\s*\|", text, re.M):
        rows.append({"rule": m.group(1), "severity": m.group(2), "description": m.group(3), "violations": int(m.group(4))})
    return rows


def parse_route_status(text: str) -> dict[str, int]:
    out = {}
    for key, pat in (
        ("routable_nets", r"# of routable nets\D*?:\s*(\d+)"),
        ("fully_routed_nets", r"# of fully routed nets\D*?:\s*(\d+)"),
        ("unrouted_nets", r"# of unrouted nets\D*?:\s*(\d+)"),
        ("nets_with_routing_errors", r"nets with routing errors\D*?:\s*(\d+)"),
    ):
        m = re.search(pat, text, re.I)
        if m:
            out[key] = int(m.group(1))
    # Vivado leaves out the unrouted line when every net is routed.
    if "unrouted_nets" not in out and {"routable_nets", "fully_routed_nets"} <= out.keys():
        out["unrouted_nets"] = out["routable_nets"] - out["fully_routed_nets"]
    return out


def parse_sim(text: str, pass_re: str, fail_re: str, step: str = "xsim") -> dict[str, Any]:
    """Judge a simulation from its console output (the part after the @@STEP <step> marker)."""
    run = text.rsplit(f"@@STEP {step}", 1)[-1]
    fails = [l.strip() for l in run.splitlines() if re.search(fail_re, l, re.M)]
    passed = bool(re.search(pass_re, run, re.M))
    if fails:
        verdict = "fail"
    elif passed:
        verdict = "pass"
    else:
        verdict = "no_verdict"
    return {"verdict": verdict, "failure_lines": fails[:20], "pass_marker_seen": passed}


def tail(text: str, n: int = 40) -> list[str]:
    return [l for l in text.splitlines() if not l.startswith("@@")][-n:]


def clip(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    half = max_chars // 2
    return text[:half] + "\n... [truncated] ...\n" + text[-half:], True
