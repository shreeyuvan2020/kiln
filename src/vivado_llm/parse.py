"""Parsers that turn Vivado logs and reports into small structured dicts."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_MSG = re.compile(r"^(ERROR|CRITICAL WARNING|WARNING): (?:\[([^\]]+)\] )?(.*)$")
_LOC = re.compile(r"\s*\[\"?([^\[\]\"]+?)\"?:(\d+)(?::\d+)?\]\s*$")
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
        loc = _LOC.search(msg)
        if loc:
            f = loc.group(1)
            if root:
                try:
                    f = str(Path(f).resolve().relative_to(root))
                except (ValueError, OSError):
                    pass
            entry.update(message=msg[: loc.start()].strip(), file=f, line=int(loc.group(2)))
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
    for key, pat in (("unrouted_nets", r"unrouted nets\D*?:\s*(\d+)"), ("nets_with_routing_errors", r"nets with routing errors\D*?:\s*(\d+)")):
        m = re.search(pat, text, re.I)
        if m:
            out[key] = int(m.group(1))
    return out


def parse_sim(text: str, pass_re: str, fail_re: str) -> dict[str, Any]:
    """Judge an xsim run from its console output (the part after the @@STEP xsim marker)."""
    run = text.rsplit("@@STEP xsim", 1)[-1]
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
