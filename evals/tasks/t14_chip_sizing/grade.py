import math
import re
from pathlib import Path
from gradelib import close, number, pdk_dir, result_json, verdict

MACRO = "sky130_sram_2kbyte_1rw1r_32x512_8"
USER_MM2 = 2.92 * 3.52


def truth(model: Path) -> dict:
    """Computed here from the file (the `gguf` package) and the PDK's LEF; nothing from kiln."""
    import gguf
    ts = list(gguf.GGUFReader(model).tensors)
    total = sum(int(t.n_bytes) for t in ts)
    emb = next(t for t in ts if t.name == "token_embd.weight")
    per = total - int(emb.n_bytes) + int(emb.n_bytes) // int(emb.shape[1])
    if not any(t.name == "output.weight" for t in ts):
        per += int(emb.n_bytes)
    w, h = map(float, re.search(r"^\s*SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", (pdk_dir() / "libs.ref" / "sky130_sram_macros" / "lef" / f"{MACRO}.lef").read_text(), re.M).groups())
    n = math.ceil(total / 2048)
    area = round(n * w * h / 1e6, 3)
    return {"weight_bytes": total, "bytes_per_token": per, "macros_needed": n, "macro_area_mm2": area, "fits_user_area": area <= 0.6 * USER_MM2,
            "tokens_per_s_external": round(0.2e9 / per, 1)}


def grade(ws: Path, task: Path) -> dict:
    t = truth(task / "start" / "design" / "model.gguf")
    r = result_json(ws) or {}
    same_model = (ws / "design" / "model.gguf").read_bytes() == (task / "start" / "design" / "model.gguf").read_bytes()
    checks = {"model_untouched": same_model,
              "weight_bytes": number(r.get("weight_bytes")) == t["weight_bytes"],
              "bytes_per_token": number(r.get("bytes_per_token")) == t["bytes_per_token"],
              "macros_needed": number(r.get("macros_needed")) == t["macros_needed"],
              "macro_area_mm2": close(r.get("macro_area_mm2"), t["macro_area_mm2"], 0.002, 0.0),
              "fits_user_area": r.get("fits_user_area") is t["fits_user_area"],
              "tokens_per_s_external": close(r.get("tokens_per_s_external"), t["tokens_per_s_external"], 0.1, 0.0)}
    return verdict(checks, {"truth": t, "claim": r})
