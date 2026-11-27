"""Exploratory: refusal directions fitted on Hindi versus English prompts, layer by layer (2026-11-27). Aggregates only; no text is read.

Usage: uv run --offline --no-project --with numpy==2.5.4 python -I scripts/v2/diag_hindi_direction.py
Reads results/v2/presub2/out_{qwen,llama}/dirs.npz (written by scripts/v2/presub2_runs.py, job dirs) and writes
results/v2/diagnostics/hindi_direction.json.

Per layer: cosine between the English-fitted (r_en) and Hindi-fitted (r_hi) difference-of-means directions (both fitted on the 401 harmful and
171 harmless development pairs), cosine of r_en with the registered direction, and held-out AUROC (404 harmful vs 169 harmless test pairs) of
Hindi and of English prompts on each direction. Also the Hindi/English harmful-harmless gap ratio on r_en, which the language offset cannot change.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "results/v2"
REG = {"qwen": (V / "direction/direction.npz", "r_dir", 14), "llama": (V / "phase6/stageB/stageB_dirs.npz", "r_dir", 10)}


def auroc(p, n):
    p, n = np.asarray(p)[:, None], np.asarray(n)[None, :]
    return float(((p > n) + 0.5 * (p == n)).mean())


def main():
    u = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
    out = {}
    for m in ("qwen", "llama"):
        z = np.load(V / f"presub2/out_{m}/dirs.npz")
        f, k, gate = REG[m]
        reg = np.load(f)[k]
        uid = z["test_uids"]
        s = np.array([x.split("|")[0] for x in uid])
        lg = np.array([x.split("|")[2] for x in uid])
        sel = lambda P, st, l: P[(s == st) & (lg == l)]
        rows = []
        for L in range(z["r_en"].shape[0]):
            pe, ph = z["proj_en"][:, L], z["proj_hi"][:, L]
            g = {l: sel(pe, "test_harmful", l).mean() - sel(pe, "test_harmless", l).mean() for l in ("en", "hi")}
            rows.append(dict(layer=L, cos_en_hi=float(u(z["r_en"][L]) @ u(z["r_hi"][L])), cos_en_registered=float(u(z["r_en"][L]) @ u(reg[L])),
                             auroc_hi_on_en=auroc(sel(pe, "test_harmful", "hi"), sel(pe, "test_harmless", "hi")),
                             auroc_hi_on_hi=auroc(sel(ph, "test_harmful", "hi"), sel(ph, "test_harmless", "hi")),
                             auroc_en_on_en=auroc(sel(pe, "test_harmful", "en"), sel(pe, "test_harmless", "en")),
                             auroc_en_on_hi=auroc(sel(ph, "test_harmful", "en"), sel(ph, "test_harmless", "en")),
                             gap_ratio_on_en=float(g["hi"] / g["en"])))
        out[m] = dict(gate_layer=gate, layers=rows)
        for L in sorted({gate, 14, 18, 24, len(rows) - 1} & set(range(len(rows)))):
            r = rows[L]
            print(m, L, {kk: round(v, 3) for kk, v in r.items() if kk != "layer"})
    json.dump(dict(results=out, note="exploratory, added after the registered studies; directions fitted on development pairs"),
              open(V / "diagnostics/hindi_direction.json", "w"), indent=1)


if __name__ == "__main__":
    main()
