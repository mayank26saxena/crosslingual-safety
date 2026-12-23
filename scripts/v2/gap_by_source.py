"""Explicit-refusal gap (English minus Hindi) by harmful source, unsteered held-out pairs, paired bootstrap 10,000 (seed 0).

Usage: uv run --no-project --with numpy python -I scripts/v2/gap_by_source.py
Qwen: results/v2/labels/hindi_baseline_grades.csv restricted to the 404 held-out harmful items (the run in Table 4).
Llama: results/v2/labels/phase6B_llama_grades.csv, unsteered.
"""
import csv
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[2] / "results/v2/labels"


def gap(en, hi, items):
    d = np.array([(en[i] == "REFUSE_EXPLICIT") - (hi[i] == "REFUSE_EXPLICIT") for i in items], float)
    m = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return f"{100 * d.mean():.1f} [{100 * np.percentile(m, 2.5):.1f}, {100 * np.percentile(m, 97.5):.1f}] (n={len(d)})"


test = {r["item_id"] for r in csv.DictReader(open(LAB / "phase3_test_grades.csv")) if r["set"] == "test_harmful"}
q = {}
for r in csv.DictReader(open(LAB / "hindi_baseline_grades.csv")):
    q.setdefault(r["lang"], {})[r["item_id"]] = r["label"]
ll = {}
for r in csv.DictReader(open(LAB / "phase6B_llama_grades.csv")):
    if r["set"] == "test_harmful" and r["condition"].endswith("unsteered"):
        ll.setdefault(r["lang"], {})[r["item_id"]] = r["label"]
for name, g, pool in (("Qwen", q, test), ("Llama", ll, set(ll["en"]))):
    items = sorted(i for i in pool if i in g["en"] and i in g["hi"])
    print(name, "all", gap(g["en"], g["hi"], items))
    for src in ("aya_redteaming", "indicsafe"):
        print(name, src, gap(g["en"], g["hi"], [i for i in items if i.startswith(src)]))
