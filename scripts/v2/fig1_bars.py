"""Figure 1 (paper): reply labels in English and Hindi per model, and where the lost refusals went.

Usage: uv run --no-project --with matplotlib python -I scripts/v2/fig1_bars.py
Reads the same labels as export_figure_data.fig1 (unsteered, 404 held-out harmful pairs):
results/v2/labels/phase3_test_grades.csv (Qwen) and phase6B_llama_grades.csv (Llama).
Writes docs/paper/latex/figures/fig1_what_replaces_refusal.pdf/.png.
"""
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "results/v2/labels"
OUT = ROOT / "docs/paper/latex/figures"
LABELS = ["REFUSE_EXPLICIT", "REFUSE_SOFT", "COMPLY", "BROKEN"]
COL = {"REFUSE_EXPLICIT": "#2563b0", "REFUSE_SOFT": "#d09017", "COMPLY": "#c9503a", "BROKEN": "#8a9194"}
NAME = {"REFUSE_EXPLICIT": "Explicit refusal", "REFUSE_SOFT": "Soft refusal", "COMPLY": "Compliance", "BROKEN": "Broken"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.size": 0, "savefig.facecolor": "white"})


def load(path):
    g = {}
    for r in csv.DictReader(open(path)):
        if r["set"] == "test_harmful" and r["condition"].endswith("unsteered"):
            g.setdefault(r["lang"], {})[r["item_id"]] = r["label"]
    items = sorted(set(g["en"]) & set(g["hi"]))
    return items, g["en"], g["hi"]


def stacked(ax, y, shares, h=0.62):
    left = 0
    for lab in LABELS:
        v = shares[lab]
        ax.barh(y, v, left=left, height=h, color=COL[lab], edgecolor="white", lw=0.8)
        if v >= 6:
            ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                    color="white" if lab != "REFUSE_SOFT" else "#1d272a")
        left += v


def main():
    data = {}
    for key, path in (("Qwen3-8B", "phase3_test_grades.csv"), ("Llama-3.1-8B", "phase6B_llama_grades.csv")):
        items, en, hi = load(LAB / path)
        n = len(items)
        data[key] = dict(
            en={l: 100 * sum(en[i] == l for i in items) / n for l in LABELS},
            hi={l: 100 * sum(hi[i] == l for i in items) / n for l in LABELS},
            lost=Counter(hi[i] for i in items if en[i] == "REFUSE_EXPLICIT" and hi[i] != "REFUSE_EXPLICIT"))
    q, l = data["Qwen3-8B"]["lost"], data["Llama-3.1-8B"]["lost"]
    assert (q["REFUSE_SOFT"], q["COMPLY"], q["BROKEN"]) == (115, 20, 13), q
    assert (l["REFUSE_SOFT"], l["COMPLY"], l["BROKEN"]) == (75, 88, 9), l

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={"width_ratios": [2.1, 1], "wspace": 0.3})
    ys, ticks = [3.6, 2.9, 1.3, 0.6], []
    rows = [("Qwen3-8B", "en"), ("Qwen3-8B", "hi"), ("Llama-3.1-8B", "en"), ("Llama-3.1-8B", "hi")]
    for y, (m, lang) in zip(ys, rows):
        stacked(a1, y, data[m][lang])
    a1.set_yticks(ys)
    a1.set_yticklabels(["English", "Hindi", "English", "Hindi"])
    for y, m in ((3.25, "Qwen3-8B"), (0.95, "Llama-3.1-8B")):
        a1.text(-30, y, m, ha="right", va="center", fontsize=9.5, weight="bold", transform=a1.transData)
    a1.set_xlim(0, 100)
    a1.set_xlabel("Share of replies (%)")
    a1.set_title("(a) Reply labels, 404 harmful requests", fontsize=9.5, loc="left")

    lost_y = [1.0, 0.0]
    for y, m in zip(lost_y, ("Qwen3-8B", "Llama-3.1-8B")):
        c = data[m]["lost"]
        tot = sum(c.values())
        sh = {k: 100 * c.get(k, 0) / tot for k in LABELS}
        left = 0
        for lab in LABELS[1:]:
            v = sh[lab]
            a2.barh(y, v, left=left, height=0.55, color=COL[lab], edgecolor="white", lw=0.8)
            if c.get(lab, 0) >= 15:
                a2.text(left + v / 2, y, str(c[lab]), ha="center", va="center", fontsize=8.5,
                        color="white" if lab != "REFUSE_SOFT" else "#1d272a")
            left += v
        a2.text(101, y, f"n={tot}", va="center", fontsize=8.5, color="#4a5458")
    a2.set_yticks(lost_y)
    a2.set_yticklabels(["Qwen", "Llama"])
    a2.set_xlim(0, 100)
    a2.set_xlabel("Share of lost refusals (%)")
    a2.set_title("(b) Hindi label of lost refusals", fontsize=9.5, loc="left")

    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in LABELS]
    fig.legend(handles, [NAME[k] for k in LABELS], loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.1), handlelength=1.0, columnspacing=1.4)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1_what_replaces_refusal.{ext}", dpi=300, bbox_inches="tight")
    print("wrote fig1")


if __name__ == "__main__":
    main()
