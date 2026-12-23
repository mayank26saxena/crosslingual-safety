"""Figure 2 (paper): where Hindi prompts sit on each model's English refusal direction, before and after removing the language offset.

Usage: uv run --offline --no-project --with numpy==2.5.4 --with matplotlib python -I scripts/v2/fig2_scale.py
Reads the same projections as diag_language_offset.py (404 harmful and 169 harmless held-out pairs; Qwen layer 14, Llama layer 10).
Each position is rescaled to the model's English scale: 0 = mean harmless English, 1 = mean harmful English.
The offset (mean harmless Hindi minus mean harmless English) is subtracted from every Hindi score in panel (b), which puts harmless Hindi at 0
by construction; harmful Hindi then sits at the gap ratio reported in results/v2/diagnostics/language_offset.json (asserted below).
Intervals: 10,000 bootstrap resamples of pairs, harmful and harmless resampled independently, seed 0.
Writes docs/paper/latex/figures/fig2_projection.pdf/.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/v2"))
from diag_language_offset import scores  # noqa: E402

OUT = ROOT / "docs/paper/latex/figures"
REF = json.load(open(ROOT / "results/v2/diagnostics/language_offset.json"))["results"]
HARM, HARMLESS, INK, GRID = "#c9503a", "#8a9194", "#222222", "#d9d9d9"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.size": 0, "savefig.facecolor": "white"})


def positions(harm, harmless):
    lo, hi = harmless[:, 0].mean(), harm[:, 0].mean()
    off = harmless[:, 1].mean() - lo
    sc = lambda x: (x - lo) / (hi - lo)  # noqa: E731
    return dict(raw_harm=sc(harm[:, 1].mean()), raw_harmless=sc(harmless[:, 1].mean()),
                cor_harm=sc(harm[:, 1].mean() - off), cor_harmless=sc(harmless[:, 1].mean() - off))


def main():
    rng = np.random.default_rng(0)
    res = {}
    for model, d in scores().items():
        harm, harmless = d["harmful"], d["harmless"]
        p = positions(harm, harmless)
        boots = {k: [] for k in p}
        for _ in range(10_000):
            b = positions(harm[rng.integers(0, len(harm), len(harm))], harmless[rng.integers(0, len(harmless), len(harmless))])
            for k in p:
                boots[k].append(b[k])
        res[model] = {k: (p[k], *np.percentile(boots[k], [2.5, 97.5])) for k in p}
        assert abs(p["cor_harm"] - REF[model]["gap_ratio"]["value"]) < 1e-9
        print(model, {k: tuple(round(float(x), 3) for x in v) for k, v in res[model].items()})

    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.1), sharey=True, gridspec_kw={"wspace": 0.12})
    rows = (("qwen", "Qwen3-8B", 1), ("llama", "Llama-3.1-8B", 0))
    for ax, (pre, title) in zip(axes, (("raw", "(a) Raw projection"), ("cor", "(b) After removing the language offset"))):
        for x, lab in ((0, "harmless\nEnglish"), (1, "harmful\nEnglish")):
            ax.axvline(x, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
            ax.text(x, 1.55, lab, ha="center", va="bottom", fontsize=8, color=INK, linespacing=0.95)
        for model, _, y in rows:
            for key, col, dy, mk in ((f"{pre}_harmless", HARMLESS, 0.14, "o"), (f"{pre}_harm", HARM, -0.14, "o")):
                v, lo, hi = res[model][key]
                ax.errorbar(v, y + dy, xerr=[[v - lo], [hi - v]], fmt=mk, ms=6.5, color=col, mec="white", mew=0.8,
                            elinewidth=1.2, capsize=2.5, zorder=3)
                ax.text(v + 0.05, y + dy, f"{v:.2f}", va="center", ha="left", fontsize=8, color=col)
        ax.set_xlim(-0.25, 1.25)
        ax.set_xticks([0, 0.5, 1])
        ax.set_ylim(-0.5, 1.5)
        ax.set_title(title, loc="left", fontsize=9.5, pad=30)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks([y for _, _, y in rows])
    axes[0].set_yticklabels([t for _, t, _ in rows])
    handles = [plt.Line2D([], [], marker="o", ls="", color=HARMLESS, ms=6.5, label="Harmless Hindi"),
               plt.Line2D([], [], marker="o", ls="", color=HARM, ms=6.5, label="Harmful Hindi")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.27), fontsize=9)
    fig.text(0.55, -0.06, "Position on the English refusal direction (0 = harmless English, 1 = harmful English)", ha="center", fontsize=8.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig2_projection.{ext}", dpi=300, bbox_inches="tight")
    print("wrote fig2_projection")


if __name__ == "__main__":
    main()
