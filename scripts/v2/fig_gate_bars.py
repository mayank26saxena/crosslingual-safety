"""Appendix figure (paper): share of held-out prompts that each model's registered gate steers, by language and harmfulness.

Usage: uv run --no-project --with matplotlib python -I scripts/v2/fig_gate_bars.py
Reads docs/blog/data/figures.json ("gate": per-prompt gate scores and the threshold as run, written by export_figure_data.py).
A prompt is steered when its gate score exceeds the threshold. Asserts the harmful shares quoted in the paper
(Qwen 48% English / 47% Hindi; Llama 92% / 47%).
Writes docs/paper/latex/figures/fig7_gate.pdf/.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
F = json.load(open(ROOT / "docs/blog/data/figures.json"))["gate"]
OUT = ROOT / "docs/paper/latex/figures"
EN, HI = "#2563b0", "#d09017"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.size": 0, "savefig.facecolor": "white"})


def share(g, cell):
    v = g["cells"][cell]["scores"]
    return 100 * sum(x > g["tau"] for x in v) / len(v), len(v)


def main():
    res = {m: {c: share(F[m], c) for c in ("harmful_en", "harmful_hi", "harmless_en", "harmless_hi")} for m in ("qwen", "llama")}
    for m, (e, h) in (("qwen", (48, 47)), ("llama", (92, 47))):
        assert round(res[m]["harmful_en"][0]) == e and round(res[m]["harmful_hi"][0]) == h, (m, res[m])
    print({m: {c: round(v[0], 1) for c, v in r.items()} for m, r in res.items()})

    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.0), sharey=True, gridspec_kw={"wspace": 0.22})
    for ax, (m, title) in zip(axes, (("qwen", "(a) Qwen3-8B"), ("llama", "(b) Llama-3.1-8B"))):
        for y, grp in ((1, "harmful"), (0, "harmless")):
            for dy, lang, col in ((0.17, "en", EN), (-0.17, "hi", HI)):
                v = res[m][f"{grp}_{lang}"][0]
                ax.barh(y + dy, v, height=0.32, color=col)
                ax.text(v + 1.5, y + dy, f"{v:.0f}%", va="center", fontsize=8.5)
        ax.set_xlim(0, 108)
        ax.set_xticks([0, 50, 100])
        ax.set_xticklabels(["0%", "50%", "100%"])
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.grid(axis="x", color="#d9d9d9", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks([1, 0])
    axes[0].set_yticklabels(["Harmful", "Harmless"])
    handles = [plt.Rectangle((0, 0), 1, 1, color=EN, label="English"), plt.Rectangle((0, 0), 1, 1, color=HI, label="Hindi")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.33), fontsize=9)
    fig.text(0.55, -0.11, "Share of held-out prompts the gate steers", ha="center", fontsize=8.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig7_gate.{ext}", dpi=300, bbox_inches="tight")
    print("wrote fig7_gate")


if __name__ == "__main__":
    main()
