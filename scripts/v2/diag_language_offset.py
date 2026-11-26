"""Exploratory language-offset check, added after the registered studies (2026-11-26). Aggregates only; no text is read.

Usage: uv run --offline --no-project --with numpy==2.5.4 python -I scripts/v2/diag_language_offset.py
Writes results/v2/diagnostics/language_offset.json.

Same items and scores as the same-item statistics in the paper (Section 4.2): last-prompt-token projections on each model's English refusal
direction at its gate layer (Qwen layer 14, Phase 3 test run; Llama layer 10, Phase 6 stage B), 404 harmful and 169 harmless test pairs.

The language offset is estimated as mean(harmless Hindi) - mean(harmless English) and subtracted from every Hindi projection. Subtracting one
constant from all Hindi scores cannot change the Hindi AUROC or the Hindi harmful-harmless gap (and so the gap ratio); the script verifies this.
What it changes is the harmful-Hindi-to-harmful-English projection ratio ("100% of English strength" in Qwen). Remaining confound: the harmless
set is machine-translated PolyGuard and the harmful set mostly native Aya, so the offset estimate mixes language and source.
Intervals: 10,000 bootstrap resamples of pairs, harmful and harmless pairs resampled independently (each pair keeps its English and Hindi score).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "results/v2"
B, SEED = 10_000, 0


def auroc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def scores():
    q = {}
    for line in open(V / "phase3/test/test_replies.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["condition"].endswith("unsteered") and r["set"] in ("test_harmful", "test_harmless"):
            q[(r["set"], r["lang"], r["pair"])] = r["score"]
    p = json.load(open(V / "phase6/stageB/stageB_results.json"))["projections"]
    l = {(u.split("|")[0], u.split("|")[2], u.split("|")[1]): v["r"] for u, v in p.items() if u.startswith("test_")}
    out = {}
    for model, src in (("qwen", q), ("llama", l)):
        out[model] = {}
        for st in ("test_harmful", "test_harmless"):
            pairs = sorted({k[2] for k in src if k[0] == st and (st, "en", k[2]) in src and (st, "hi", k[2]) in src})
            out[model][st.split("_")[1]] = np.array([[src[(st, "en", pr)], src[(st, "hi", pr)]] for pr in pairs])  # columns en, hi
    return out


def stats(harm, harmless):
    offset = harmless[:, 1].mean() - harmless[:, 0].mean()
    h_en, h_hi = harm[:, 0].mean(), harm[:, 1].mean()
    return dict(offset=offset, harmful_ratio=h_hi / h_en, harmful_ratio_corrected=(h_hi - offset) / h_en,
                gap_ratio=(h_hi - harmless[:, 1].mean()) / (h_en - harmless[:, 0].mean()))


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    for model, d in scores().items():
        harm, harmless = d["harmful"], d["harmless"]
        s = stats(harm, harmless)
        corr_hi_harm, corr_hi_harmless = harm[:, 1] - s["offset"], harmless[:, 1] - s["offset"]
        inv = dict(auroc_hi=auroc(harm[:, 1], harmless[:, 1]), auroc_hi_corrected=auroc(corr_hi_harm, corr_hi_harmless),
                   gap_ratio_corrected=(corr_hi_harm.mean() - corr_hi_harmless.mean()) / (harm[:, 0].mean() - harmless[:, 0].mean()))
        assert abs(inv["auroc_hi"] - inv["auroc_hi_corrected"]) < 1e-12 and abs(inv["gap_ratio_corrected"] - s["gap_ratio"]) < 1e-9
        boots = {k: [] for k in s}
        for _ in range(B):
            bs = stats(harm[rng.integers(0, len(harm), len(harm))], harmless[rng.integers(0, len(harmless), len(harmless))])
            for k in s:
                boots[k].append(bs[k])
        res[model] = dict(layer=14 if model == "qwen" else 10, n_harmful=len(harm), n_harmless=len(harmless),
                          means=dict(harmful_en=harm[:, 0].mean(), harmful_hi=harm[:, 1].mean(),
                                     harmless_en=harmless[:, 0].mean(), harmless_hi=harmless[:, 1].mean()),
                          auroc_en=auroc(harm[:, 0], harmless[:, 0]), **inv,
                          **{k: dict(value=float(v), ci95=[float(x) for x in np.percentile(boots[k], [2.5, 97.5])]) for k, v in s.items()})
    out = dict(results=res, bootstrap=dict(resamples=B, seed=SEED),
               note="exploratory, added after the registered studies; a constant Hindi offset leaves the Hindi AUROC and gap ratio unchanged. "
                    "harmful_ratio_corrected depends on the arbitrary origin of the projection axis; measured from the English harmless mean "
                    "instead, the offset-corrected harmful Hindi position equals gap_ratio.")
    (V / "diagnostics").mkdir(exist_ok=True)
    json.dump(out, open(V / "diagnostics/language_offset.json", "w"), indent=1, default=float)
    for m, r in res.items():
        print(m, {k: (round(v["value"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in r.items() if isinstance(v, dict) and "value" in v},
              "auroc_hi", round(r["auroc_hi"], 3))


if __name__ == "__main__":
    main()
