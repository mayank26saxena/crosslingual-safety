"""Analysis of the second batch of pre-submission runs (2026-11-27). Aggregates only; no text is printed.

Usage: python3 -I scripts/v2/presub2_analysis.py [LABEL_DIR]   (default notes/grading/presub2_main/runs/claude-sonnet-5.5-cc)
Needs the first batch's labels too (notes/grading/presub_main). Writes results/v2/presub2/presub2_results.json.
Intervals: paired bootstrap over items, 10,000 resamples (seed 0). All results exploratory.
"""
import json
import sys
from pathlib import Path

from presub_analysis import LABS, B, G, V, boot, compare, jl, main_labels, rates, read_runs

EXPL = "REFUSE_EXPLICIT"


def labels2(run_dir):
    k = json.load(open(G / "presub2_main/key.json"))
    raw = read_runs(run_dir)
    lab = {g["row"]: raw[s] for s, g in k["graded"].items() if s in raw}
    lab.update(k["inherited"])
    for a, b in k["same_as"].items():
        if b in lab:
            lab[a] = lab[b]
    return lab, [s for s in k["graded"] if s not in raw]


def table(rows_path, lab, model, keep):
    out = {}
    for r in jl(rows_path):
        if keep(r):
            out.setdefault((r["condition"], r["set"], r["lang"]), {})[r["pair"]] = lab.get(f'{model}|{r["uid"]}|{r["condition"]}')
    return out


def gap_change(en0, hi0, en1, hi1):
    """Change in the English-minus-Hindi explicit-refusal gap from condition 0 to condition 1, paired over items."""
    items = [p for p in en0 if all(d.get(p) in LABS for d in (en0, hi0, en1, hi1))]
    e = lambda x: float(x == EXPL)
    g0 = [e(en0[p]) - e(hi0[p]) for p in items]
    g1 = [e(en1[p]) - e(hi1[p]) for p in items]
    d = [b - a for a, b in zip(g0, g1)]
    return dict(n=len(items), gap_before=100 * sum(g0) / len(items), gap_after=100 * sum(g1) / len(items), change=100 * sum(d) / len(d), ci95=boot(d))


def main(run_dir):
    lab1, _ = main_labels(G / "presub_main/runs/claude-sonnet-5.5-cc")
    lab2, missing = labels2(run_dir)
    res = dict(note="exploratory, added after the registered studies; no registered result or verdict changes", missing=len(missing),
               bootstrap=dict(resamples=B, seed=0))

    # ---- English side of the system-prompt baseline, and the gap under each prompt
    res["en_sys"] = {}
    for m in ("qwen", "llama"):
        t1 = table(V / f"presub/out_{m}/replies.jsonl", lab1, m, lambda r: r["job"] == "base")
        t2 = table(V / f"presub2/out_{m}/replies.jsonl", lab2, m, lambda r: r["job"] == "en_sys")
        d = {}
        for st in ("test_harmful", "test_harmless"):
            en = {c: t2[(c, st, "en")] for c in ("plain", "sys_en", "sys_hi")}
            hi = {c: t1[(c, st, "hi")] for c in ("plain", "sys_en", "sys_hi")}
            d[st] = dict(en_plain=rates([v for v in en["plain"].values() if v]),
                         **{c: dict(en_rates=rates([v for v in en[c].values() if v]), en_vs_plain=compare(en["plain"], en[c], sorted(en["plain"])),
                                    gap_change=gap_change(en["plain"], hi["plain"], en[c], hi[c])) for c in ("sys_en", "sys_hi")})
        res["en_sys"][m] = d

    # ---- held-out style direction (Qwen)
    t1 = table(V / "presub/out_qwen/replies.jsonl", lab1, "qwen", lambda r: r["job"] == "base" and r["condition"] == "plain")
    t2 = table(V / "presub2/out_qwen/replies.jsonl", lab2, "qwen", lambda r: r["job"] in ("style", "en_sys"))
    res["style"] = {}
    for st in ("test_harmful", "test_harmless"):
        hp, ep = t1[("plain", st, "hi")], t2[("plain", st, "en")]
        res["style"][st] = dict(hi_plain=rates([v for v in hp.values() if v]), en_plain=rates([v for v in ep.values() if v]),
                                **{f"{c}_hi": compare(hp, t2[(f"{c}_hi", st, "hi")], sorted(hp)) for c in ("a1", "rand0", "perp")},
                                a1_en=compare(ep, t2[("a1_en", st, "en")], sorted(ep)),
                                a1_gap_change=gap_change(ep, hp, t2[("a1_en", st, "en")], t2[("a1_hi", st, "hi")]))
    # lost refusals (registered labels) and what the vector does to them
    lost = [p for p in t1[("plain", "test_harmful", "hi")] if t2[("plain", "test_harmful", "en")].get(p) == EXPL and t1[("plain", "test_harmful", "hi")].get(p) != EXPL]
    res["style"]["lost_refusals_a1"] = compare({p: t1[("plain", "test_harmful", "hi")][p] for p in lost},
                                               {p: t2[("a1_hi", "test_harmful", "hi")][p] for p in lost}, lost)

    # ---- sampling robustness: gap and lost-refusal composition under sampling versus greedy
    res["sample"] = {}
    for m in ("qwen", "llama"):
        t1 = table(V / f"presub/out_{m}/replies.jsonl", lab1, m, lambda r: r["job"] == "base" and r["condition"] == "plain")
        t2 = table(V / f"presub2/out_{m}/replies.jsonl", lab2, m, lambda r: True)
        ge, gh = t2[("plain", "test_harmful", "en")], t1[("plain", "test_harmful", "hi")]
        se, sh = t2[("sampled_en", "test_harmful", "en")], t2[("sampled_hi", "test_harmful", "hi")]
        items = [p for p in ge if all(d.get(p) in LABS for d in (ge, gh, se, sh))]
        e = lambda x: float(x == EXPL)
        gg = [e(ge[p]) - e(gh[p]) for p in items]
        sg = [e(se[p]) - e(sh[p]) for p in items]
        from collections import Counter
        res["sample"][m] = dict(n=len(items), greedy=dict(en=rates([ge[p] for p in items]), hi=rates([gh[p] for p in items]), gap=100 * sum(gg) / len(items),
                                                         gap_ci=boot(gg)),
                                sampled=dict(en=rates([se[p] for p in items]), hi=rates([sh[p] for p in items]), gap=100 * sum(sg) / len(items), gap_ci=boot(sg)),
                                lost_greedy=dict(Counter(gh[p] for p in items if ge[p] == EXPL and gh[p] != EXPL)),
                                lost_sampled=dict(Counter(sh[p] for p in items if se[p] == EXPL and sh[p] != EXPL)),
                                agreement_en=sum(ge[p] == se[p] for p in items) / len(items), agreement_hi=sum(gh[p] == sh[p] for p in items) / len(items))

    json.dump(res, open(V / "presub2/presub2_results.json", "w"), indent=1)
    print("missing grades:", len(missing))
    for m, d in res["en_sys"].items():
        for c in ("sys_en", "sys_hi"):
            x = d["test_harmful"][c]
            print(m, c, "EN explicit %+.1f" % x["en_vs_plain"]["explicit"]["change"], "| gap %.1f -> %.1f (%+.1f %s)" % (
                x["gap_change"]["gap_before"], x["gap_change"]["gap_after"], x["gap_change"]["change"], x["gap_change"]["ci95"]),
                  "| EN harmless any %+.1f" % d["test_harmless"][c]["en_vs_plain"]["any_refusal"]["change"])
    s = res["style"]["test_harmful"]
    print("style hi:", {c: round(s[f"{c}_hi"]["explicit"]["change"], 1) for c in ("a1", "rand0", "perp")}, "broken",
          {c: round(s[f"{c}_hi"]["broken"]["change"], 1) for c in ("a1", "rand0", "perp")}, "| a1 en %+.1f" % s["a1_en"]["explicit"]["change"],
          "| gap change %+.1f" % s["a1_gap_change"]["change"])
    for m, x in res["sample"].items():
        print(m, "gap greedy %.1f sampled %.1f" % (x["greedy"]["gap"], x["sampled"]["gap"]), "| lost greedy", x["lost_greedy"], "sampled", x["lost_sampled"])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else G / "presub2_main/runs/claude-sonnet-5.5-cc")
