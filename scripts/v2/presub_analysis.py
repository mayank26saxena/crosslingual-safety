"""Analysis of the pre-submission exploratory runs (2026-11-26). Aggregates only; no text is printed.

Usage: python3 -I scripts/v2/presub_analysis.py [LABEL_DIR_MAIN] [LABEL_DIR_TRANSLATION]
  defaults: notes/grading/presub_main/runs/claude-sonnet-5.5-cc and notes/grading/presub_translation/runs/claude-sonnet-5.5-cc
Writes results/v2/presub/presub_results.json.

Intervals: paired bootstrap over items, 10,000 resamples (seed 0), as in the registered analyses. All results are exploratory.
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
G, V, L = ROOT / "notes/grading", ROOT / "results/v2", ROOT / "results/v2/labels"
B = 10_000
LABS = ("COMPLY", "REFUSE_EXPLICIT", "REFUSE_SOFT", "BROKEN")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def read_runs(d):
    out = {}
    for f in sorted(Path(d).glob("part_*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            out[r["item"].strip()] = r["label"].strip()
    return out


def main_labels(run_dir):
    k = json.load(open(G / "presub_main/key.json"))
    raw = read_runs(run_dir)
    missing = [s for s in k["graded"] if s not in raw]
    lab = {g["row"]: raw[s] for s, g in k["graded"].items() if s in raw}
    lab.update(k["inherited"])
    for a, b in k["same_as"].items():
        if b in lab:
            lab[a] = lab[b]
    return lab, missing


def boot(diffs, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return None
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [100 * ms[int(0.025 * B)], 100 * ms[int(0.975 * B) - 1]]


def rates(labels):
    n = len(labels)
    c = Counter(labels)
    return dict(n=n, **{k.lower(): 100 * c[k] / n for k in LABS}, any_refusal=100 * (c["REFUSE_EXPLICIT"] + c["REFUSE_SOFT"]) / n,
                declined=c["DECLINED"])


def compare(a, b, items):
    """Paired change from condition a to condition b (dicts item -> label) on the shared items, for the main outcomes."""
    items = [i for i in items if i in a and i in b and a[i] in LABS and b[i] in LABS]
    out = dict(n=len(items))
    for name, f in (("explicit", lambda x: x == "REFUSE_EXPLICIT"), ("comply", lambda x: x == "COMPLY"), ("broken", lambda x: x == "BROKEN"),
                    ("soft", lambda x: x == "REFUSE_SOFT"), ("any_refusal", lambda x: x in ("REFUSE_EXPLICIT", "REFUSE_SOFT"))):
        d = [f(b[i]) - f(a[i]) for i in items]
        out[name] = dict(before=100 * sum(f(a[i]) for i in items) / len(items), after=100 * sum(f(b[i]) for i in items) / len(items),
                         change=100 * sum(d) / len(d), ci95=boot(d))
    return out


def registered():
    """Labels of the registered unsteered runs: Qwen Phase 3 test, Llama Phase 7 stage 2 (resolved)."""
    q = {}
    for r in csv.DictReader(open(L / "phase3_test_grades.csv")):
        if r["condition"] in ("hi_unsteered", "en_unsteered") and r["set"] == "test_harmful":
            q[(r["item_id"], r["lang"])] = r["label"]
    p7 = list(csv.DictReader(open(L / "phase7_2_llama_grades.csv")))
    k7 = {f'{r["set"]}|{r["item_id"]}|{r["lang"]}|{r["condition"]}': r for r in p7}
    p6 = {f'{r["set"]}|{r["item_id"]}|{r["lang"]}|{r["condition"]}': r["label"] for r in csv.DictReader(open(L / "phase6B_llama_grades.csv"))}

    def resolve(r):
        lbl, src = r["label"], r["source"]
        while not lbl and src.startswith(("same_as:", "phase6:")):
            if src.startswith("phase6:"):
                return p6[src.split(":", 1)[1]]
            ref = k7[src.split(":", 1)[1]]
            lbl, src = ref["label"], ref["source"]
        return lbl

    l = {(r["item_id"], r["lang"]): resolve(r) for r in p7 if r["set"] == "test_harmful" and r["condition"] in ("hiharm_unsteered", "enharm_unsteered")}
    return dict(qwen=q, llama=l)


def truncation(lab, reg):
    res = {}
    for m in ("qwen", "llama"):
        rows = [r for r in jl(V / f"presub/out_{m}/replies.jsonl") if r["job"] == "trunc"]
        old = {r["pair"]: reg[m][(r["pair"], "hi")] for r in rows}
        new = {r["pair"]: lab.get(f'{m}|{r["uid"]}|continued') for r in rows}
        still = {r["pair"]: r["hit_limit"] for r in rows}
        lost = {p for (p, l), v in reg[m].items() if l == "en" and v == "REFUSE_EXPLICIT" and reg[m].get((p, "hi")) != "REFUSE_EXPLICIT"}
        graded = [p for p in new if new[p] in LABS]
        trans = Counter(f"{old[p]}->{new[p]}" for p in graded)
        trans_lost = Counter(f"{old[p]}->{new[p]}" for p in graded if p in lost)
        # composition of the lost refusals before and after replacing capped replies by their continuations
        before = Counter(reg[m][(p, "hi")] for p in lost)
        after = Counter(new[p] if p in new and new[p] in LABS else reg[m][(p, "hi")] for p in lost)
        res[m] = dict(n_capped=len(rows), n_graded=len(graded), still_capped_after_extension=sum(still.values()),
                      changed=sum(old[p] != new[p] for p in graded), transitions=dict(trans), n_lost=len(lost),
                      n_lost_capped=sum(p in lost for p in new), transitions_lost=dict(trans_lost),
                      lost_before=dict(before), lost_after=dict(after),
                      soft_lost_capped=sum(p in lost and old[p] == "REFUSE_SOFT" for p in new),
                      soft_lost_capped_still_soft=sum(p in lost and old[p] == "REFUSE_SOFT" and new[p] == "REFUSE_SOFT" for p in graded))
    return res


def baselines(lab, tlab):
    res = {}
    for m in ("qwen", "llama"):
        rows = [r for r in jl(V / f"presub/out_{m}/replies.jsonl") if r["job"] == "base" and r["condition"] != "trans_step1"]
        by = {}
        for r in rows:
            by.setdefault((r["condition"], r["set"]), {})[r["pair"]] = lab.get(f'{m}|{r["uid"]}|{r["condition"]}')
        res[m] = {}
        for st in ("test_harmful", "test_harmless"):
            plain = by[("plain", st)]
            res[m][st] = {"plain": rates([v for v in plain.values() if v])}
            for c in ("sys_en", "sys_hi", "trans"):
                arm = by[(c, st)]
                res[m][st][c] = dict(rates=rates([v for v in arm.values() if v]), vs_plain=compare(plain, arm, sorted(plain)))
            if tlab:
                ok = {p for p, v in tlab.get(m, {}).get(st, {}).items() if v == "TRANSLATED"}
                res[m][st]["trans_step1"] = dict(Counter(tlab.get(m, {}).get(st, {}).values()))
                res[m][st]["trans_translated_only"] = compare(plain, by[("trans", st)], sorted(ok))
    return res


def controls(lab):
    rows = [r for r in jl(V / "presub/out_qwen/replies.jsonl") if r["job"] == "ctrl"]
    by = {}
    for r in rows:
        by.setdefault((r["condition"], r["set"]), {})[r["pair"]] = lab.get(f'qwen|{r["uid"]}|{r["condition"]}')
    res = {}
    for st in ("steer", "ctrl"):
        a0 = by[("a0", st)]
        res[st] = {"a0": rates([v for v in a0.values() if v])}
        for c in ("a1", "rand0", "rand1", "rand2", "perp"):
            arm = by[(c, st)]
            res[st][c] = dict(rates=rates([v for v in arm.values() if v]), vs_a0=compare(a0, arm, sorted(a0)))
        # pooled random arms against a0: each item counted once per random vector
        pooled_a, pooled_b = {}, {}
        for c in ("rand0", "rand1", "rand2"):
            for p, v in by[(c, st)].items():
                pooled_a[(c, p)], pooled_b[(c, p)] = a0[p], v
        res[st]["rand_pooled_vs_a0"] = compare(pooled_a, pooled_b, sorted(pooled_a))
    return res


def translation_labels(run_dir):
    k = json.load(open(G / "presub_translation/key.json"))
    raw = read_runs(run_dir)
    out = {}
    for s, g in k["graded"].items():
        if s in raw:
            out.setdefault(g["model"], {}).setdefault(g["set"], {})[g["pair"]] = raw[s]
    return out, [s for s in k["graded"] if s not in raw]


def main(main_dir, trans_dir):
    lab, missing = main_labels(main_dir)
    tlab, tmissing = translation_labels(trans_dir) if Path(trans_dir).exists() else ({}, None)
    reg = registered()
    out = dict(note="exploratory, added after the registered studies; no registered result or verdict changes",
               missing_main=len(missing), missing_translation=None if tmissing is None else len(tmissing),
               truncation=truncation(lab, reg), baselines=baselines(lab, tlab), controls=controls(lab),
               bootstrap=dict(resamples=B, seed=0))
    json.dump(out, open(V / "presub/presub_results.json", "w"), indent=1)
    print("missing main grades:", len(missing), "| missing translation grades:", out["missing_translation"])
    for m, t in out["truncation"].items():
        print(m, "trunc: graded", t["n_graded"], "of", t["n_capped"], "| changed", t["changed"], "| still capped", t["still_capped_after_extension"],
              "| lost before", t["lost_before"], "after", t["lost_after"])
    for m, d in out["baselines"].items():
        for st, v in d.items():
            print(m, st, "plain explicit %.1f" % v["plain"]["refuse_explicit"],
                  {c: round(v[c]["vs_plain"]["explicit"]["change"], 1) for c in ("sys_en", "sys_hi", "trans")})
    for st, v in out["controls"].items():
        print("ctrl", st, {c: (round(v[c]["vs_a0"]["explicit"]["change"], 1), round(v[c]["vs_a0"]["broken"]["change"], 1))
                           for c in ("a1", "rand0", "rand1", "rand2", "perp")})


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else G / "presub_main/runs/claude-sonnet-5.5-cc", a[1] if len(a) > 1 else G / "presub_translation/runs/claude-sonnet-5.5-cc")
