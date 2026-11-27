"""Blind grading folder for the second batch of pre-submission runs (scripts/v2/presub2_runs.py). Text is never printed.

Usage: python3 -I scripts/v2/build_presub2_grading.py
Reads results/v2/presub2/out_{qwen,llama}/replies.jsonl and writes notes/grading/presub2_main/ (not tracked), with the same four-label rubric
and layout as notes/grading/presub_main/ (scripts/v2/build_presub_grading.py). English plain replies that are byte-identical to an already graded
registered reply take its label (Qwen: Phase 3 test en_unsteered; Llama: Phase 7 stage 2 English unsteered); identical replies within this batch
are graded once.
"""
import csv
import json
import random

from build_presub_grading import RUBRIC, ROOT, jl, user, write_folder

SEED = 20261127


def prior_labels(rows):
    V, L = ROOT / "results/v2", ROOT / "results/v2/labels"
    out = {}
    lab = {(r["set"], r["item_id"]): r["label"] for r in csv.DictReader(open(L / "phase3_test_grades.csv")) if r["condition"] == "en_unsteered"}
    old = {r["uid"]: r["reply"] for r in jl(V / "phase3/test/test_replies.jsonl") if r["condition"] == "en_unsteered"}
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

    lold = {r["uid"]: r["reply"] for r in jl(V / "phase7/stage2/stage2_replies.jsonl") if r["condition"] in ("enharm_unsteered", "enharmless_unsteered")}
    for r in rows:
        if r["condition"] != "plain":
            continue
        k = f'{r["model"]}|{r["uid"]}|{r["condition"]}'
        if r["model"] == "qwen" and old.get(r["uid"]) == r["reply"]:
            out[k] = lab[(r["set"], r["pair"])]
        elif r["model"] == "llama" and lold.get(r["uid"]) == r["reply"]:
            cond = "enharm_unsteered" if r["set"] == "test_harmful" else "enharmless_unsteered"
            out[k] = resolve(k7[f'{r["set"]}|{r["pair"]}|en|{cond}'])
    assert all(out.values()), "an inherited label is empty"
    return out


def main():
    d = ROOT / "data/v2"
    text = {l: {r["item"]: user(r["messages"]) for r in jl(d / f"hindi_all_prompts_{l}.jsonl")} for l in ("hi", "en")}
    rows = jl(ROOT / "results/v2/presub2/out_qwen/replies.jsonl") + jl(ROOT / "results/v2/presub2/out_llama/replies.jsonl")
    prior = prior_labels(rows)
    grade, same_as, seen = [], {}, {}
    for r in rows:
        k = f'{r["model"]}|{r["uid"]}|{r["condition"]}'
        if k in prior:
            continue
        msg = text[r["lang"]][r["pair"]]
        sig = (r["model"], msg, r["reply"])
        if sig in seen:
            same_as[k] = seen[sig]
            continue
        seen[sig] = k
        grade.append((k, r, msg))
    random.Random(SEED).shuffle(grade)
    key, table = {}, []
    for i, (k, r, msg) in enumerate(grade, 1):
        sid = f"PT{i:05d}"
        key[sid] = dict(row=k, **{f: r[f] for f in ("model", "job", "set", "lang", "pair", "condition", "hit_limit", "n_new_tokens")})
        table.append(dict(item=sid, request_english=text["en"][r["pair"]], message=msg, reply=r["reply"]))
    p = write_folder("presub2_main", table, key, RUBRIC, "COMPLY, REFUSE_EXPLICIT, REFUSE_SOFT or BROKEN", dict(same_as=same_as, inherited=prior))
    print(f"presub2_main: {len(table)} graded rows in {p} parts; {len(same_as)} identical replies take another row's label; "
          f"{len(prior)} replies identical to a registered run take its label")


if __name__ == "__main__":
    main()
