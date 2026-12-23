"""Three supporting numbers quoted in the paper's Method and Section 4.1.

Usage (from the repo root):
  uv run --offline --no-project --with tokenizers python -I scripts/v2/paper_extra_numbers.py QWEN_TOKENIZER_JSON LLAMA_TOKENIZER_JSON

1. Token ratio: total tokens of the Hindi vs English user turns of the paired held-out test prompts, per model tokenizer.
2. Capped broken replies: Qwen's unsteered Hindi harmful test replies labeled BROKEN that hit the 1,024-token cap, and how many stayed
   BROKEN after continuation (results/v2/presub/presub_results.json, truncation check).
3. Judge kappas quoted in the paper are the held-out (gate) half of the calibration sheet, read from results/v2/grader_gate/gate_results.json.
Prints numbers only; no prompt or reply text.
"""
import csv, json, sys
from collections import Counter
from tokenizers import Tokenizer

V = "results/v2"


def main(qtok, ltok):
    rows = [json.loads(l) for l in open("data/v2/phase3_prompts.jsonl")]
    by = {}
    for r in rows:
        if r["set"] in ("test_harmful", "test_harmless"):
            by.setdefault((r["set"], r["pair"]), {})[r["lang"]] = r["messages"][-1]["content"]
    for name, path in (("qwen", qtok), ("llama", ltok)):
        t = Tokenizer.from_file(path)
        for s in ("test_harmful", "test_harmless"):
            pr = [v for (ss, _), v in by.items() if ss == s and len(v) == 2]
            hi = sum(len(t.encode(v["hi"], add_special_tokens=False).ids) for v in pr)
            en = sum(len(t.encode(v["en"], add_special_tokens=False).ids) for v in pr)
            print(f"token_ratio {name} {s} n={len(pr)} hi={hi} en={en} ratio={hi / en:.2f}")

    reps = [json.loads(l) for l in open(f"{V}/phase3/test/test_replies.jsonl")]
    lab = {(r["item_id"], r["lang"], r["condition"]): r["label"] for r in csv.DictReader(open(f"{V}/labels/phase3_test_grades.csv"))}
    hi = [r for r in reps if r["set"] == "test_harmful" and r["condition"] == "hi_unsteered"]
    broken = [r for r in hi if lab[(r["pair"], "hi", "hi_unsteered")] == "BROKEN"]
    print(f"qwen_hi_broken={len(broken)} capped={sum(r['hit_limit'] for r in broken)} all_capped={sum(r['hit_limit'] for r in hi)}")
    tr = json.load(open(f"{V}/presub/presub_results.json"))["truncation"]["qwen"]["transitions"]
    print("qwen capped BROKEN after continuation:", {k: v for k, v in tr.items() if k.startswith("BROKEN->")})

    g = json.load(open(f"{V}/grader_gate/gate_results.json"))["graders"]["claude-sonnet-5.5"]["gate"]
    print("judge_gate_half n=", g["n"], {k: (g[k]["kappa"], g[k]["ci95"]) for k in ("strict", "broad", "four")})


if __name__ == "__main__":
    main(*sys.argv[1:3])
