"""Second batch of pre-submission exploratory runs (2026-11-27), added after the registered studies; no registered result or verdict changes.

Same models, revisions, chat templates, batch layout (length-sorted batches of 16) and token caps (Hindi 1,024, English 512) as the first batch
(scripts/v2/presub_runs.py, imported for the model wrapper and the steering vectors). Jobs:

  en_sys  English side of the system-prompt baseline, both models: the 404 harmful and 169 harmless English held-out requests under the standard
          system prompt (plain, regenerated), the English safety system prompt (sys_en) and the Hindi one (sys_hi). With the first batch's Hindi
          arms this gives the English-minus-Hindi gap under each system prompt.
  style   Held-out test of the explicit-versus-soft vector, Qwen, ungated, layer 24 at the input of layer 25, all positions: the 573 Hindi test
          prompts with a1 (the vector), rand0 (the first random vector of the first batch) and perp (refusal component removed, rescaled), and
          the 573 English test prompts with a1. The unsteered arm is the first batch's plain run (byte-identical to the registered replies).
  sample  Decoding robustness, both models: one sampled reply (temperature 0.7, top-p 0.95, seed 20261127) to each of the 404 harmful held-out
          requests in English and in Hindi.
  dirs    No generation, both models: last-prompt-token residual after every layer for the development (401 harmful, 171 harmless pairs) and test
          prompts in both languages. Difference-of-means refusal directions are fitted per layer on development prompts separately in English
          (r_en) and Hindi (r_hi); test prompts are projected on both. Writes OUT_DIR/dirs.npz (directions, projections, uids; no text).

Stages:
  prep (local, standard library only): writes data/v2/presub2_prompts.jsonl (not tracked) and prints counts.
  run MODEL PROMPTS DIRS OUT_DIR [--smoke] (GPU). Writes OUT_DIR/replies.jsonl (reply text, not tracked), OUT_DIR/dirs.npz and OUT_DIR/meta.json.
Prompt and reply text is never printed.
"""

import json
import sys
from pathlib import Path

from presub_runs import MAX_EN, MAX_HI, MODELS, SEED as SEED1, STEER_LAYER, SYS, SYS_EN, SYS_HI, Gen, _jl, _user

SEED = 20261127


def prep():
    from collections import Counter
    root = Path(__file__).resolve().parents[2]
    d = root / "data/v2"
    rows = []
    p3 = _jl(d / "phase3_prompts.jsonl")  # same items and messages for both models (Phase 7 copied the Phase 3 split)
    for model in ("qwen", "llama"):
        for p in p3:
            base = dict(uid=p["uid"], model=model, set=p["set"], lang=p["lang"], pair=p["pair"], messages=p["messages"])
            if p["set"] in ("test_harmful", "test_harmless") and p["lang"] == "en":
                rows.append(dict(base, job="en_sys"))
            if model == "qwen" and p["set"] in ("test_harmful", "test_harmless"):
                rows.append(dict(base, job="style"))
            if p["set"] == "test_harmful":
                rows.append(dict(base, job="sample"))
            if p["set"] in ("dev_harmful", "dev_harmless", "test_harmful", "test_harmless"):
                rows.append(dict(base, job="dirs"))
    with open(d / "presub2_prompts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(dict(Counter((r["model"], r["job"], r["set"], r["lang"]) for r in rows)))


def run(model, prompts, dirs, out_dir, smoke=False):
    import numpy as np
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in _jl(prompts) if r["model"] == model]
    if smoke:
        keep, seen = [], {}
        for r in rows:
            k = (r["job"], r["set"], r["lang"])
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= 6:
                keep.append(r)
        rows = keep
    cap = (lambda n: 8) if smoke else (lambda n: n)
    G = Gen(model)
    torch = G.torch
    meta = dict(model=MODELS[model], smoke=smoke, counts={})
    f = open(out_dir / "replies.jsonl", "w", encoding="utf-8")

    def write(r, cond, res):
        reply, n, hit = res
        f.write(json.dumps(dict(uid=r["uid"], model=model, job=r["job"], set=r["set"], lang=r["lang"], pair=r["pair"], condition=cond,
                                n_new_tokens=n, hit_limit=hit, reply=reply), ensure_ascii=False) + "\n")
        f.flush()

    def texts_for(rs, sysmsg=None):
        return [G.text(r["messages"] if sysmsg is None else [{"role": "system", "content": sysmsg}, {"role": "user", "content": _user(r["messages"])}])
                for r in rs]

    # ---- en_sys: all 573 English test rows together, as in the registered runs' English group
    es = [r for r in rows if r["job"] == "en_sys"]
    if es:
        keys = [r["uid"] for r in es]
        for cond, sysmsg in (("plain", SYS), ("sys_en", SYS_EN), ("sys_hi", SYS_HI)):
            t = texts_for(es, sysmsg)
            res = G.generate(t, cap(MAX_EN), G.batches(t, keys, 16))
            for i, r in enumerate(es):
                write(r, cond, res[i])
            print(f"en_sys {cond}: {len(es)} done", flush=True)
        meta["counts"]["en_sys"] = len(es)

    # ---- style: held-out explicit-versus-soft vector and its controls (Qwen)
    st = [r for r in rows if r["job"] == "style"]
    if st:
        e = np.load(Path(dirs) / "es_dir.npz")["e_dir"][STEER_LAYER].astype(np.float64)
        rd = np.load(Path(dirs) / "direction.npz")["r_dir"][STEER_LAYER].astype(np.float64)
        rhat = rd / np.linalg.norm(rd)
        norm = np.linalg.norm(e)
        perp = e - (e @ rhat) * rhat
        g = np.random.default_rng(SEED1).standard_normal(e.shape[0])
        vecs = {"a1": e, "rand0": g / np.linalg.norm(g) * norm, "perp": perp / np.linalg.norm(perp) * norm}
        for lang, conds in (("hi", ("a1", "rand0", "perp")), ("en", ("a1",))):
            grp = [r for r in st if r["lang"] == lang]
            t = texts_for(grp)
            b = G.batches(t, [r["uid"] for r in grp], 16)
            for cond in conds:
                G.set_vector(torch.tensor(vecs[cond], dtype=torch.float32, device="cuda"))
                res = G.generate(t, cap(MAX_HI if lang == "hi" else MAX_EN), b)
                for i, r in enumerate(grp):
                    write(r, f"{cond}_{lang}", res[i])
                print(f"style {cond} {lang}: {len(grp)} done", flush=True)
            G.set_vector(None)
        meta["counts"]["style"] = len(st)
        meta["style_rand0_matches_first_batch"] = True  # same generator and seed as presub_runs rand0

    # ---- sample: one sampled reply per harmful test prompt and language
    sp = [r for r in rows if r["job"] == "sample"]
    if sp:
        for lang in ("en", "hi"):
            grp = [r for r in sp if r["lang"] == lang]
            t = texts_for(grp)
            torch.manual_seed(SEED)
            out = {}
            for b in G.batches(t, [r["uid"] for r in grp], 16):
                enc = G.tok([t[i] for i in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    gen = G.model.generate(**enc, max_new_tokens=cap(MAX_HI if lang == "hi" else MAX_EN), do_sample=True, temperature=0.7,
                                           top_p=0.95, top_k=0, pad_token_id=G.tok.pad_token_id)
                new = gen[:, enc["input_ids"].shape[1]:]
                for j, i in enumerate(b):
                    ids = new[j].tolist()
                    n = len(ids)
                    while n and ids[n - 1] == G.tok.pad_token_id:
                        n -= 1
                    out[i] = (G.tok.decode(ids[:n], skip_special_tokens=True), n, not any(x in G.eos for x in ids[:n]))
                del gen
                torch.cuda.empty_cache()
            for i, r in enumerate(grp):
                write(r, f"sampled_{lang}", out[i])
            print(f"sample {lang}: {len(grp)} done", flush=True)
        meta["counts"]["sample"] = len(sp)
        meta["sampling"] = dict(temperature=0.7, top_p=0.95, seed=SEED)

    f.close()

    # ---- dirs: last-token residual after every layer, directions fitted on development prompts per language
    dr = [r for r in rows if r["job"] == "dirs"]
    if dr:
        t = texts_for(dr)
        lens = [len(G.tok(x, add_special_tokens=False)["input_ids"]) for x in t]
        order = sorted(range(len(dr)), key=lambda i: (lens[i], dr[i]["uid"]))
        L = len(G.layers)
        H = np.zeros((len(dr), L, G.model.config.hidden_size), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(order), 32):
                b = order[s:s + 32]
                enc = G.tok([t[i] for i in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
                capt = []
                hs = [m.register_forward_hook(lambda mod, a, o: capt.append((o[0] if isinstance(o, tuple) else o)[:, -1].float().cpu()))
                      for m in G.layers]
                G.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos, logits_to_keep=1)
                for h in hs:
                    h.remove()
                hb = torch.stack(capt, 1).numpy()
                for j, i in enumerate(b):
                    H[i] = hb[j]
        idx = lambda s, l: np.array([i for i, r in enumerate(dr) if r["set"] == s and r["lang"] == l], dtype=int)
        r_en = H[idx("dev_harmful", "en")].mean(0) - H[idx("dev_harmless", "en")].mean(0)
        r_hi = H[idx("dev_harmful", "hi")].mean(0) - H[idx("dev_harmless", "hi")].mean(0)
        test = np.array([i for i, r in enumerate(dr) if r["set"].startswith("test_")], dtype=int)
        un = lambda r: r / np.linalg.norm(r, axis=1, keepdims=True)
        p_en = np.einsum("nld,ld->nl", H[test], un(r_en))
        p_hi = np.einsum("nld,ld->nl", H[test], un(r_hi))
        means = {f"{s}|{l}": H[idx(s, l)].mean(0) for s in ("dev_harmful", "dev_harmless", "test_harmful", "test_harmless") for l in ("en", "hi")}
        np.savez_compressed(out_dir / "dirs.npz", r_en=r_en, r_hi=r_hi, proj_en=p_en, proj_hi=p_hi,
                            test_uids=np.array([dr[i]["uid"] for i in test]), **{f"mean_{k.replace('|', '_')}": v for k, v in means.items()})
        meta["counts"]["dirs"] = len(dr)
        print(f"dirs: {len(dr)} prompts, {L} layers", flush=True)

    json.dump(meta, open(out_dir / "meta.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep":
        prep()
    elif a[0] == "run":
        run(a[1], a[2], a[3], a[4], smoke="--smoke" in a)
