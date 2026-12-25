#!/usr/bin/env python3
"""
own-g2p-v5 with context rules, and combined with pinyin-pro as popup-ocr does, on own-g2p's test files
(same gold as eval_own_gold.py).

Systems (citation tones, as the app asks before its tone sandhi):
  v5                         own-g2p-v5 alone (int8 unless said)
  + app rules / + new rules  pinyin_rules.py after the model
  pinyin-pro                 alone, built-in dictionary or + the "modern" dictionary the app loads
  app pipeline               popup-ocr's order, with pinyin-pro's words standing in for LTP + dictionaries:
                             a one-character word that is a polyphone goes to the model, a longer word
                             takes pinyin-pro's reading; then the app rules
  v5, pinyin-pro if unsure   v5, but pinyin-pro (modern) where v5's probability is below a threshold
                             and pinyin-pro gives one of the character's readings

Everyday sentences are split by a hash of the text: rules are written from half A (and dev) only, and
half B is the unseen test. Scores: each labelled polyphone once; "overall" also counts every other
Han character of the everyday sentences against its single reading (一 and 不 left out: their tone
change is a rule). Writes report.md, plus errors and disagreement lists for A and dev.

  python scripts/python/eval_rules.py --own own-g2p --pack build/pack --node build/node --g2pw build/g2pw
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pinyin_rules

HERE = Path(__file__).resolve().parent
SETS = {"dev": "dev (CPP + CVTE-Poly dev)", "everyday_A": "Everyday, half A (rules written from it)",
        "everyday_B": "Everyday, half B (unseen)", "test_cpp": "CPP test", "test_cvte": "CVTE-Poly held out"}
AUTHOR = ("dev", "everyday_A")


def right(p, gold, lenient):
    golds = gold.split("|")
    return p in golds or (lenient and p is not None and any(p[:-1] == g[:-1] and "5" in (p[-1], g[-1]) for g in golds))


def half(text):
    return "A" if int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "B"


def pinyin_pro(texts, node, canon, dictionary=None):
    r = subprocess.run(["node", str(HERE.parent / "node" / "pinyin_pro_batch.js"), node] + ([dictionary] if dictionary else []),
                       input="\n".join(texts) + "\n", capture_output=True, text=True, encoding="utf-8", check=True)
    out = [json.loads(x) for x in r.stdout.splitlines()]
    assert len(out) == len(texts), (len(out), len(texts))
    return [([canon(p) for p in o["v"]], o["w"]) for o in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--own", required=True, help="own-g2p-model checkout with build/data")
    ap.add_argument("--pack", required=True, help="own-g2p-v5 pack (int8 and fp32 models)")
    ap.add_argument("--node", default="build/node")
    ap.add_argument("--g2pw", help="folder with eval_own_gold.py's <test>.json files (g2pW v3 readings)")
    ap.add_argument("--out", default="build/rules")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rules", default="app,new", help="rule sets that exist: app, new")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.own).resolve()))
    from g2p.common import canon, read_jsonl
    from g2p.infer import G2P

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.own) / "build" / "data"
    cpp_poly = set((data / "cpp_polyphones.txt").read_text(encoding="utf-8").strip())
    rows = {"dev": read_jsonl(data / "dev.jsonl", a.limit)}
    every = read_jsonl(data / "test_everyday.jsonl", a.limit)
    rows["everyday_A"] = [r for r in every if half(r["text"]) == "A"]
    rows["everyday_B"] = [r for r in every if half(r["text"]) == "B"]
    for t in ("test_cpp", "test_cvte"):
        rows[t] = read_jsonl(data / f"{t}.jsonl", a.limit)
    texts = {s: [r["text"] for r in v] for s, v in rows.items()}
    allt = [t for s in SETS for t in texts[s]]

    t0 = time.time()
    int8 = G2P(a.pack, "model.int8.onnx")
    table = int8.readings
    probs = dict(zip(allt, int8.probabilities_of(allt)))
    fp32 = dict(zip(allt, G2P(a.pack, "model.onnx").readings_of(allt)))
    pp = dict(zip(allt, pinyin_pro(allt, a.node, canon)))
    ppm = dict(zip(allt, pinyin_pro(allt, a.node, canon, "modern")))
    print(f"models and pinyin-pro: {time.time() - t0:.0f} s", flush=True)

    g2pw = {}
    if a.g2pw:
        for f in Path(a.g2pw).rglob("*.json"):
            for text, i, c, gold, p in json.loads(f.read_text(encoding="utf-8")):
                g2pw[text, i] = p

    v5_cache = {}

    def v5(t):
        """v5 int8's readings (a new list each call; computed once per text)."""
        if t not in v5_cache:
            p = probs[t]
            v5_cache[t] = [max(p[i], key=p[i].get) if i in p else (table[c][0] if c in table else None) for i, c in enumerate(t)]
        return list(v5_cache[t])

    def rules(r, t, which):
        return pinyin_rules.apply(t, r, which)[0]

    def pipeline(t, model):
        """popup-ocr: 1-character polyphone words -> model, longer words -> pinyin-pro (modern)."""
        lib, words = ppm[t]
        base = v5_cache[t] if t in v5_cache else v5(t)
        outp = []
        for i, c in enumerate(t):
            m = model(t, i) if words[i] == 1 and len(table.get(c, ())) > 1 else None
            outp.append(m or lib[i] or base[i])
        return outp

    def unsure(t, threshold):
        r, p, lib = v5(t), probs[t], ppm[t][0]
        for i, d in p.items():
            if max(d.values()) < threshold and lib[i] in d:
                r[i] = lib[i]
        return r

    which_new = tuple(x for x in a.rules.split(",") if x)
    systems = {
        "v5 int8": v5,
        "v5 fp32": lambda t: fp32[t],
        "v5 int8 + app rules": lambda t: rules(v5(t), t, ("app",)),
        "v5 int8 + app + new rules": lambda t: rules(v5(t), t, which_new),
        "pinyin-pro (built-in)": lambda t: pp[t][0],
        "pinyin-pro + modern": lambda t: ppm[t][0],
        "pinyin-pro + modern + app rules": lambda t: rules(ppm[t][0], t, ("app",)),
        "app pipeline, g2pW v3 (popup-ocr today)": lambda t: rules(pipeline(t, lambda t, i: g2pw.get((t, i)) if t[i] in cpp_poly else None), t, ("app",)),
        "app pipeline, v5": lambda t: rules(pipeline(t, lambda t, i: v5_cache[t][i]), t, ("app",)),
        "app pipeline, v5 + new rules": lambda t: rules(pipeline(t, lambda t, i: v5_cache[t][i]), t, which_new),
    }
    for th in (0.6, 0.8, 0.95):
        systems[f"v5, pinyin-pro if p < {th}"] = (lambda th: lambda t: unsure(t, th))(th)
    systems["v5, pinyin-pro if p < 0.8, + app + new rules"] = lambda t: rules(unsure(t, 0.8), t, which_new)
    if not g2pw:
        systems.pop("app pipeline, g2pW v3 (popup-ocr today)")

    preds = {n: {t: f(t) for t in allt} for n, f in systems.items()}

    def items(s):
        return [(r["text"], i, r["text"][i], gold) for r in rows[s] for i, gold in r["labels"]]

    def score(n, s):
        it = items(s)
        res = {}
        for g, sel in (("all", it), ("CPP", [x for x in it if x[2] in cpp_poly]), ("other", [x for x in it if x[2] not in cpp_poly])):
            if sel:
                res[g] = (len(sel), sum(right(preds[n][x[0]][x[1]], x[3], False) for x in sel),
                          sum(right(preds[n][x[0]][x[1]], x[3], True) for x in sel))
        if s.startswith("everyday"):
            n_all = wrong = wrong_len = 0
            for r in rows[s]:
                t, lab = r["text"], dict((i, g) for i, g in r["labels"])
                for i, c in enumerate(t):
                    if c in "一不":
                        continue
                    gold = lab.get(i) or (table[c][0] if len(table.get(c, ())) == 1 else None)
                    if gold is None:
                        continue
                    n_all += 1
                    p = preds[n][t][i]
                    wrong += not right(p, gold, False)
                    wrong_len += not right(p, gold, True)
            res["overall"] = (n_all, n_all - wrong, n_all - wrong_len)
        return res

    scores = {n: {s: score(n, s) for s in SETS} for n in systems}
    pc = lambda x: f"{100 * x[1] / x[0]:.2f}%"
    L = ["# own-g2p-v5 with rules and with pinyin-pro", "",
         f"own-g2p-model at `{a.own}`; rules: {', '.join(which_new)}; NEW rules: {len(pinyin_rules.NEW)} patterns.", "",
         "Each cell: exact (labels). Overall: every Han character of the sentences except 一 不, exact / neutral tone ignored, "
         "and errors per 1,000 characters (exact).", ""]
    for s, label in SETS.items():
        first = scores["v5 int8"][s]
        cols = [g for g in ("all", "CPP", "other") if g in first]
        head = "| system | " + " | ".join(f"{g} polyphones ({first[g][0]})" for g in cols)
        if "overall" in first:
            head += f" | overall ({first['overall'][0]} chars) | errors / 1,000"
        L += [f"## {label}", "", head + " |", "|---|" + "---|" * (len(cols) + (2 if "overall" in first else 0))]
        for n in systems:
            sc = scores[n][s]
            line = f"| {n} | " + " | ".join(pc(sc[g]) for g in cols)
            if "overall" in sc:
                o = sc["overall"]
                line += f" | {pc(o)} / {100 * o[2] / o[0]:.2f}% | {1000 * (o[0] - o[1]) / o[0]:.2f}"
            L.append(line + " |")
        L.append("")

    # What each rule did, by set.
    L += ["## Rules: fired / fixed / broke (labelled polyphones, after v5 int8)", "", "| rule | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
    stats = defaultdict(lambda: {s: [0, 0, 0] for s in SETS})
    examples = []
    for s in SETS:
        for r in rows[s]:
            t, lab = r["text"], dict((i, g) for i, g in r["labels"])
            _, fired = pinyin_rules.apply(t, v5(t), which_new)
            for i, old, new, name in fired:
                st = stats[name][s]
                st[0] += 1
                if i in lab:
                    st[1] += right(new, lab[i], True) and not right(old, lab[i], True)
                    st[2] += right(old, lab[i], True) and not right(new, lab[i], True)
                if s in AUTHOR and i in lab and not right(new, lab[i], True):
                    examples.append((name, s, f"{t[:i]}[{t[i]}]{t[i + 1:]}", old, new, lab[i]))
    for name in sorted(stats, key=lambda k: -sum(v[0] for v in stats[k].values())):
        L.append(f"| {name} | " + " | ".join("/".join(map(str, stats[name][s])) for s in SETS) + " |")
    L.append("")

    # Where v5 and pinyin-pro (modern) disagree, who is right, by character (authoring sets only).
    dis = defaultdict(Counter)
    for s in AUTHOR:
        for text, i, c, gold in items(s):
            m, lib, w = v5(text)[i], ppm[text][0][i], ppm[text][1][i]
            if lib is None or lib == m:
                continue
            key = (c, "word" if w > 1 else "single")
            dis[key]["v5" if right(m, gold, True) else "pinyin-pro" if right(lib, gold, True) else "neither"] += 1
    L += ["## v5 against pinyin-pro + modern where they disagree (dev + half A)", "",
          "| | v5 right | pinyin-pro right | neither |", "|---|---|---|---|"]
    for kind in ("word", "single"):
        tot = Counter()
        for (c, k), v in dis.items():
            if k == kind:
                tot.update(v)
        L.append(f"| pinyin-pro {'multi-character word' if kind == 'word' else 'one-character word'} | {tot['v5']} | {tot['pinyin-pro']} | {tot['neither']} |")
    L += ["", "Characters where pinyin-pro is right more often than v5 (dev + half A):", ""]
    better = sorted(((c, k, v) for (c, k), v in dis.items() if v["pinyin-pro"] > v["v5"]), key=lambda x: -x[2]["pinyin-pro"])
    L += ["| char | pinyin-pro word | v5 right | pinyin-pro right | neither |", "|---|---|---|---|---|"]
    L += [f"| {c} | {k} | {v['v5']} | {v['pinyin-pro']} | {v['neither']} |" for c, k, v in better[:40]]
    L.append("")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    # Lists for writing rules: v5 int8's errors and the rules' wrong answers, on dev and half A only.
    with open(out / "errors_author.tsv", "w", encoding="utf-8") as f:
        f.write("set\tchar\tgold\tv5\tp\tpinyin-pro modern\tpp word len\tcontext\n")
        for s in AUTHOR:
            for text, i, c, gold in items(s):
                m = v5(text)[i]
                if not right(m, gold, True):
                    p = probs[text].get(i, {})
                    f.write(f"{s}\t{c}\t{gold}\t{m}\t{max(p.values()) if p else 1:.3f}\t{ppm[text][0][i]}\t{ppm[text][1][i]}\t{text[:i]}[{c}]{text[i + 1:]}\n")
    with open(out / "rule_errors_author.tsv", "w", encoding="utf-8") as f:
        f.write("rule\tset\tcontext\tbefore\tafter\tgold\n")
        for e in examples:
            f.write("\t".join(e) + "\n")
    (out / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
