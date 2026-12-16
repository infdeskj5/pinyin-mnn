#!/usr/bin/env python3
"""
pinyin-pro, g2pW and combinations of the two on everyday sentences (AISHELL-3 test transcripts), for
every character and not only the 623 of CPP; plus the same systems on the CPP test set.

The transcripts write what each speaker said, so the gold reading is cleaned up first:
  - a reading the dictionary (CC-CEDICT, as published with CVTE-Poly) does not list for the character
    is left out: nearly always an accent (是 si4, 成 chen2), not a choice between readings;
  - a second tone before a second or third tone also accepts the third tone (tone sandhi);
  - 一 and 不 are left out: their tone changes follow a rule, not the context.
Every system is asked for citation tones, as the app does. "neutral tone ignored" also accepts an
answer that differs from the gold only by one of them being the neutral tone (喜欢 huan1/huan5).
"""

import argparse
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from eval_g2p import fetch, load_cpp
from eval_public_g2p import AISHELL, G2PW_RAW, G2pw, canon, pairs, run_retrained

DICTIONARY = "https://raw.githubusercontent.com/NewZsh/polyphone/9fd7524e6a07e94107f681a8ba735f21df79be61/data/POLYPHONIC_CHARS.txt"
HERE = Path(__file__).resolve().parent


def table_of(path):
    d = defaultdict(set)
    for c, py in pairs(path):
        d[c].add(canon(py))
    return dict(d)


def load_everyday(work):
    """{sentence: readings}, each sentence once."""
    out = {}
    for line in fetch(AISHELL, work / "aishell3_test.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")[1].split()
        chars, pys = parts[::2], [canon(p) for p in parts[1::2]]
        if len(chars) == len(pys) and all(len(c) == 1 and "一" <= c <= "鿿" for c in chars):
            out.setdefault("".join(chars), pys)
    return list(out.items())


def accepted(pys, i):
    """The gold reading at i, plus its third-tone form if a third tone there would have been said as a second."""
    py = pys[i]
    if py[-1] == "2" and i + 1 < len(pys) and pys[i + 1][-1] in "23":
        return {py, py[:-1] + "3"}
    return {py}


def pinyin_pro(texts, modules, dictionary=None):
    r = subprocess.run(["node", str(HERE.parent / "node" / "pinyin_pro_batch.js"), modules] + ([dictionary] if dictionary else []),
                       input="\n".join(texts), capture_output=True, text=True, encoding="utf-8", check=True)
    out = [json.loads(x) for x in r.stdout.splitlines()]
    assert len(out) == len(texts)
    return out


def pypinyin_readings(texts):
    from pypinyin import Style, lazy_pinyin
    out = []
    for t in texts:
        p = lazy_pinyin(t, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda x: list(x))
        out.append(p if len(p) == len(t) else [None] * len(t))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="build/public-g2p")
    ap.add_argument("--node", default="build/node", help="folder where pinyin-pro and @pinyin-pro/data are installed")
    ap.add_argument("--limit", type=int, default=0, help="about this many sentences per test set")
    ap.add_argument("--no-models", action="store_true", help="dictionary systems only")
    a = ap.parse_args()
    work = Path(a.dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cpp = table_of(fetch(G2PW_RAW + "cpp_dataset/POLYPHONIC_CHARS.txt", work / "cpp_chars.txt"))
    listed = table_of(fetch(DICTIONARY, work / "cedict_chars.txt"))
    model_chars = {c for c, r in cpp.items() if len(r) > 1}

    # items: (sentence number, index, char, accepted readings)
    sets = {}
    everyday, marked = load_everyday(work), load_cpp(work)
    if a.limit:
        everyday, marked = (x[::max(1, len(x) // a.limit)] for x in (everyday, marked))
    items, dropped = [], Counter()
    for s, (text, pys) in enumerate(everyday):
        for i, c in enumerate(text):
            if c in "一不":
                continue
            gold = accepted(pys, i) & (listed.get(c, set()) | cpp.get(c, set()))
            if gold:
                items.append((s, i, c, gold))
            else:
                dropped["in CPP, 2+ readings" if c in model_chars else "other"] += 1
    sets["everyday"] = ([t for t, _ in everyday], items)
    sets["cpp"] = ([r[0] for r in marked], [(s, r[1], r[2], {canon(r[3])}) for s, r in enumerate(marked)])

    v2 = None if a.no_models else G2pw("v2", work)
    L, dump = ["# pinyin-pro and g2pW on everyday sentences", ""], {}
    for name, (texts, items) in sets.items():
        pred = {}
        plain = pinyin_pro(texts, a.node)
        full = pinyin_pro(texts, a.node, "complete")
        pp = pypinyin_readings(texts)
        pred["pinyin-pro (as in the app)"] = [canon(plain[s]["v"][i]) for s, i, _, _ in items]
        pred["pinyin-pro + complete dictionary"] = [canon(full[s]["v"][i]) for s, i, _, _ in items]
        pred["pypinyin"] = [canon(pp[s][i]) for s, i, _, _ in items]
        groups = {
            "every character": range(len(items)),
            "CPP characters with 2+ readings": [k for k, x in enumerate(items) if x[2] in model_chars],
            "outside the 623, 2+ readings in the dictionary": [k for k, x in enumerate(items) if x[2] not in cpp and len(listed.get(x[2], ())) > 1],
        }
        if v2:
            inside = groups["CPP characters with 2+ readings"]
            rows = [(texts[items[k][0]], items[k][1], items[k][2], "") for k in inside]
            new, old = run_retrained(rows, work)[0], v2.run(rows, True)[0]
            for label, answers in (("retrained g2pW", new), ("g2pW v2", old)):
                for base, words in (("pinyin-pro (as in the app)", plain), ("pinyin-pro + complete dictionary", full)):
                    short = "pinyin-pro" if words is plain else "pinyin-pro + complete"
                    every, alone = list(pred[base]), list(pred[base])
                    for k, p in zip(inside, answers):
                        if p:
                            every[k] = canon(p)
                            if words[items[k][0]]["w"][items[k][1]] == 1:
                                alone[k] = canon(p)
                    if words is plain:
                        pred[f"{label}, {short} for the rest"] = every
                    pred[f"{label} for one-character words only, {short} for the rest"] = alone
            if name == "everyday":
                by_char = defaultdict(list)
                for k in groups["outside the 623, 2+ readings in the dictionary"]:
                    by_char[items[k][2]].append(k)
                rng = random.Random(0)
                some = sorted(k for v in by_char.values() for k in rng.sample(v, min(50, len(v))))
                answers = v2.run([(texts[items[k][0]], items[k][1], items[k][2], "") for k in some], True)[0]
                other = dict(zip(some, answers))

        def right(p, k, lenient):
            gold = items[k][3]
            return p in gold or (lenient and p is not None and any(p[:-1] == g[:-1] and "5" in (p[-1], g[-1]) for g in gold))

        def pct(p, idx, lenient=False):
            return f"{100 * sum(right(p[k], k, lenient) for k in idx) / max(1, len(idx)):.2f}%"

        L += [f"## {'Everyday sentences (AISHELL-3 test)' if name == 'everyday' else 'CPP test'}", "",
              f"{len(texts)} sentences, {len(items)} characters scored." + (f" Left out, reading not in the dictionary: {dict(dropped)}." if name == "everyday" else ""), ""]
        use = [g for g in groups if len(groups[g])] if name == "everyday" else list(groups)[:2]
        L += ["Each cell: exact / neutral tone ignored.", "", "| system | " + " | ".join(f"{g} ({len(groups[g])})" for g in use) + " |", "|---|" + "---|" * len(use)]
        L += [f"| {n} | " + " | ".join(f"{pct(p, groups[g])} / {pct(p, groups[g], True)}" for g in use) + " |" for n, p in pred.items()]
        if name == "everyday":
            if v2:
                base = pred["pinyin-pro (as in the app)"]
                L += ["", f"Outside the 623, at most 50 occurrences per character ({len(some)}): pinyin-pro {pct(base, some)} / {pct(base, some, True)}, "
                      f"g2pW v2 {pct({k: canon(p) for k, p in other.items()}, some)} / {pct({k: canon(p) for k, p in other.items()}, some, True)}."]
            for title, idx in list(groups.items())[1:]:
                for n in pred if title.startswith("CPP") else list(pred)[:2]:
                    n_char, wrong = Counter(items[k][2] for k in idx), defaultdict(Counter)
                    for k in idx:
                        if not right(pred[n][k], k, True):
                            wrong[items[k][2]][f"{'/'.join(sorted(items[k][3]))} -> {pred[n][k]}"] += 1
                    L += ["", f"### Errors, neutral tone ignored: {n}; {title}", "", "| char | errors / occurrences | most common: gold -> predicted |", "|---|---|---|"]
                    L += [f"| {c} | {sum(e.values())} / {n_char[c]} | {', '.join(f'{x} ({m}x)' for x, m in e.most_common(2))} |"
                          for c, e in sorted(wrong.items(), key=lambda kv: -sum(kv[1].values()))[:25]]
        L.append("")
        dump[name] = [[texts[s], i, c, sorted(g)] + [p[k] for p in pred.values()] for k, (s, i, c, g) in enumerate(items)
                      if name == "cpp" or c in model_chars or len(listed.get(c, ())) > 1]
        dump[name + " columns"] = ["text", "index", "char", "gold"] + list(pred)
    report = "\n".join(L) + "\n"
    (work / "everyday.md").write_text(report, encoding="utf-8")
    (work / "everyday.json").write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
