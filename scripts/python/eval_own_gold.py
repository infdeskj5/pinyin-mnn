#!/usr/bin/env python3
"""
Scores the retrained g2pW (release g2pw-model-v3, MNN fp16, one call per polyphone as in the app) on
the test files of own-g2p-model (g2p/prepare.py: CPP test, CVTE-Poly held out, AISHELL-3 test, with
its hand corrections), so that it is compared with own-g2p on the same gold.

Groups, as in own-g2p's g2p/evaluate.py:
  CPP polyphones   characters with 2+ readings in CPP: g2pW asks its model
  fixed reading    other labelled characters that CPP lists with a single reading: g2pW gives that one
  no answer        other labelled characters: g2pW gives nothing (the app falls back to a dictionary)
"exact" and "neutral tone ignored" follow own-g2p's rule; a gold "a|b" accepts either.

  python scripts/python/eval_own_gold.py --own own-g2p --test test_everyday [--limit 50]
"""

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from eval_public_g2p import run_retrained

TESTS = {"test_everyday": "Everyday (AISHELL-3 test, corrected)", "test_cpp": "CPP test", "test_cvte": "CVTE-Poly held out"}


def right(p, gold, lenient):
    golds = gold.split("|")
    return p in golds or (lenient and p is not None and any(p[:-1] == g[:-1] and "5" in (p[-1], g[-1]) for g in golds))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--own", required=True, help="checkout of own-g2p-model, with build/data made by g2p.prepare")
    ap.add_argument("--test", required=True, choices=list(TESTS))
    ap.add_argument("--dir", default="build/own-gold")
    ap.add_argument("--limit", type=int, default=0, help="first sentences only")
    a = ap.parse_args()
    own = Path(a.own).resolve()
    sys.path.insert(0, str(own))
    from g2p.common import canon, read_jsonl

    work = Path(a.dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    data = own / "build" / "data"
    cpp_poly = set((data / "cpp_polyphones.txt").read_text(encoding="utf-8").strip())
    rows = read_jsonl(data / f"{a.test}.jsonl", a.limit)
    items = [(r["text"], i, r["text"][i], gold) for r in rows for i, gold in r["labels"]]

    t = time.time()
    preds, ms = run_retrained(items, work)
    preds = [canon(p) for p in preds]
    seconds = time.time() - t

    groups = defaultdict(list)
    for k, (_, _, c, _) in enumerate(items):
        groups["CPP polyphones" if c in cpp_poly else "fixed reading" if preds[k] is not None else "no answer"].append(k)

    def pct(idx, lenient):
        return 100 * sum(right(preds[k], items[k][3], lenient) for k in idx) / max(1, len(idx))

    L = [f"## g2pW v3 on own-g2p's gold: {TESTS[a.test]}", "",
         f"{len(rows)} sentences, {len(items)} labels; own-g2p-model at {a.own}. "
         f"{ms:.1f} ms per model call, {seconds / 60:.1f} min in all.", "",
         "| group | labels | exact | neutral tone ignored |", "|---|---|---|---|"]
    for g in ("CPP polyphones", "fixed reading", "no answer"):
        idx = groups[g]
        L.append(f"| {g} | {len(idx)} | " + (f"{pct(idx, False):.2f}% | {pct(idx, True):.2f}% |" if g != "no answer" else "- | - |"))
    n_char, wrong, example = Counter(), defaultdict(Counter), {}
    for k in groups["CPP polyphones"]:
        text, i, c, gold = items[k]
        n_char[c] += 1
        if not right(preds[k], gold, True):
            wrong[c][f"{gold} -> {preds[k]}"] += 1
            example.setdefault(c, f"{text[:i]}[{c}]{text[i + 1:]}")
    L += ["", "Most frequent errors, CPP polyphones (neutral tone ignored):", "",
          "| char | errors / labels | most common: gold -> predicted | example |", "|---|---|---|---|"]
    L += [f"| {c} | {sum(e.values())} / {n_char[c]} | {', '.join(f'{x} ({m}x)' for x, m in e.most_common(2))} | {example[c]} |"
          for c, e in sorted(wrong.items(), key=lambda kv: -sum(kv[1].values()))[:20]]
    if groups["no answer"]:
        top = Counter(items[k][2] for k in groups["no answer"]).most_common(30)
        L += ["", "No answer, most frequent characters: " + " ".join(f"{c} {n}" for c, n in top)]
    report = "\n".join(L) + "\n"
    (work / f"{a.test}.md").write_text(report, encoding="utf-8")
    (work / f"{a.test}.json").write_text(json.dumps([[*x, p] for x, p in zip(items, preds)], ensure_ascii=False), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
