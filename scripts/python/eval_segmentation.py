#!/usr/bin/env python3
"""
Word splitting and small polyphone models, for the app's pinyin pipeline.

  ltp     LTP/small, the segmenter the app ships (popup-ocr release ltp-models-v2 is this revision
          exported to ONNX; LTP/small has no CRF, so the app's argmax decoding gives the same words).
          It splits the everyday sentences (AISHELL-3 test transcripts, as in eval_everyday.py) and
          three test sets with gold word boundaries, which are written to the output folder.
  report  needs node: pinyin-pro (plain and with its "modern" dictionary) splits the same gold sets,
          and both segmenters are scored against them.
  g2p     g2pM and g2pS (1M and Pro) read the everyday sentences: every character for g2pM, every
          character with 2+ readings in CPP for g2pS. Also the size of each model.

Gold word boundaries: PKU and MSR test sets of the SIGHAN 2005 bakeoff (each with its own standard),
and the test set of UD Chinese GSDSimp. Lines are cut after 。！？； so no piece is longer than LTP's
512 tokens; that changes no boundary.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from eval_g2p import fetch

SIGHAN = "http://sighan.cs.uchicago.edu/bakeoff2005/data/icwb2-data.zip"
UD = ("https://raw.githubusercontent.com/UniversalDependencies/UD_Chinese-GSDSimp/"
      "b79a1c2f7ba7f9b264808d91c6886a67b7f847a3/zh_gsdsimp-ud-test.conllu")
LTP_REPO, LTP_REVISION = "LTP/small", "dea87bf0da3c5d054bbd426a78d7fa9efd347799"
HERE = Path(__file__).resolve().parent
ENDS = "。！？；"


def han(s):
    return all("\u3400" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff" for c in s)


def pieces(words, limit=400):
    out, cur, n = [], [], 0
    for w in words:
        cur.append(w)
        n += len(w)
        if w in ENDS or n >= limit:
            out.append(cur)
            cur, n = [], 0
    return out + ([cur] if cur else [])


def gold_sets(work):
    sets = {}
    with zipfile.ZipFile(fetch(SIGHAN, work / "icwb2-data.zip")) as z:
        for name in ("pku", "msr"):
            member = next(n for n in z.namelist() if n.endswith(f"gold/{name}_test_gold.utf8"))
            lines = [line.split() for line in z.read(member).decode("utf-8-sig").splitlines() if line.strip()]
            sets[f"{name.upper()} (SIGHAN 2005)"] = [p for line in lines for p in pieces(line)]
    sents, cur = [], []
    for line in fetch(UD, work / "ud_gsdsimp_test.conllu").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if cur:
                sents.append(cur)
            cur = []
        elif not line.startswith("#"):
            cols = line.split("\t")
            if cols[0].isdigit() and cols[1].strip():
                cur.append(cols[1].strip())
    sents += [cur] if cur else []
    sets["UD Chinese GSDSimp"] = [p for s in sents for p in pieces(s)]
    return sets


def spans(words):
    out, at = set(), 0
    for w in words:
        out.add((at, at + len(w), han(w)))
        at += len(w)
    return out


def score(gold, pred, only_han=False):
    tp = g = p = 0
    for gw, pw in zip(gold, pred):
        assert "".join(gw) == "".join(pw), (gw, pw)
        gs, ps = spans(gw), spans(pw)
        if only_han:
            gs, ps = {s for s in gs if s[2]}, {s for s in ps if s[2]}
        tp += len(gs & ps)
        g += len(gs)
        p += len(ps)
    prec, rec = tp / max(1, p), tp / max(1, g)
    return prec, rec, 2 * prec * rec / max(1e-9, prec + rec)


# ─── LTP ─────────────────────────────────────────────────────────────────────

def run_ltp(texts, batch=32):
    import torch
    from huggingface_hub import snapshot_download
    from ltp import LTP
    torch.set_num_threads(os.cpu_count() or 2)
    model = LTP(snapshot_download(LTP_REPO, revision=LTP_REVISION))  # a factory that reads the folder's config
    out = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
    t = time.time()
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        r = model.pipeline([texts[k] for k in idx], tasks=["cws", "pos"])
        for k, w, p in zip(idx, r.cws, r.pos):
            if "".join(w) != texts[k]:  # LTP drops spaces; the gold sets have none
                w, p = list(texts[k]), ["x"] * len(texts[k])
            out[k] = [w, p]
    print(f"LTP: {len(texts)} texts in {time.time() - t:.0f} s", flush=True)
    return out


def part_ltp(a, work):
    from eval_everyday import load_everyday
    everyday = [t for t, _ in load_everyday(work)]
    sets = gold_sets(work)
    if a.limit:
        everyday = everyday[::max(1, len(everyday) // a.limit)]
        sets = {k: v[::max(1, len(v) // a.limit)] for k, v in sets.items()}
    (work / "gold_sets.json").write_text(json.dumps(sets, ensure_ascii=False), encoding="utf-8")
    texts = everyday + [t for v in sets.values() for t in ("".join(s) for s in v)]
    res = run_ltp(texts)
    (work / "ltp_everyday.json").write_text(json.dumps(dict(zip(everyday, res[:len(everyday)])), ensure_ascii=False), encoding="utf-8")
    at, gold_out = len(everyday), {}
    for k, v in sets.items():
        gold_out[k] = [w for w, _ in res[at:at + len(v)]]
        at += len(v)
    (work / "ltp_gold_sets.json").write_text(json.dumps(gold_out, ensure_ascii=False), encoding="utf-8")


# ─── Report ──────────────────────────────────────────────────────────────────

def pinyin_pro_words(texts, modules, dictionary=None):
    r = subprocess.run(["node", str(HERE.parent / "node" / "pinyin_pro_segment.js"), modules] + ([dictionary] if dictionary else []),
                       input="\n".join(texts) + "\n", capture_output=True, text=True, encoding="utf-8", check=True)
    out = [json.loads(x) for x in r.stdout.splitlines()]
    assert len(out) == len(texts), (len(out), len(texts))
    return out


def part_report(a, work):
    sets = json.loads((work / "gold_sets.json").read_text(encoding="utf-8"))
    ltp = json.loads((work / "ltp_gold_sets.json").read_text(encoding="utf-8"))
    L = ["# Word splitting: LTP/small (the app) against pinyin-pro", "",
         "Precision / recall / F1 of word boundaries. \"Han words only\" counts only words made of Chinese characters, "
         "so numbers, Latin letters and punctuation do not count.", ""]
    L += ["| test set | words | system | all words P / R / F1 | Han words only P / R / F1 |", "|---|---|---|---|---|"]
    for name, gold in sets.items():
        texts = ["".join(s) for s in gold]
        systems = {"LTP/small (app)": ltp[name],
                   "pinyin-pro": pinyin_pro_words(texts, a.node),
                   "pinyin-pro + modern dictionary": pinyin_pro_words(texts, a.node, "modern")}
        n = sum(len(s) for s in gold)
        for sys_name, pred in systems.items():
            cells = [" / ".join(f"{100 * x:.1f}" for x in score(gold, pred, h)) for h in (False, True)]
            L.append(f"| {name} | {n} | {sys_name} | {cells[0]} | {cells[1]} |")
        L += [f"<!-- {name} example: gold {' '.join(gold[1])} | " + " | ".join(f"{k}: {' '.join(v[1])}" for k, v in systems.items()) + " -->"]
    report = "\n".join(L) + "\n"
    (work / "segmentation.md").write_text(report, encoding="utf-8")
    print(report)


# ─── g2pM / g2pS ─────────────────────────────────────────────────────────────

def part_g2p(a, work):
    from eval_everyday import load_everyday, table_of
    from eval_public_g2p import G2PS, G2PS_FILES, G2PW_RAW, canon
    everyday = [t for t, _ in load_everyday(work)]
    if a.limit:
        everyday = everyday[::max(1, len(everyday) // a.limit)]
    cpp = table_of(fetch(G2PW_RAW + "cpp_dataset/POLYPHONIC_CHARS.txt", work / "cpp_chars.txt"))
    multi = {c for c, r in cpp.items() if len(r) > 1}
    out, sizes = {"texts": everyday}, {}

    import g2pM
    from g2pM import G2pM
    m = G2pM()
    t = time.time()
    preds = []
    for text in everyday:
        r = m(text, tone=True, char_split=True)
        preds.append([canon(x) if len(r) == len(text) and x and x != c else None for x, c in zip(r, text)] if len(r) == len(text) else [None] * len(text))
    out["g2pM"] = preds
    pkg = Path(g2pM.__file__).parent
    sizes["g2pM"] = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
    print(f"g2pM: {time.time() - t:.0f} s", flush=True)

    d = work / "g2pS"
    for name in ("g2pS-1M", "g2pS-Pro"):
        binary = "model_1m_fp16.bin" if name == "g2pS-1M" else "model_pro_fp16.bin"
        files = G2PS_FILES + [f"models/{name}/{x}" for x in ("config.json", "meta.pkl", binary)]
        for f in files:
            fetch(G2PS + f, d / f)
        sizes[name] = sum((d / f).stat().st_size for f in files)
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        from g2ps import G2PS as Model
        model = Model(d / "models" / name, lexicon_path=d / "models/lexicon/lexicon_compact.npz")
        t, preds = time.time(), []
        for text in everyday:
            got = {}
            for i, c in enumerate(text):
                if c not in multi:
                    continue
                start = max(0, min(i - 64, len(text) - 128))
                r = model(text[start:start + 128], positions=[i - start])
                if r and r[0][0] == c and r[0][2]:
                    got[i] = canon(r[0][2])
            preds.append(got)
        out[name] = preds
        print(f"{name}: {time.time() - t:.0f} s", flush=True)
    out["sizes_bytes"] = sizes
    (work / "g2p_everyday.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sizes))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["ltp", "report", "g2p"])
    ap.add_argument("--dir", default="build/segmentation")
    ap.add_argument("--node", default="build/node", help="folder where pinyin-pro and @pinyin-pro/data are installed")
    ap.add_argument("--limit", type=int, default=0, help="about this many texts per set (quick run)")
    a = ap.parse_args()
    work = Path(a.dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    {"ltp": part_ltp, "report": part_report, "g2p": part_g2p}[a.part](a, work)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
