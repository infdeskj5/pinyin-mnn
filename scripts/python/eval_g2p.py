#!/usr/bin/env python3
"""
Polyphone disambiguation benchmark on the CPP test set (g2pM's "Chinese Polyphones with Pinyin",
https://github.com/kakaobrain/g2pM/tree/master/data: 10,254 sentences, one polyphonic character
marked with U+2581 on each side, gold pinyin with tone digit, 5 = neutral).

Systems:
  g2pw      GitYCC/g2pW, official ONNX checkpoint G2PWModel-v2 (the one build_g2pw_model.py converts to
            MNN for the app). Note: this is not the model behind the paper's 99.08% on CPP. It was
            trained on the authors' own Traditional-Chinese data with Taiwan readings (he2 -> han4),
            so part of its "errors" here are a different standard. train_g2pw.py trains on CPP.
  bertpoly  the poly_bert_model.onnx shipped in the ASLP-lab/DiffRhythm Space (Amphion's g2p,
            6-layer 384-dim BERT, 159 characters / 391 classes). "raw" = argmax over all classes as
            DiffRhythm does it; "masked" = argmax restricted to the character's own classes.
  pypinyin  dictionary baseline (pypinyin with its phrase dictionary).

Writes report.md with accuracy on every sentence, on the characters both models cover, and per
character for the most frequent ones; plus latency per sentence on the runner CPU.
"""

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CPP = "https://raw.githubusercontent.com/kakaobrain/g2pM/master/data/"
DR = "https://huggingface.co/spaces/ASLP-lab/DiffRhythm/resolve/f0f1b621ff31d0da9539c0495e034051af9c4179/diffrhythm/g2p/sources/g2p_chinese_model/"
DR_FILES = ("poly_bert_model.onnx", "polydict.json", "polychar.txt", "vocab.txt", "config.json")
MARK = "▁"


def norm(py):
    """One spelling for u-umlaut: CPP writes lu:4, BertPoly lv4/jve2, others lü4/jue2."""
    if py is None:
        return None
    py = py.strip().replace("u:", "v").replace("ü", "v")
    if py[:1] in "jqxy":
        py = py[0] + py[1:].replace("v", "u")
    return py


def fetch(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def load_cpp(d):
    sents = fetch(CPP + "test.sent", d / "test.sent").read_text(encoding="utf-8").splitlines()
    labels = fetch(CPP + "test.lb", d / "test.lb").read_text(encoding="utf-8").splitlines()
    data = []
    for s, lb in zip(sents, labels):
        i = s.index(MARK)
        text = s.replace(MARK, "")
        data.append((text, i, text[i], lb.strip()))
    return data


class BertPoly:
    def __init__(self, d):
        import onnxruntime as ort
        m = d / "bertpoly"
        for f in DR_FILES:
            fetch(DR + f, m / f)
        self.vocab = {t: i for i, t in enumerate((m / "vocab.txt").read_text(encoding="utf-8").split("\n"))}
        id2 = json.loads((m / "polydict.json").read_text(encoding="utf-8"))  # "1": "丧{sang1}"
        self.labels = [None] * (len(id2) + 1)
        self.by_char = defaultdict(list)
        for k, v in id2.items():
            ch, py = v[0], v[2:-1]
            self.labels[int(k)] = (ch, py)
            self.by_char[ch].append(int(k) - 1)  # output index = id - 1
        self.chars = set((m / "polychar.txt").read_text(encoding="utf-8").split())
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(m / "poly_bert_model.onnx"), so)
        self.input_type = self.sess.get_inputs()[0].type

    def predict(self, text, i):
        unk = self.vocab.get("[UNK]", 100)
        ids = [self.vocab["[CLS]"]] + [self.vocab.get(c.lower(), unk) for c in text]
        dtype = np.int64 if "int64" in self.input_type else np.int32
        out = self.sess.run(["outputs"], {"input_ids": np.array([ids], dtype=dtype)})[0][0]  # [L, classes]
        row = out[i]  # labels are aligned with the characters (CLS excluded)
        raw = self.labels[int(np.argmax(row)) + 1]
        cand = self.by_char.get(text[i], [])
        masked = self.labels[cand[int(np.argmax(row[cand]))] + 1] if cand else None
        # DiffRhythm uses the pinyin of whatever class wins, even if it belongs to another character.
        return raw[1], (masked[1] if masked else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="build/g2p-eval")
    ap.add_argument("--report", default="build/g2p-eval/report.md")
    a = ap.parse_args()
    d = Path(a.dir)
    data = load_cpp(d)
    print(f"CPP test: {len(data)} sentences")

    preds = {}
    times = {}

    # --- g2pW ---
    from g2pw import G2PWConverter
    # The official zip (storage.googleapis.com/esun-ai/g2pW/G2PWModel-v2-onnx.zip) is gone (404).
    # This mirror holds the same model folder; its g2pW.onnx has the same SHA-256 as the two
    # independent G2PWModel-v2-onnx mirrors (2eb3c71f...cbd0).
    mdir = d / "G2PWModel"
    mirror = "https://huggingface.co/alextomcat/G2PWModel/resolve/86417ec388c4ccde374ef14427f9ee39945524a3/"
    for name, local in (("g2pW.onnx", "g2pw.onnx"), ("config.py", "config.py"), ("version", "version"),
                        ("POLYPHONIC_CHARS.txt", "POLYPHONIC_CHARS.txt"), ("MONOPHONIC_CHARS.txt", "MONOPHONIC_CHARS.txt")):
        fetch(mirror + name, mdir / local)
    import hashlib
    h = hashlib.sha256((mdir / "g2pw.onnx").read_bytes()).hexdigest()
    assert h == "2eb3c71fd95117b2e1abef8d2d0cd78aae894bbe7f0fac105ddc9c32ce63cbd0", h
    conv = G2PWConverter(model_dir=str(d / "G2PWModel"), style="pinyin", enable_non_tradional_chinese=True)
    conv([data[0][0]])  # warm-up
    out, t0 = [], time.time()
    for text, i, _, _ in data:
        r = conv([text])[0]
        out.append(r[i] if r and i < len(r) else None)
    times["g2pw"] = (time.time() - t0) / len(data)
    preds["g2pw"] = out
    print("g2pw done")

    # --- BertPoly (DiffRhythm) ---
    bp = BertPoly(d)
    bp.predict(data[0][0], data[0][1])
    raw, masked, t0 = [], [], time.time()
    for text, i, ch, _ in data:
        if ch in bp.chars:
            r, m = bp.predict(text, i)
        else:
            r = m = None
        raw.append(r)
        masked.append(m)
    n_cov = sum(ch in bp.chars for _, _, ch, _ in data)
    times["bertpoly"] = (time.time() - t0) / max(1, n_cov)
    preds["bertpoly (raw)"] = raw
    preds["bertpoly (masked)"] = masked
    print("bertpoly done")

    # --- pypinyin baseline ---
    from pypinyin import Style, lazy_pinyin
    out, t0 = [], time.time()
    for text, i, _, _ in data:
        p = lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True)
        out.append(p[i] if len(p) == len(text) else None)
    times["pypinyin"] = (time.time() - t0) / len(data)
    preds["pypinyin"] = out

    gold = [norm(lb) for *_, lb in data]
    preds = {k: [norm(x) for x in v] for k, v in preds.items()}
    chars = [ch for _, _, ch, _ in data]
    both = [k for k, ch in enumerate(chars) if ch in bp.chars]
    gold_outside = sum(1 for k in both if (chars[k], gold[k]) not in {bp.labels[j + 1] for j in bp.by_char[chars[k]]})

    def acc(name, idx):
        p = preds[name]
        ok = sum(1 for k in idx if p[k] == gold[k])
        return ok, len(idx)

    allidx = list(range(len(data)))
    L = ["# Polyphone disambiguation: g2pW vs DiffRhythm's BertPoly", "",
         f"CPP test set, {len(data)} sentences, one polyphonic character each ({len(set(chars))} distinct characters).",
         f"BertPoly knows {len(bp.chars)} characters; they cover {len(both)} test sentences ({100*len(both)/len(data):.1f}%). "
         f"In {gold_outside} of those the gold reading is not among BertPoly's classes for that character.",
         "This g2pW checkpoint (v2) uses Taiwan readings and was not trained on CPP; BertPoly's training data is not documented.", "",
         "## Accuracy", "",
         "| system | all sentences | the 159 BertPoly characters | ms / sentence (runner CPU) |", "|---|---|---|---|"]
    for name in ("g2pw", "bertpoly (raw)", "bertpoly (masked)", "pypinyin"):
        ok_all, n_all = acc(name, allidx)
        ok_b, n_b = acc(name, both)
        t = times.get(name.split(" ")[0], 0) * 1000
        all_col = f"{100*ok_all/n_all:.2f}% ({ok_all}/{n_all})" + (" — unsupported chars count as wrong" if name.startswith("bertpoly") else "")
        L.append(f"| {name} | {all_col} | {100*ok_b/n_b:.2f}% ({ok_b}/{n_b}) | {t:.1f} |")
    L += ["", "Combining them (BertPoly for its characters, g2pW elsewhere) would score: " +
          "{:.2f}%".format(100 * sum(1 for k in allidx if (preds['bertpoly (masked)'][k] if k in set(both) else preds['g2pw'][k]) == gold[k]) / len(data)), ""]

    L += ["## g2pW's most frequent errors (all sentences)", "",
          "| char | errors / n | gold -> most common wrong prediction |", "|---|---|---|"]
    errs = defaultdict(Counter)
    for k in allidx:
        if preds["g2pw"][k] != gold[k]:
            errs[chars[k]][(gold[k], preds["g2pw"][k])] += 1
    for ch, c in sorted(errs.items(), key=lambda kv: -sum(kv[1].values()))[:20]:
        n = sum(1 for x in chars if x == ch)
        (g, w), m = c.most_common(1)[0]
        L.append(f"| {ch} | {sum(c.values())} / {n} | {g} -> {w} ({m}x) |")
    L.append("")

    L += ["## Per character (the 20 most frequent BertPoly characters in the test set)", "",
          "| char | n | g2pW | BertPoly masked | pypinyin |", "|---|---|---|---|---|"]
    cnt = Counter(chars[k] for k in both)
    for ch, n in cnt.most_common(20):
        idx = [k for k in both if chars[k] == ch]
        cols = [f"{100*acc(name, idx)[0]/n:.0f}%" for name in ("g2pw", "bertpoly (masked)", "pypinyin")]
        L.append(f"| {ch} | {n} | " + " | ".join(cols) + " |")

    L += ["", "## Disagreements (first 25 where exactly one of g2pW / BertPoly is right)", ""]
    shown = 0
    for k in both:
        g, b = preds["g2pw"][k], preds["bertpoly (masked)"][k]
        if (g == gold[k]) != (b == gold[k]):
            text, i, ch, lb = data[k]
            L.append(f"- {text[:i]}**{ch}**{text[i+1:]} — gold {lb}, g2pW {g}, BertPoly {b}")
            shown += 1
            if shown >= 25:
                break
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
