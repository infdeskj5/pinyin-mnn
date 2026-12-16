#!/usr/bin/env python3
"""
Scores public polyphone models on the CPP test set (one marked character per sentence):

  g2pM     kakaobrain/g2pM, the CPP authors' own 2 MB BiLSTM, trained on CPP's training split
  zh-Hans  baicai1145/G2PWModel_zh-Hans, a g2pW said to be retrained on simplified Chinese. Its
           network has 1046 readings and 1310 characters, but the table published with it is v2's
           (1305 and 3582), so its outputs cannot be decoded; reported as not scorable.
  v2       G2PWModel-v2, the checkpoint in g2pw-model-v1, as a control (eval_g2p.py measured 87.97%)

The g2pW models have tables keyed by traditional characters, so each is run twice: with the whole
sentence converted to traditional (what g2pW and the app do) and with the sentence left simplified
and only the table lookup converted. Two variants chosen on the test set flatter the better one a
little. Only the marked character is run through the model.
"""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eval_g2p import fetch, load_cpp, norm

HF = "https://huggingface.co/"
G2PW_RAW = "https://raw.githubusercontent.com/GitYCC/g2pW/b9328ce8129c4717a70f16a2688542a0197541dd/"
MODELS = {
    "v2": (HF + "alextomcat/G2PWModel/resolve/86417ec388c4ccde374ef14427f9ee39945524a3/", "g2pW.onnx",
           "2eb3c71fd95117b2e1abef8d2d0cd78aae894bbe7f0fac105ddc9c32ce63cbd0"),
    "zh-Hans": (HF + "baicai1145/G2PWModel_zh-Hans/resolve/b4f54a9303b540d421dc3c59ff3f0820f1aaea6e/", "g2pw.onnx",
                "a7f60caecd6fbeddf1e58840e764a31a6bc856f826616a5cdf94bb5a6384a68a"),
}


def canon(py):
    """norm() plus one spelling for the erhua suffix (CPP: r5, others: er5)."""
    py = norm(py)
    return "er5" if py == "r5" else py


def pairs(path):
    return [line.split("\t") for line in path.read_text(encoding="utf-8").strip().split("\n")]


def run_g2pm(data):
    from g2pM import G2pM
    model = G2pM()
    out, t = [], time.time()
    for text, i, _, _ in data:
        r = model(text, tone=True, char_split=True)
        assert len(r) == len(text), text
        out.append(r[i])
    return out, 1000 * (time.time() - t) / len(data)


class G2pw:
    """The steps of g2pw/api.py, for one marked character per sentence and in batches."""

    def __init__(self, name, work):
        import onnxruntime as ort
        from g2pw.dataset import get_phoneme_labels
        from transformers import BertTokenizer
        base, onnx, digest = MODELS[name]
        d = work / name
        path = fetch(base + onnx, d / "g2pw.onnx")
        with open(path, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, f"{name}: unexpected file"
        poly = pairs(fetch(base + "POLYPHONIC_CHARS.txt", d / "POLYPHONIC_CHARS.txt"))
        self.mono = dict(pairs(fetch(base + "MONOPHONIC_CHARS.txt", d / "MONOPHONIC_CHARS.txt")))
        self.labels, self.candidates = get_phoneme_labels(poly)
        self.chars = {c: k for k, c in enumerate(sorted(self.candidates))}
        aux = {f: fetch(G2PW_RAW + "g2pw/" + f, work / f) for f in
               ("bopomofo_to_pinyin_wo_tune_dict.json", "char_bopomofo_dict.json", "bert-base-chinese_s2t_dict.txt")}
        self.pinyin = json.loads(aux["bopomofo_to_pinyin_wo_tune_dict.json"].read_text(encoding="utf-8"))
        self.other = json.loads(aux["char_bopomofo_dict.json"].read_text(encoding="utf-8"))
        self.s2t = {p[0]: p[1] for p in pairs(aux["bert-base-chinese_s2t_dict.txt"]) if len(p) > 1}
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        # The zh-Hans export also exposes forward()'s eps argument (default 1e-6) as an input.
        self.extra = {i.name: np.array(1e-6, dtype=np.float64 if "double" in i.type else np.float32).reshape([1] * len(i.shape))
                      for i in self.session.get_inputs() if i.name == "eps"}
        width = next(i.shape[1] for i in self.session.get_inputs() if i.name == "phoneme_mask")
        self.problem = None
        if isinstance(width, int) and width != len(self.labels):
            self.problem = f"not scorable: the model has {width} readings, its published table {len(self.labels)}"

    def to_pinyin(self, b):
        return None if b is None or b[:-1] not in self.pinyin else self.pinyin[b[:-1]] + b[-1]

    def run(self, data, convert_sentence):
        from g2pw.utils import tokenize_and_map
        out, jobs = [None] * len(data), []
        for k, (text, i, _, _) in enumerate(data):
            char = self.s2t.get(text[i], text[i])
            if char not in self.candidates:
                fixed = self.mono.get(char) or (self.other.get(char) or [None])[0]
                out[k] = self.to_pinyin(fixed)
                continue
            if convert_sentence:
                text = "".join(self.s2t.get(c, c) for c in text)
            start = max(0, i - 16)
            tokens, where, _ = tokenize_and_map(self.tokenizer, text[start:i + 16].lower())
            ids = self.tokenizer.convert_tokens_to_ids(["[CLS]"] + tokens + ["[SEP]"])
            jobs.append((k, ids, where[i - start] + 1, char))
        jobs.sort(key=lambda j: len(j[1]))
        for b in range(0, len(jobs), 32):
            for (k, *_), p in zip(jobs[b:b + 32], self.forward(jobs[b:b + 32])):
                out[k] = self.to_pinyin(self.labels[p])
        single = jobs[::max(1, len(jobs) // 100)]
        t = time.time()
        alone = [self.to_pinyin(self.labels[self.forward([j])[0]]) for j in single]
        ms = 1000 * (time.time() - t) / len(single)
        same = sum(p == out[j[0]] for p, j in zip(alone, single))
        assert same >= 0.97 * len(single), f"only {same}/{len(single)} predictions are the same alone and in a batch"
        return out, ms

    def forward(self, jobs):
        n = max(len(j[1]) for j in jobs)
        ids, attention = np.zeros((2, len(jobs), n), dtype=np.int64)
        mask = np.zeros((len(jobs), len(self.labels)), dtype=np.float32)
        for r, (_, tokens, _, char) in enumerate(jobs):
            ids[r, :len(tokens)] = tokens
            attention[r, :len(tokens)] = 1
            mask[r, self.candidates[char]] = 1
        probs = self.session.run(None, {
            "input_ids": ids, "token_type_ids": np.zeros_like(ids), "attention_mask": attention, "phoneme_mask": mask,
            "char_ids": np.array([self.chars[j[3]] for j in jobs]), "position_ids": np.array([j[2] for j in jobs]),
            **self.extra})[0]
        assert probs.shape == mask.shape, f"model has {probs.shape[1]} labels, table has {len(self.labels)}"
        return probs.argmax(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="build/public-g2p")
    ap.add_argument("--only", nargs="*", default=["g2pM", "zh-Hans", "v2"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    work = Path(a.dir)
    data = load_cpp(work)
    if a.limit:
        data = data[::max(1, len(data) // a.limit)]
    gold = [canon(r[3]) for r in data]
    readings = defaultdict(set)
    for c, py in pairs(fetch(G2PW_RAW + "cpp_dataset/POLYPHONIC_CHARS.txt", work / "cpp_chars.txt")):
        readings[c].add(py)
    multi = [k for k, r in enumerate(data) if len(readings[r[2]]) > 1]

    results, unscorable = {}, {}
    if "g2pM" in a.only:
        results["g2pM"] = run_g2pm(data)
    for name in ("zh-Hans", "v2"):
        if name in a.only:
            model = G2pw(name, work)
            if model.problem:
                unscorable[name] = model.problem
                continue
            results[f"{name}, sentence to traditional"] = model.run(data, True)
            results[f"{name}, sentence left simplified"] = model.run(data, False)
            del model

    L = ["# Public polyphone models on CPP test", "",
         f"{len(data)} sentences; {len(multi)} have a character with 2+ readings in CPP. Mainland-standard labels.", "",
         "| model | all | characters with 2+ readings | ms / sentence (runner CPU) |", "|---|---|---|---|"]
    errors = []
    for name, (pred, ms) in results.items():
        ok = [canon(p) == g for p, g in zip(pred, gold)]
        L.append(f"| {name} | {100 * sum(ok) / len(ok):.2f}% ({sum(ok)}/{len(ok)}) "
                 f"| {100 * sum(ok[k] for k in multi) / len(multi):.2f}% | {ms:.1f} |")
        wrong = defaultdict(Counter)
        for r, p, g, o in zip(data, pred, gold, ok):
            if not o:
                wrong[r[2]][f"{g} -> {canon(p)}"] += 1
        top = sorted(wrong.items(), key=lambda kv: -sum(kv[1].values()))[:15]
        errors += ["", f"## Most frequent errors: {name}", "", "| char | errors | most common: gold -> predicted |", "|---|---|---|"]
        errors += [f"| {c} | {sum(n.values())} | {n.most_common(1)[0][0]} ({n.most_common(1)[0][1]}x) |" for c, n in top]
    L += [f"| {name} | {why} | | |" for name, why in unscorable.items()]
    report = "\n".join(L + errors) + "\n"
    (work / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
