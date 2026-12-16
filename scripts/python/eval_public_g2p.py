#!/usr/bin/env python3
"""
Scores polyphone models on two test sets.

  CPP test   10,254 sentences with one marked character. g2pM, g2pS and the retrained g2pW were all
             trained on CPP's training split, so this checks their published numbers.
  AISHELL-3  transcripts of the test split of a speech corpus (everyday sentences, pinyin checked
             against the recordings). None of the models documents training on it. Only characters with 2+
             readings in CPP count, at most 100 occurrences each.

  g2pM            kakaobrain/g2pM, the CPP authors' own 2 MB BiLSTM
  g2pS-1M/Pro     baicai1145/g2pS, NumPy models. The published package knows CPP's 623 characters
                  only: the open-vocabulary mode behind its "unseen" score is not in it.
  g2pW retrained  train_g2pw.py, the MNN fp16 pack released as g2pw-model-v3
  g2pW v2         G2PWModel-v2, the checkpoint in g2pw-model-v1, as a control (eval_g2p.py: 87.97%)
  zh-Hans         baicai1145/G2PWModel_zh-Hans, off by default: its network has 1046 readings, the
                  table published with it 1305, so its outputs cannot be decoded.
"""

import argparse
import hashlib
import json
import random
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from eval_g2p import CPP, MARK, fetch, load_cpp, norm

HF = "https://huggingface.co/"
G2PW_RAW = "https://raw.githubusercontent.com/GitYCC/g2pW/b9328ce8129c4717a70f16a2688542a0197541dd/"
MODELS = {
    "v2": (HF + "alextomcat/G2PWModel/resolve/86417ec388c4ccde374ef14427f9ee39945524a3/", "g2pW.onnx",
           "2eb3c71fd95117b2e1abef8d2d0cd78aae894bbe7f0fac105ddc9c32ce63cbd0"),
    "zh-Hans": (HF + "baicai1145/G2PWModel_zh-Hans/resolve/b4f54a9303b540d421dc3c59ff3f0820f1aaea6e/", "g2pw.onnx",
                "a7f60caecd6fbeddf1e58840e764a31a6bc856f826616a5cdf94bb5a6384a68a"),
}

G2PS = HF + "baicai1145/g2pS/resolve/a037f06983f5d9b693617816f81b122974a51cbe/"
G2PS_FILES = ["g2ps/" + f + ".py" for f in ("__init__", "inference", "runtime_core", "runtime_1m", "runtime_pro",
                                            "compact_lexicon", "phonology")] + ["models/lexicon/lexicon_compact.npz"]
AISHELL = HF + "datasets/AISHELL/AISHELL-3/resolve/f20d5db4a31fe779ef07bb1af4ea92da5c786622/test/content.txt"
RETRAINED = "https://github.com/infdeskj5/pinyin-mnn/releases/download/g2pw-model-v3/g2pw-model.zip"
CLAIMED = {"g2pM": "97.31%", "g2pS-1M": "98.23%", "g2pS-Pro": "98.08%", "g2pW retrained": "99.05%", "g2pW v2": "87.97%"}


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


def run_g2ps(name, data, work):
    d = work / "g2pS"
    binary = "model_1m_fp16.bin" if name == "g2pS-1M" else "model_pro_fp16.bin"
    for f in G2PS_FILES + [f"models/{name}/{x}" for x in ("config.json", "meta.pkl", binary)]:
        fetch(G2PS + f, d / f)
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    from g2ps import G2PS as Model
    model = Model(d / "models" / name, lexicon_path=d / "models/lexicon/lexicon_compact.npz")
    out, t = [], time.time()
    for text, i, char, _ in data:
        start = max(0, min(i - 64, len(text) - 128))  # it reads 128 characters; same window as its own evaluation
        r = model(text[start:start + 128], positions=[i - start])
        assert not r or r[0][0] == char, (text, r)
        out.append(r[0][2] if r else None)
    return out, 1000 * (time.time() - t) / len(data)


def run_retrained(data, work):
    import train_g2pw as T
    d = work / "retrained"
    with zipfile.ZipFile(fetch(RETRAINED, d / "pack.zip")) as z:
        z.extractall(d / "pack")
    cpp = T.Data(d)
    to_pinyin = {b: p for p, b in cpp.to_bopomofo.items()}
    run = T.mnn_runner(next((d / "pack").rglob("g2pw.mnn")))
    out = [cpp.mono.get(r[2]) for r in data]
    idx = [k for k, r in enumerate(data) if r[2] in cpp.poly]
    samples = cpp.encode([(data[k][0], data[k][1], cpp.labels[0], "A") for k in idx], T.new_tokenizer())
    t = time.time()
    for k, p in zip(idx, T.predict(run, cpp, samples)):
        out[k] = cpp.labels[p]
    return [None if b is None else to_pinyin[b[:-1]] + b[-1] for b in out], 1000 * (time.time() - t) / len(idx)


def load_aishell(work, readings):
    """
    [(text, index, char, gold)]. The transcripts write what was said, so a third tone before another
    third tone is written as a second one: that is undone when only the third-tone reading exists.
    Occurrences whose reading is still not one of CPP's for the character are left out and counted.
    """
    seen, by_char, outside = set(), defaultdict(list), Counter()
    for line in fetch(AISHELL, work / "aishell3_test.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")[1].split()
        chars, pys = parts[::2], [canon(p) for p in parts[1::2]]
        text = "".join(chars)
        if len(chars) != len(pys) or len(text) != len(chars) or text in seen:
            continue
        seen.add(text)
        for i, (c, py) in enumerate(zip(chars, pys)):
            if len(readings[c]) < 2:
                continue
            if py not in readings[c] and py[-1] == "2" and i + 1 < len(pys) and pys[i + 1][-1] in "23":
                py = py[:-1] + "3"
            if py in readings[c]:
                by_char[c].append((text, i, c, py))
            else:
                outside[f"{c} {py}"] += 1
    rng = random.Random(0)
    rows = [r for c in sorted(by_char) for r in rng.sample(by_char[c], min(100, len(by_char[c])))]
    return rows, len(by_char), outside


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


def table(title, data, multi, results, claimed):
    gold = [canon(r[3]) for r in data]
    L = ["| model | " + ("author's number | " if claimed else "") + "measured | characters with 2+ readings | average per character | ms / call (runner CPU) |",
         "|---|---|---|---|---|" + ("---|" if claimed else "")]
    errors = []
    for name, (pred, ms) in results.items():
        ok = [canon(p) == g for p, g in zip(pred, gold)]
        per = defaultdict(list)
        for r, o in zip(data, ok):
            per[r[2]].append(o)
        macro = 100 * sum(sum(v) / len(v) for v in per.values()) / len(per)
        L.append(f"| {name} | " + (f"{CLAIMED.get(name, '')} | " if claimed else "")
                 + f"{100 * sum(ok) / len(ok):.2f}% ({sum(ok)}/{len(ok)}) | {100 * sum(ok[k] for k in multi) / len(multi):.2f}% "
                 f"| {macro:.2f}% | {ms:.1f} |")
        wrong = defaultdict(Counter)
        for r, p, g, o in zip(data, pred, gold, ok):
            if not o:
                wrong[r[2]][f"{g} -> {canon(p)}"] += 1
        top = sorted(wrong.items(), key=lambda kv: -sum(kv[1].values()))[:15]
        errors += ["", f"### Most frequent errors on {title}: {name}", "", "| char | errors | most common: gold -> predicted |", "|---|---|---|"]
        errors += [f"| {c} | {sum(n.values())} / {len(per[c])} | {n.most_common(1)[0][0]} ({n.most_common(1)[0][1]}x) |" for c, n in top]
    return L, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="build/public-g2p")
    ap.add_argument("--only", nargs="*", default=["g2pM", "g2pS-1M", "g2pS-Pro", "g2pW retrained", "g2pW v2"])
    ap.add_argument("--limit", type=int, default=0, help="about this many sentences per test set")
    a = ap.parse_args()
    work = Path(a.dir).resolve()
    readings = defaultdict(set)
    for c, py in pairs(fetch(G2PW_RAW + "cpp_dataset/POLYPHONIC_CHARS.txt", work / "cpp_chars.txt")):
        readings[c].add(canon(py))
    cpp = load_cpp(work)
    aishell, n_chars, outside = load_aishell(work, readings)
    if a.limit:
        cpp, aishell = (x[::max(1, len(x) // a.limit)] for x in (cpp, aishell))

    common = defaultdict(Counter)
    marked = fetch(CPP + "train.sent", work / "train.sent").read_text(encoding="utf-8").splitlines()
    for s, lb in zip(marked, fetch(CPP + "train.lb", work / "train.lb").read_text(encoding="utf-8").splitlines()):
        common[s[s.index(MARK) + 1]][canon(lb)] += 1

    def run(name, data):
        if name == "g2pM":
            return run_g2pm(data)
        if name.startswith("g2pS"):
            return run_g2ps(name, data, work)
        if name == "g2pW retrained":
            return run_retrained(data, work)
        key = "zh-Hans" if name == "zh-Hans" else "v2"
        if key not in loaded:
            loaded[key] = G2pw(key, work)
        if loaded[key].problem:
            print(name, loaded[key].problem)
            return None
        return loaded[key].run(data, True)

    loaded, results = {}, []
    for data in (cpp, aishell):
        r = {}
        for name in a.only:
            out = run(name, data)
            if out:
                r[name] = out
                print(name, sum(canon(p) == canon(g[3]) for p, g in zip(out[0], data)), "/", len(data), flush=True)
        r["always the most common reading in CPP train"] = [(common[d[2]].most_common(1) or [(None, 0)])[0][0] for d in data], 0.0
        results.append(r)

    multi = [k for k, r in enumerate(cpp) if len(readings[r[2]]) > 1]
    t1, e1 = table("CPP", cpp, multi, results[0], True)
    t2, e2 = table("AISHELL-3", aishell, range(len(aishell)), results[1], False)
    L = ["# Polyphone models", "", "## CPP test", "",
         f"{len(cpp)} sentences; {len(multi)} have a character with 2+ readings in CPP. Mainland-standard labels.", "", *t1, "",
         "## AISHELL-3 test transcripts (independent check)", "",
         f"{len(aishell)} occurrences of {n_chars} characters with 2+ readings, at most 100 per character. Left out: "
         f"{sum(outside.values())} occurrences with a reading CPP does not list for the character, most often "
         + ", ".join(f"{k} ({n}x)" for k, n in outside.most_common(8)) + ".", "", *t2, *e1, *e2]
    report = "\n".join(L) + "\n"
    (work / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
