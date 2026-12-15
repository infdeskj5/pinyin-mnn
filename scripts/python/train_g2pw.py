#!/usr/bin/env python3
"""
Retrains g2pW on the CPP dataset (mainland-standard readings, simplified text) and builds a model
pack that replaces the g2pw-model-v0/v1/v2 packs without changes in the app.

Why: the public G2PWModel-v2 checkpoint is NOT the model behind the 99.08% in the g2pW paper. That
one was trained on CPP; v2 was trained on the authors' own Traditional-Chinese data with Taiwan
readings (he2 -> han4, dang4 -> dang3...). Scored against CPP's mainland labels it reaches 88%.

Differences from the paper's configs/config_cpp.py, so that a CPU runner can do it:
  * Encoder hfl/chinese-macbert-base instead of bert-base-chinese (same size, same vocab).
  * Only characters with 2+ readings in CPP are trained. With one candidate the masked softmax is
    always 1 and the loss has no gradient, so those sentences (43%) teach the model nothing. Their
    reading goes to MONOPHONIC_CHARS.txt, which is looked up without running the model.
  * Batch 32 with warm-up and decay instead of 10,000 steps of 256.

  train   trains until --epochs or --minutes, whichever comes first; run it again to resume
  export  best checkpoint -> ONNX -> MNN (fp16, int8), scores each on CPP test, writes the packs

The dev split picks the checkpoint. The test split is only read by `export`.
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from eval_g2p import MARK

ENCODER = "hfl/chinese-macbert-base"
ENCODER_REVISION = "a986e004d2a7f2a1c2f5a3edef4e20604a974ed1"
G2PM_COMMIT = "170526efad0a3ef9b55a9ad4579f73218f9be06c"
G2PW_COMMIT = "b9328ce8129c4717a70f16a2688542a0197541dd"
CPP = f"https://raw.githubusercontent.com/kakaobrain/g2pM/{G2PM_COMMIT}/data/"
G2PW = f"https://raw.githubusercontent.com/GitYCC/g2pW/{G2PW_COMMIT}/"
BASELINE = 87.97  # G2PWModel-v2 on the same test set (eval_g2p.py, run 48459580912)

# Contents of config.py in the pack; the same network options as configs/config_cpp.py.
CONFIG = """manual_seed = 1313
model_source = 'bert-base-chinese'
window_size = 32
num_workers = 0
use_mask = True
use_conditional = True
param_conditional = {
    'bias': True,
    'char-linear': True,
    'pos-linear': False,
    'char+pos-second': True,
}

batch_size = 256
use_pos = True
param_pos = {
    'weight': 0.1,
    'pos_joint_training': True,
}
"""
INPUTS = ["input_ids", "token_type_ids", "attention_mask", "phoneme_mask", "char_ids", "position_ids"]


def log(*a):
    print(*a, flush=True)


def fetch(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def lines(path):
    return path.read_text(encoding="utf-8").rstrip("\n").split("\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Data:
    """CPP, its POS tags and the lookup tables. Labels are Bopomofo, like in the v2 pack."""

    def __init__(self, work):
        self.work = work
        for f in ("bopomofo_to_pinyin_wo_tune_dict.json", "bert-base-chinese_s2t_dict.txt"):
            fetch(G2PW + "g2pw/" + f, work / f)
        table = json.loads((work / "bopomofo_to_pinyin_wo_tune_dict.json").read_text(encoding="utf-8"))
        self.to_bopomofo = {v: k for k, v in table.items()}

        self.readings = defaultdict(list)
        for line in lines(fetch(G2PW + "cpp_dataset/POLYPHONIC_CHARS.txt", work / "cpp_chars.txt")):
            char, py = line.split("\t")
            self.readings[char].append(self.label(py))
        self.poly = {c: r for c, r in self.readings.items() if len(r) > 1}
        self.mono = {c: r[0] for c, r in self.readings.items() if len(r) == 1}
        self.labels = sorted({r for rs in self.poly.values() for r in rs})
        self.chars = sorted(self.poly)
        self.mask = np.zeros((len(self.chars), len(self.labels)), dtype=np.float32)
        for i, c in enumerate(self.chars):
            for r in self.poly[c]:
                self.mask[i, self.labels.index(r)] = 1

    def label(self, py):
        """lu:4 -> ㄌㄩ4. CPP writes the erhua suffix r5; the table only has er."""
        base, tone = py[:-1].replace("u:", "v"), py[-1]
        return self.to_bopomofo["er" if base == "r" else base] + tone

    def split(self, name):
        """[(text, index of the query character, gold label, POS tag)]"""
        sents = lines(fetch(CPP + f"{name}.sent", self.work / f"{name}.sent"))
        golds = lines(fetch(CPP + f"{name}.lb", self.work / f"{name}.lb"))
        tags = lines(fetch(G2PW + f"cpp_dataset/{name}.pos", self.work / f"{name}.pos"))
        assert len(sents) == len(golds) == len(tags), name
        return [(s.replace(MARK, ""), s.index(MARK), self.label(g.strip()), t.strip())
                for s, g, t in zip(sents, golds, tags)]

    def encode(self, rows, tokenizer):
        """g2pW's own preprocessing (32-character window, lower case, WordPiece)."""
        from g2pw.dataset import TextDataset
        ds = TextDataset(tokenizer, self.labels, {c: [self.labels.index(r) for r in rs] for c, rs in self.poly.items()},
                         self.chars, [r[0] for r in rows], [r[1] for r in rows], phonemes=[r[2] for r in rows],
                         pos_tags=[r[3] for r in rows], use_mask=False, use_pos=True, window_size=32, for_train=True)
        out = []
        for i, row in enumerate(rows):
            s = ds[i]
            assert self.chars[s["char_id"]] == row[0][row[1]]
            out.append((s["input_ids"].tolist(), s["char_id"], s["position_id"], s["label_id"], s["pos_id"]))
        return out

    def batch(self, samples):
        n = max(len(s[0]) for s in samples)
        ids = np.zeros((len(samples), n), dtype=np.int64)
        attention = np.zeros_like(ids)
        for i, s in enumerate(samples):
            ids[i, :len(s[0])] = s[0]
            attention[i, :len(s[0])] = 1
        chars, positions, golds, tags = (np.array([s[k] for s in samples], dtype=np.int64) for k in range(1, 5))
        return {"input_ids": ids, "token_type_ids": np.zeros_like(ids), "attention_mask": attention,
                "phoneme_mask": self.mask[chars], "char_ids": chars, "position_ids": positions}, golds, tags


def is_poly(data, row):
    return row[0][row[1]] in data.poly


def new_model(data, work, **kw):
    from g2pw.dataset import TextDataset
    from g2pw.module import G2PW as Model
    from g2pw.utils import load_config
    (work / "config.py").write_text(CONFIG, encoding="utf-8")
    c = load_config(str(work / "config.py"), use_default=True)
    return Model.from_pretrained(ENCODER, revision=ENCODER_REVISION, labels=data.labels, chars=data.chars,
                                 pos_tags=TextDataset.POS_TAGS, use_conditional=c.use_conditional,
                                 param_conditional=c.param_conditional, use_pos=c.use_pos, param_pos=c.param_pos, **kw)


def new_tokenizer():
    from transformers import BertTokenizer
    return BertTokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION)


def tensors(x):
    return {k: torch.from_numpy(v) for k, v in x.items()}


def accuracy(model, data, samples):
    model.eval()
    right = 0
    ordered = sorted(samples, key=lambda s: len(s[0]))
    with torch.inference_mode():
        for i in range(0, len(ordered), 64):
            x, gold, _ = data.batch(ordered[i:i + 64])
            right += int((model(**tensors(x)).argmax(-1).numpy() == gold).sum())
    model.train()
    return right / len(samples)


def epoch_batches(samples, size, seed):
    """Shuffled batches of similar length; the same list for the same seed, so a resumed run continues it."""
    rng = random.Random(seed)
    order = list(range(len(samples)))
    rng.shuffle(order)
    out = []
    for i in range(0, len(order), size * 50):
        part = sorted(order[i:i + size * 50], key=lambda k: len(samples[k][0]))
        out += [part[j:j + size] for j in range(0, len(part), size)]
    rng.shuffle(out)
    return out


def train(a):
    started = time.time()
    work = Path(a.work)
    state_path, best_path = work / "state.pt", work / "best.pt"
    data = Data(work)
    torch.manual_seed(1313)
    tokenizer = new_tokenizer()
    rows = {name: [r for r in data.split(name) if is_poly(data, r)] for name in ("train", "dev")}
    if a.limit:
        rows = {k: v[:a.limit] for k, v in rows.items()}
    samples = {k: data.encode(v, tokenizer) for k, v in rows.items()}
    log(f"{len(samples['train'])} training and {len(samples['dev'])} dev sentences, {len(data.chars)} characters, "
        f"{len(data.labels)} labels, {torch.get_num_threads()} threads")

    model = new_model(data, work)
    # The parts on top of the encoder start from scratch and get a higher rate.
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        in_encoder = name.startswith("bert.")
        decay = in_encoder and p.ndim > 1 and "LayerNorm" not in name
        groups[in_encoder, decay].append(p)
    optimizer = torch.optim.AdamW([{"params": ps, "lr": a.lr if enc else a.head_lr, "weight_decay": 0.01 if dec else 0.0}
                                   for (enc, dec), ps in groups.items()])
    per_epoch = math.ceil(len(samples["train"]) / a.batch)
    total = per_epoch * a.epochs
    warmup = max(1, total // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))

    step, best, history = 0, 0.0, []
    if state_path.exists():
        s = torch.load(state_path, map_location="cpu", weights_only=True)
        assert s["total"] == total, "the checkpoint belongs to a run with other settings"
        model.load_state_dict(s["model"])
        optimizer.load_state_dict(s["optimizer"])
        schedule.load_state_dict(s["schedule"])
        step, best, history = s["step"], s["best"], s["history"]
        log(f"resuming at step {step}/{total}, best dev {best:.4%}")

    def save():
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "step": step, "total": total, "best": best, "history": history}, state_path)

    model.train()
    every = max(1, per_epoch // 2)  # dev twice per epoch
    run_loss, seen, t0 = 0.0, 0, time.time()
    while step < total:
        batches = epoch_batches(samples["train"], a.batch, 1313 + step // per_epoch)
        for batch in batches[step % per_epoch:]:
            x, gold, tags = data.batch([samples["train"][k] for k in batch])
            _, loss, _ = model(**tensors(x), label_ids=torch.from_numpy(gold), pos_ids=torch.from_numpy(tags))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            run_loss += loss.item()
            seen += len(batch)
            if step % 50 == 0:
                rate = seen / (time.time() - t0)
                left = (total - step) * a.batch / rate / 60
                log(f"step {step}/{total} loss {run_loss / 50:.4f} {rate:.1f} sentences/s, about {left:.0f} min left")
                run_loss, seen, t0 = 0.0, 0, time.time()
            if step % every == 0 or step == total:
                acc = accuracy(model, data, samples["dev"])
                history.append([step, acc])
                if acc > best:
                    best = acc
                    torch.save(model.state_dict(), best_path)
                log(f"== step {step}: dev {acc:.4%} (multi-reading characters), best {best:.4%}")
                run_loss, seen, t0 = 0.0, 0, time.time()
            if time.time() - started > a.minutes * 60:
                save()
                log(f"time is up at step {step}/{total}; run again to continue")
                return
    save()
    log(f"done: best dev {best:.4%}")


class ForExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, token_type_ids, attention_mask, phoneme_mask, char_ids, position_ids):
        return self.model(input_ids, token_type_ids, attention_mask, phoneme_mask, char_ids, position_ids)


def onnx_runner(path):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return lambda x: s.run(["probs"], x)[0]


def mnn_runner(path):
    """Session API with high precision and one sentence at a time, as the app's g2pw_infer.cpp does."""
    import MNN
    net = MNN.Interpreter(str(path))
    session = net.createSession({"backend": "CPU", "precision": "high", "numThread": 4})

    def run(x):
        ts = {k: net.getSessionInput(session, k) for k in INPUTS}
        for k, t in ts.items():
            net.resizeTensor(t, x[k].shape)
        net.resizeSession(session)
        for k, t in ts.items():
            floats = k == "phoneme_mask"
            v = x[k].astype(np.float32 if floats else np.int32)
            t.copyFrom(MNN.Tensor(v.shape, MNN.Halide_Type_Float if floats else MNN.Halide_Type_Int, v,
                                  MNN.Tensor_DimensionType_Caffe))
        net.runSession(session)
        o = net.getSessionOutput(session, "probs")
        host = MNN.Tensor(o.getShape(), MNN.Halide_Type_Float, np.zeros(o.getShape(), dtype=np.float32),
                          MNN.Tensor_DimensionType_Caffe)
        o.copyToHostTensor(host)
        return np.array(host.getData(), dtype=np.float32).reshape(o.getShape())
    return run


def predict(run, data, samples):
    return [int(run(data.batch([s])[0]).argmax(-1)[0]) for s in samples]


def traditional_to_simplified(data, texts):
    """
    The app passes every sentence through bert-base-chinese_s2t_dict.txt. This model reads simplified
    text, so the pack's file maps the other way. Characters that occur in CPP itself are left alone
    (e.g. 乾 in 乾隆), as are those with several simplified forms.
    """
    used = set("".join(texts))
    back = defaultdict(set)
    for line in lines(data.work / "bert-base-chinese_s2t_dict.txt"):
        parts = line.split("\t")
        if len(parts) >= 2 and len(parts[0]) == len(parts[1]) == 1 and parts[0] != parts[1]:
            back[parts[1]].add(parts[0])
    return {t: next(iter(s)) for t, s in sorted(back.items()) if len(s) == 1 and t not in used}


def export(a):
    work, out = Path(a.work), Path(a.out_dir)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    data = Data(work)
    tokenizer = new_tokenizer()

    model = new_model(data, work, attn_implementation="eager")
    model.load_state_dict(torch.load(work / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    history, finished = [], False
    if (work / "state.pt").exists():
        s = torch.load(work / "state.pt", map_location="cpu", weights_only=True)
        history, finished = s["history"], s["step"] == s["total"]
        del s
    if not finished:
        log("WARNING: training did not reach its last step")

    onnx = work / "g2pw.onnx"
    example = tensors(data.batch(data.encode([("重要", 0, data.label("zhong4"), "A")], tokenizer))[0])
    axes = {k: {0: "batch", 1: "length"} for k in INPUTS[:3]}
    axes.update({k: {0: "batch"} for k in INPUTS[3:] + ["probs"]})
    torch.onnx.export(ForExport(model), tuple(example[k] for k in INPUTS), str(onnx), opset_version=14,
                      do_constant_folding=True, input_names=INPUTS, output_names=["probs"], dynamic_axes=axes, dynamo=False)

    test = data.split("test")
    seen = {r[0] for name in ("train", "dev") for r in data.split(name)}
    if a.limit:
        test = test[:a.limit]
    poly = [k for k, r in enumerate(test) if is_poly(data, r)]
    samples = data.encode([test[k] for k in poly], tokenizer)
    fresh = [k for k, r in enumerate(test) if r[0] not in seen]

    def score(run):
        t = time.time()
        pred = [data.mono.get(r[0][r[1]]) for r in test]
        for k, p in zip(poly, predict(run, data, samples)):
            pred[k] = data.labels[p]
        ms = 1000 * (time.time() - t) / len(poly)
        ok = [p == r[2] for p, r in zip(pred, test)]

        def pct(idx):
            return round(100 * sum(ok[k] for k in idx) / max(1, len(idx)), 2)
        return {"all": pct(range(len(test))), "multi_reading": pct(poly), "sentence_not_in_train_or_dev": pct(fresh),
                "ms_per_model_call": round(ms, 1)}, pred

    scores = {}
    scores["onnx fp32"], pred = score(onnx_runner(onnx))
    log("onnx fp32", scores["onnx fp32"])

    t2s = traditional_to_simplified(data, [r[0] for name in ("train", "dev", "test") for r in data.split(name)])
    common = {
        "POLYPHONIC_CHARS.txt": "".join(f"{c}\t{r}\n" for c in data.chars for r in data.poly[c]),
        "MONOPHONIC_CHARS.txt": "".join(f"{c}\t{r}\n" for c, r in sorted(data.mono.items())),
        # Empty on purpose: the v2 table holds Taiwan readings. It has to exist because the app unpacks over an old pack.
        "char_bopomofo_dict.json": "{}\n",
        "bopomofo_to_pinyin_wo_tune_dict.json": (work / "bopomofo_to_pinyin_wo_tune_dict.json").read_text(encoding="utf-8"),
        "bert-base-chinese_s2t_dict.txt": "".join(f"{t}\t{s}\n" for t, s in t2s.items()),
        "config.py": CONFIG,
    }
    from huggingface_hub import hf_hub_download
    vocab = hf_hub_download(ENCODER, "vocab.txt", revision=ENCODER_REVISION)

    for kind, flags, zip_name in (("fp16", ["--fp16"], "g2pw-model.zip"),
                                  ("int8", ["--weightQuantBits", "8", "--weightQuantAsymmetric"], "g2pw-model-int8.zip")):
        folder = out / kind
        folder.mkdir()
        subprocess.run([a.mnnconvert, "-f", "ONNX", "--modelFile", str(onnx), "--MNNModel", str(folder / "g2pw.mnn"),
                        "--bizCode", "g2pw"] + flags, check=True)
        scores["mnn " + kind], _ = score(mnn_runner(folder / "g2pw.mnn"))
        log("mnn", kind, scores["mnn " + kind])
        for name, text in common.items():
            (folder / name).write_text(text, encoding="utf-8", newline="\n")
        shutil.copy(vocab, folder / "vocab.txt")
        files = sorted(folder.iterdir())
        manifest = {
            "model": "g2pW retrained on CPP (mainland readings, simplified text)", "weights": kind,
            "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "commit": os.environ.get("GITHUB_SHA"), "encoder": f"{ENCODER}@{ENCODER_REVISION}",
            "dataset": f"kakaobrain/g2pM@{G2PM_COMMIT}", "code": f"GitYCC/g2pW@{G2PW_COMMIT}",
            "polyphonic_format": "bopomofo", "script": "simplified",
            "cpp_test": scores["mnn " + kind],
            "files": [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files],
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        with zipfile.ZipFile(out / zip_name, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files + [folder / "manifest.json"]:
                z.write(p, p.name)

    errors = defaultdict(list)
    for p, r in zip(pred, test):
        if p != r[2]:
            errors[r[0][r[1]]].append((r[2], p))
    L = ["Retrained on the [CPP dataset](https://github.com/kakaobrain/g2pM): mainland-standard readings, simplified text.", "",
         f"| CPP test ({len(test)} sentences) | all | characters with 2+ readings ({len(poly)}) "
         f"| sentences not in train/dev ({len(fresh)}) | ms / model call (runner) |",
         "|---|---|---|---|---|",
         f"| previous model (g2pw-model-v1) | {BASELINE}% | | | |"]
    for name, s in scores.items():
        L.append(f"| {name} | {s['all']}% | {s['multi_reading']}% | {s['sentence_not_in_train_or_dev']}% | {s['ms_per_model_call']} |")
    L += ["", f"- `g2pw-model.zip`: fp16 weights, {(out / 'g2pw-model.zip').stat().st_size / 1e6:.0f} MB",
          f"- `g2pw-model-int8.zip`: int8 weights, {(out / 'g2pw-model-int8.zip').stat().st_size / 1e6:.0f} MB", "",
          f"Same file names, label format and model inputs as the earlier packs. It covers the {len(data.readings)} "
          f"characters of CPP ({len(data.chars)} through the model, {len(data.mono)} with one fixed reading) and gives no "
          "reading for others, such as 血 一 不 法 期, so the caller has to fall back to a dictionary there.", "",
          f"`bert-base-chinese_s2t_dict.txt` maps traditional to simplified in this pack. Encoder: {ENCODER} (Apache-2.0). "
          "Model code: [GitYCC/g2pW](https://github.com/GitYCC/g2pW) (Apache-2.0)."]
    (out / "release.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    R = L + ["", "Dev accuracy by step (characters with 2+ readings): " + ", ".join(f"{s}: {100 * v:.2f}%" for s, v in history), "",
             "Most frequent errors (onnx fp32):", "", "| char | errors | first: gold -> predicted |", "|---|---|---|"]
    for c, e in sorted(errors.items(), key=lambda kv: -len(kv[1]))[:20]:
        R.append(f"| {c} | {len(e)} | {e[0][0]} -> {e[0][1]} |")
    (out / "report.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    log("\n".join(R))

    worst = min(scores[k]["all"] for k in ("mnn fp16", "mnn int8"))
    if not a.limit and (worst <= BASELINE or worst < scores["onnx fp32"]["all"] - 0.3):
        sys.exit(f"ERROR: not releasing: worst MNN score {worst}%, ONNX {scores['onnx fp32']['all']}%, previous model {BASELINE}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.set_defaults(run=train)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--head-lr", type=float, default=1e-3)
    t.add_argument("--minutes", type=float, default=320)
    e = sub.add_parser("export")
    e.set_defaults(run=export)
    e.add_argument("--out-dir", default="build/g2pw-train/out")
    e.add_argument("--mnnconvert", default="mnnconvert")
    for p in (t, e):
        p.add_argument("--work", default="build/g2pw-train")
        p.add_argument("--limit", type=int, default=0, help="use only the first N sentences (smoke test)")
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
