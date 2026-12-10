#!/usr/bin/env python3
"""
Compare zh->en translation engines for Pop-Up OCR on the same sentences.

Subcommands (each writes/reads plain text files, one sentence per line, under --dir):
  prepare  --n N               fetch the first N lines of WMT20 (news) and WMT22 (mixed domains:
                               conversation, e-commerce, social, news) zh-en via sacrebleu
                               -> src_<set>.txt, ref_<set>.txt
  bergamot                     Mozilla's zh-en base-memory model (the one the app downloads),
                               run with slimt like the app (6 enc / 4 dec / ffn 2 / 8 heads)
                               -> hyp_bergamot_<set>.txt
  quickmt                      the app's quickmt int8 ONNX package (release quickmt-zh-en-v1),
                               greedy decoding exactly like QuickMtTranslator
                               -> hyp_quickmt_<set>.txt
  score                        BLEU, chrF (sacrebleu) and COMET (Unbabel/wmt22-comet-da) for every
                               hyp_<system>_<set>.txt found -> report.md
VoxNexus hypotheses (hyp_voxnexus_<set>.txt) are produced by voxnexus-mt-cli in the workflow.
Each translate step also writes time_<system>_<set>.txt (seconds).
"""

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

SETS = ("wmt20", "wmt22")
SET_NOTES = {"wmt20": "news", "wmt22": "conversation, e-commerce, social, news"}

BERGAMOT_BASE = ("https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/"
                 "models/zh-en/cjk_retrain_base-memory_cNY_yaJCStGwnTeXgW8A5w/exported/")
BERGAMOT_FILES = ("model.zhen.intgemm.alphas.bin", "vocab.zhen.spm", "lex.50.50.zhen.s2t.bin")
QUICKMT_ZIP = "https://github.com/infdeskj5/pinyin-mnn/releases/download/quickmt-zh-en-v1/quickmt-zh-en.zip"
QUICKMT_REPO, QUICKMT_REV = "quickmt/quickmt-zh-en", "c27cc8024e01a047733a1e34796e2ab19d74b237"


def read_lines(p):
    return Path(p).read_text(encoding="utf-8").split("\n")[:-1]


def write_lines(p, lines):
    Path(p).write_text("".join(l.replace("\n", " ") + "\n" for l in lines), encoding="utf-8")


def prepare(d, n):
    for s in SETS:
        echo = lambda side: subprocess.run(
            [sys.executable, "-m", "sacrebleu", "-t", s, "-l", "zh-en", "--echo", side],
            check=True, capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
        src, ref = echo("src"), echo("ref")
        assert len(src) == len(ref), (s, len(src), len(ref))
        write_lines(d / f"src_{s}.txt", src[:n])
        write_lines(d / f"ref_{s}.txt", ref[:n])
        print(f"{s}: {min(n, len(src))} of {len(src)} sentences")


def timed(d, system, s, fn, src):
    t0 = time.time()
    hyps = fn(src)
    secs = time.time() - t0
    write_lines(d / f"hyp_{system}_{s}.txt", hyps)
    (d / f"time_{system}_{s}.txt").write_text(f"{secs:.1f}\n")
    print(f"{system} {s}: {len(src)} sentences in {secs:.0f} s")


def bergamot(d):
    import slimt

    mdir = d / "bergamot-model"
    mdir.mkdir(exist_ok=True)
    for f in BERGAMOT_FILES:
        if not (mdir / f).exists():
            with urllib.request.urlopen(BERGAMOT_BASE + f + ".gz") as r:
                (mdir / f).write_bytes(gzip.decompress(r.read()))
    cfg = slimt.Config()
    cfg.encoder_layers, cfg.decoder_layers, cfg.feed_forward_depth, cfg.num_heads = 6, 4, 2, 8
    pkg = slimt.Package(model=str(mdir / BERGAMOT_FILES[0]), vocabulary=str(mdir / BERGAMOT_FILES[1]),
                        shortlist=str(mdir / BERGAMOT_FILES[2]))
    model = slimt.Model(cfg, pkg)
    service = slimt.Service(workers=1, cache_size=0)

    def run(src):
        # One call per sentence, like the app (it sends the OCR text and slimt splits it).
        return [service.translate(model, [x], html=False)[0].target.text for x in src]

    for s in SETS:
        timed(d, "bergamot", s, run, read_lines(d / f"src_{s}.txt"))


def quickmt(d):
    import numpy as np
    import onnxruntime as ort
    import sentencepiece as spm
    from huggingface_hub import hf_hub_download

    mdir = d / "quickmt-model"
    if not (mdir / "model.json").exists():
        zpath = d / "quickmt.zip"
        urllib.request.urlretrieve(QUICKMT_ZIP, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(mdir)
    meta = json.loads((mdir / "model.json").read_text(encoding="utf-8"))
    piece_to_id = {}
    for line in (mdir / "src_spm.tsv").read_text(encoding="utf-8").split("\n"):
        parts = line.split("\t")
        if len(parts) == 4 and int(parts[3]) >= 0:
            piece_to_id[parts[0]] = int(parts[3])
    tgt_vocab = (mdir / "tgt_vocab.txt").read_text(encoding="utf-8").split("\n")[:-1]
    sp_src = spm.SentencePieceProcessor(model_file=hf_hub_download(QUICKMT_REPO, "eole-model/zh.spm.model", revision=QUICKMT_REV))
    sp_tgt = spm.SentencePieceProcessor(model_file=hf_hub_download(QUICKMT_REPO, "eole-model/en.spm.model", revision=QUICKMT_REV))

    so = ort.SessionOptions()
    so.log_severity_level = 3
    enc = ort.InferenceSession(str(mdir / "encoder.onnx"), so)
    dec = ort.InferenceSession(str(mdir / "decoder.onnx"), so)
    n, heads, dh = meta["decoder_layers"], meta["heads"], meta["head_dim"]
    bos, eos, unk = meta["tgt_bos"], meta["tgt_eos"], meta["src_unk"]
    specials = {bos, eos, meta["tgt_unk"]}

    def one(sent):
        ids = [piece_to_id.get(p, unk) for p in sp_src.encode(sent, out_type=str)][:250]
        if not ids:
            return ""
        cross = enc.run(None, {"src_ids": np.array([ids], np.int64)})
        past = [np.zeros((1, heads, 0, dh), np.float32) for _ in range(2 * n)]
        token, out = bos, []
        for step in range(min(meta["max_positions"] - 1, len(ids) * 2 + 16)):
            f = {"token": np.array([[token]], np.int64), "step": np.array([step], np.int64)}
            for i in range(n):
                f[f"past_k_{i}"], f[f"past_v_{i}"] = past[2 * i], past[2 * i + 1]
                f[f"cross_k_{i}"], f[f"cross_v_{i}"] = cross[2 * i], cross[2 * i + 1]
            res = dec.run(None, f)
            token = int(np.argmax(res[0][0]))
            if token == eos:
                break
            out.append(token)
            past = res[1:]
        return sp_tgt.decode_pieces([tgt_vocab[t] for t in out if t not in specials])

    for s in SETS:
        timed(d, "quickmt", s, lambda src: [one(x) for x in src], read_lines(d / f"src_{s}.txt"))


def score(d):
    import sacrebleu
    from comet import download_model, load_from_checkpoint

    comet = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    systems = sorted({p.name.split("_")[1] for p in d.glob("hyp_*_*.txt")})
    order = [x for x in ("bergamot", "quickmt", "voxnexus") if x in systems] + [x for x in systems if x not in ("bergamot", "quickmt", "voxnexus")]
    lines = ["# zh -> en: Bergamot vs quickmt vs VoxNexus-MT-0.6B", "",
             "Greedy decoding for every system, one sentence per call. COMET = Unbabel/wmt22-comet-da x 100.",
             "Times are on the GitHub runner (x86, different runtimes), not on a phone.", ""]
    examples = {}
    for s in SETS:
        src, ref = read_lines(d / f"src_{s}.txt"), read_lines(d / f"ref_{s}.txt")
        lines += [f"## {s} zh-en, first {len(src)} sentences ({SET_NOTES[s]})", "",
                  "| system | COMET | BLEU | chrF | time |", "|---|---|---|---|---|"]
        for system in order:
            hp = d / f"hyp_{system}_{s}.txt"
            if not hp.exists():
                lines.append(f"| {system} | (failed) | | | |")
                continue
            hyp = read_lines(hp)
            if len(hyp) != len(src):
                lines.append(f"| {system} | (got {len(hyp)} lines for {len(src)} sentences) | | | |")
                continue
            data = [{"src": a, "mt": b, "ref": c} for a, b, c in zip(src, hyp, ref)]
            cs = comet.predict(data, batch_size=32, gpus=0, progress_bar=False).system_score * 100
            bleu = sacrebleu.corpus_bleu(hyp, [ref]).score
            chrf = sacrebleu.corpus_chrf(hyp, [ref]).score
            tp = d / f"time_{system}_{s}.txt"
            secs = f"{float(tp.read_text()):.0f} s" if tp.exists() else ""
            lines.append(f"| {system} | {cs:.2f} | {bleu:.2f} | {chrf:.2f} | {secs} |")
            examples.setdefault(s, {})[system] = hyp
            print(f"{s} {system}: COMET {cs:.2f} BLEU {bleu:.2f} chrF {chrf:.2f}")
        lines.append("")
    lines += ["## Examples (every 50th sentence)", ""]
    for s, by_sys in examples.items():
        src, ref = read_lines(d / f"src_{s}.txt"), read_lines(d / f"ref_{s}.txt")
        for i in range(0, len(src), 50):
            lines += [f"- **{s} #{i}** {src[i]}", f"  - ref: {ref[i]}"]
            lines += [f"  - {system}: {hyp[i]}" for system, hyp in by_sys.items()]
    (d / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "bergamot", "quickmt", "score"])
    ap.add_argument("--dir", default="build/eval")
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    {"prepare": lambda: prepare(d, a.n), "bergamot": lambda: bergamot(d),
     "quickmt": lambda: quickmt(d), "score": lambda: score(d)}[a.cmd]()


if __name__ == "__main__":
    main()
