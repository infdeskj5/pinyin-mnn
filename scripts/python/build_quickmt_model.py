#!/usr/bin/env python3
"""
Build an ONNX version of quickmt/quickmt-zh-en for the Android app (ONNX Runtime).

Source model (CC-BY-4.0, https://huggingface.co/quickmt/quickmt-zh-en):
  200M-parameter encoder-decoder transformer trained with eole:
  12 encoder layers, 2 decoder layers, d_model 768, 8 heads, FFN 4096 (GELU),
  pre-norm, sinusoidal (interleaved) positions, separate 32k SentencePiece vocabs.
  FLORES-200 zh->en (model card): BLEU 30.0, chrF2 58.4, COMET22 86.7.
  Firefox/Bergamot zh-en base-memory scores BLEU 27.6 on FLORES (Mozilla's eval).

The repo only ships eole (safetensors) and CTranslate2 weights, so this script re-implements
the eole transformer in PyTorch (mirroring eole 0.6: encoders/transformer.py,
decoders/transformer.py, modules/embeddings.py), loads the checkpoint, and exports:

  encoder.onnx
    in : src_ids        int64 [1, S]
    out: cross_k_{i}, cross_v_{i}  float [1, H, S, Dh]  for every decoder layer i
         (the decoder's cross-attention keys/values, computed once per sentence)

  decoder.onnx  (one step, with self-attention KV cache)
    in : token int64 [1, 1], step int64 [1],
         past_k_{i}, past_v_{i} float [1, H, T, Dh]   (T = 0 on the first step)
         cross_k_{i}, cross_v_{i}
    out: logits float [1, V], present_k_{i}, present_v_{i} float [1, H, T+1, Dh]

A dynamically quantised int8 copy is also made (MatMul/Gemm/Gather weights; LayerNorm/softmax
stay fp32), and each variant is packaged in its own zip (--int8-zip, --fp32-zip).

Before packaging, the ONNX models are checked against the official CTranslate2 build of the
same model (greedy decoding): the fp32 export must reproduce CT2 exactly, and the int8 export's
agreement is reported. With --eval-sentences N, both variants also translate the first N
sentences of a WMT zh-en news test set (via sacrebleu) and BLEU/chrF against the human
references, plus how often int8 and fp32 give the identical output, go to --eval-report.

Output (<out-dir>/<variant>/, zipped to --int8-zip / --fp32-zip):
  encoder.onnx, decoder.onnx        int8 or fp32
  src_spm.tsv                       piece \\t score \\t type \\t model_id   (source tokenizer)
  tgt_vocab.txt                     target pieces, one per line, in model id order
  model.json                        dims + special token ids for the app
  manifest.json, README.txt, LICENSE.txt (attribution, CC-BY-4.0)
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

REPO = "quickmt/quickmt-zh-en"
DEFAULT_REVISION = "c27cc8024e01a047733a1e34796e2ab19d74b237"

VERIFY_SENTENCES = [
    "他还在银行工作，不过最近打算辞职去开一家小咖啡店。",
    "这个东西一点都不好吃。",
    "今天天气很好，我们一起去公园散步吧。",
    "请把窗户关上，外面太吵了。",
    "我昨天在书店买了三本关于中国历史的书。",
    "如果明天下雨，比赛就会推迟到下周。",
    "你知道最近的地铁站在哪里吗？",
    "这部电影的结局让所有观众都感到意外。",
    "他说他已经吃过饭了，不用等他。",
    "公司计划在2026年推出新的智能手机。",
    "我们应该尊重每个人的选择。",
    "猫在沙发上睡得很香。",
]


# --------------------------------------------------------------------------------------------
# Model (eole transformer, inference only, batch size 1)
# --------------------------------------------------------------------------------------------

def sinusoidal_interleaved(max_len, dim):
    pe = torch.zeros(max_len, dim)
    position = torch.arange(0, max_len).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * -(math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class Lin(nn.Module):
    """Linear layer whose bias is optional, decided by the checkpoint."""

    def __init__(self, sd, prefix):
        super().__init__()
        self.weight = nn.Parameter(sd[prefix + ".weight"].float(), requires_grad=False)
        b = sd.get(prefix + ".bias")
        self.bias = nn.Parameter(b.float(), requires_grad=False) if b is not None else None

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class LN(nn.Module):
    def __init__(self, sd, prefix, eps):
        super().__init__()
        self.weight = nn.Parameter(sd[prefix + ".weight"].float(), requires_grad=False)
        b = sd.get(prefix + ".bias")
        self.bias = nn.Parameter(b.float(), requires_grad=False) if b is not None else None
        self.eps = eps
        self.dim = int(self.weight.shape[0])  # static, so the ONNX exporter sees a constant shape

    def forward(self, x):
        return F.layer_norm(x, (self.dim,), self.weight, self.bias, self.eps)


class MLP(nn.Module):
    def __init__(self, sd, prefix):
        super().__init__()
        self.up = Lin(sd, prefix + ".gate_up_proj")
        self.down = Lin(sd, prefix + ".down_proj")

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


def split_heads(x, heads):  # [1, L, D] -> [1, H, L, Dh]
    b, l, d = x.shape
    return x.view(b, l, heads, d // heads).transpose(1, 2)


def merge_heads(x):  # [1, H, L, Dh] -> [1, L, D]
    b, h, l, dh = x.shape
    return x.transpose(1, 2).reshape(b, l, h * dh)


def attention(q, k, v):
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    return torch.matmul(torch.softmax(scores, dim=-1), v)


class EncoderLayer(nn.Module):
    def __init__(self, sd, p, heads, eps):
        super().__init__()
        self.heads = heads
        self.ln1 = LN(sd, p + ".input_layernorm", eps)
        self.q = Lin(sd, p + ".self_attn.linear_query")
        self.k = Lin(sd, p + ".self_attn.linear_keys")
        self.v = Lin(sd, p + ".self_attn.linear_values")
        self.o = Lin(sd, p + ".self_attn.final_linear")
        self.ln2 = LN(sd, p + ".post_attention_layernorm", eps)
        self.mlp = MLP(sd, p + ".mlp")

    def forward(self, x):
        h = self.ln1(x)
        a = attention(split_heads(self.q(h), self.heads), split_heads(self.k(h), self.heads), split_heads(self.v(h), self.heads))
        x = x + self.o(merge_heads(a))
        return x + self.mlp(self.ln2(x))


class DecoderLayer(nn.Module):
    def __init__(self, sd, p, heads, eps):
        super().__init__()
        self.heads = heads
        self.ln1 = LN(sd, p + ".input_layernorm", eps)
        self.q = Lin(sd, p + ".self_attn.linear_query")
        self.k = Lin(sd, p + ".self_attn.linear_keys")
        self.v = Lin(sd, p + ".self_attn.linear_values")
        self.o = Lin(sd, p + ".self_attn.final_linear")
        self.ln_ctx = LN(sd, p + ".precontext_layernorm", eps)
        self.cq = Lin(sd, p + ".context_attn.linear_query")
        self.ck = Lin(sd, p + ".context_attn.linear_keys")
        self.cv = Lin(sd, p + ".context_attn.linear_values")
        self.co = Lin(sd, p + ".context_attn.final_linear")
        self.ln2 = LN(sd, p + ".post_attention_layernorm", eps)
        self.mlp = MLP(sd, p + ".mlp")

    def cross_kv(self, memory):
        return split_heads(self.ck(memory), self.heads), split_heads(self.cv(memory), self.heads)

    def forward(self, x, past_k, past_v, cross_k, cross_v):
        h = self.ln1(x)
        k = torch.cat([past_k, split_heads(self.k(h), self.heads)], dim=2)
        v = torch.cat([past_v, split_heads(self.v(h), self.heads)], dim=2)
        a = attention(split_heads(self.q(h), self.heads), k, v)
        x = x + self.o(merge_heads(a))
        c = attention(split_heads(self.cq(self.ln_ctx(x)), self.heads), cross_k, cross_v)
        x = x + self.co(merge_heads(c))
        x = x + self.mlp(self.ln2(x))
        return x, k, v


class Encoder(nn.Module):
    def __init__(self, sd, cfg, dec_layers):
        super().__init__()
        d, heads, eps = cfg["hidden_size"], cfg["heads"], cfg["eps"]
        self.scale = math.sqrt(d)
        self.emb = nn.Parameter(sd[cfg["src_emb_key"]].float(), requires_grad=False)
        self.register_buffer("pe", sinusoidal_interleaved(cfg["max_len"], d))
        self.layers = nn.ModuleList(EncoderLayer(sd, f"encoder.transformer_layers.{i}", heads, eps) for i in range(cfg["enc_layers"]))
        self.ln = LN(sd, "encoder.layer_norm", eps)
        self.dec_layers = dec_layers  # only their cross-attention K/V projections are used here

    def forward(self, src_ids):
        x = F.embedding(src_ids, self.emb) * self.scale + self.pe[: src_ids.shape[1]].unsqueeze(0)
        for layer in self.layers:
            x = layer(x)
        memory = self.ln(x)
        outs = []
        for dl in self.dec_layers:
            k, v = dl.cross_kv(memory)
            outs += [k, v]
        return tuple(outs)


class DecoderStep(nn.Module):
    def __init__(self, sd, cfg, layers):
        super().__init__()
        d, eps = cfg["hidden_size"], cfg["eps"]
        self.scale = math.sqrt(d)
        self.emb = nn.Parameter(sd[cfg["tgt_emb_key"]].float(), requires_grad=False)
        self.register_buffer("pe", sinusoidal_interleaved(cfg["max_len"], d))
        self.layers = layers
        self.ln = LN(sd, "decoder.layer_norm", eps)
        self.gen = Lin(sd, cfg["generator_key"])

    def forward(self, token, step, *caches):
        n = len(self.layers)
        past = caches[: 2 * n]
        cross = caches[2 * n:]
        x = F.embedding(token, self.emb) * self.scale + self.pe.index_select(0, step).unsqueeze(0)
        presents = []
        for i, layer in enumerate(self.layers):
            x, k, v = layer(x, past[2 * i], past[2 * i + 1], cross[2 * i], cross[2 * i + 1])
            presents += [k, v]
        logits = self.gen(self.ln(x))[:, -1, :]
        return (logits, *presents)


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_key(sd, candidates):
    for c in candidates:
        if c in sd:
            return c
    raise KeyError(f"none of {candidates} in checkpoint")


def load_vocab(vocab_json):
    """eole vocab.json -> (src list, tgt list)."""
    with open(vocab_json, encoding="utf-8") as f:
        v = json.load(f)
    src, tgt = v["src"], v["tgt"]
    # Entries may be plain tokens or [token, count] pairs depending on the eole version.
    norm = lambda lst: [t[0] if isinstance(t, (list, tuple)) else t for t in lst]
    return norm(src), norm(tgt)


def greedy_onnx(enc, dec, src_ids, n_layers, heads, dh, bos, eos, max_len):
    feeds = {"src_ids": np.array([src_ids], dtype=np.int64)}
    cross = enc.run(None, feeds)
    past = [np.zeros((1, heads, 0, dh), np.float32) for _ in range(2 * n_layers)]
    token, out = bos, []
    for step in range(max_len):
        f = {"token": np.array([[token]], np.int64), "step": np.array([step], np.int64)}
        for i in range(n_layers):
            f[f"past_k_{i}"], f[f"past_v_{i}"] = past[2 * i], past[2 * i + 1]
            f[f"cross_k_{i}"], f[f"cross_v_{i}"] = cross[2 * i], cross[2 * i + 1]
        res = dec.run(None, f)
        token = int(np.argmax(res[0][0]))
        if token == eos:
            break
        out.append(token)
        past = res[1:]
    return out


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--int8-zip", help="write the int8 package here")
    ap.add_argument("--fp32-zip", help="write the fp32 (unquantised) package here")
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--eval-sentences", type=int, default=0, help="compare int8 vs fp32 on this many WMT zh-en sentences")
    ap.add_argument("--eval-report", help="markdown file for the int8-vs-fp32 comparison")
    ap.add_argument("--skip-verify", action="store_true", help="skip the CTranslate2 comparison")
    ap.add_argument("--max-len", type=int, default=512, help="positional table size (tokens)")
    ap.add_argument("--local-dir", help="use already-downloaded repo files from this directory (testing)")
    args = ap.parse_args()
    if not args.int8_zip and not args.fp32_zip:
        ap.error("give --int8-zip and/or --fp32-zip")
    want_int8 = bool(args.int8_zip) or args.eval_sentences > 0

    out = Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    work = out.parent / (out.name + "-work")
    work.mkdir(parents=True, exist_ok=True)

    def dl(name):
        if args.local_dir:
            return str(Path(args.local_dir) / name)
        return hf_hub_download(REPO, name, revision=args.revision)

    print(f"Downloading {REPO}@{args.revision} ...")
    ckpt = dl("eole-model/model.00.safetensors")
    vocab_json = dl("eole-model/vocab.json")
    src_spm = dl("eole-model/zh.spm.model")
    tgt_spm = dl("eole-model/en.spm.model")
    model_cfg = json.load(open(dl("eole-model/config.json"), encoding="utf-8"))["model"]

    sd = load_file(ckpt)
    print(f"checkpoint: {len(sd)} tensors")
    for k in sorted(sd)[:12]:
        print("  ", k, tuple(sd[k].shape))

    cfg = {
        "hidden_size": model_cfg["hidden_size"],
        "heads": model_cfg["heads"],
        "enc_layers": model_cfg["encoder"]["layers"],
        "dec_layers": model_cfg["decoder"]["layers"],
        "eps": float(model_cfg.get("norm_eps", 1e-6)),
        "max_len": args.max_len,
        "src_emb_key": find_key(sd, ["src_emb.embeddings.weight", "encoder.embeddings.make_embedding.emb_luts.0.weight"]),
        "tgt_emb_key": find_key(sd, ["tgt_emb.embeddings.weight", "decoder.embeddings.make_embedding.emb_luts.0.weight"]),
        "generator_key": "generator",
    }
    find_key(sd, ["generator.weight"])
    d, heads = cfg["hidden_size"], cfg["heads"]
    dh = d // heads
    n_dec = cfg["dec_layers"]
    print("config:", cfg)

    src_vocab, tgt_vocab = load_vocab(vocab_json)
    src_vocab_size = sd[cfg["src_emb_key"]].shape[0]
    tgt_vocab_size = sd[cfg["tgt_emb_key"]].shape[0]
    print(f"vocab: src {len(src_vocab)} (emb {src_vocab_size}), tgt {len(tgt_vocab)} (emb {tgt_vocab_size})")
    src_index = {t: i for i, t in enumerate(src_vocab)}
    tgt_index = {t: i for i, t in enumerate(tgt_vocab)}
    specials = {
        "src_unk": src_index["<unk>"],
        "tgt_unk": tgt_index["<unk>"],
        "tgt_bos": tgt_index["<s>"],
        "tgt_eos": tgt_index["</s>"],
        "src_eos": src_index.get("</s>", -1),
    }
    print("specials:", specials)

    dec_layers = nn.ModuleList(DecoderLayer(sd, f"decoder.transformer_layers.{i}", heads, cfg["eps"]) for i in range(n_dec))
    encoder = Encoder(sd, cfg, dec_layers).eval()
    decoder = DecoderStep(sd, cfg, dec_layers).eval()

    # ---------------- ONNX export ----------------
    enc_fp32 = work / "encoder_fp32.onnx"
    dec_fp32 = work / "decoder_fp32.onnx"
    cross_names = [n for i in range(n_dec) for n in (f"cross_k_{i}", f"cross_v_{i}")]
    past_names = [n for i in range(n_dec) for n in (f"past_k_{i}", f"past_v_{i}")]
    present_names = [n for i in range(n_dec) for n in (f"present_k_{i}", f"present_v_{i}")]

    with torch.no_grad():
        dummy_src = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
        torch.onnx.export(
            encoder, (dummy_src,), str(enc_fp32),
            input_names=["src_ids"], output_names=cross_names,
            dynamic_axes={"src_ids": {1: "src_len"}, **{n: {2: "src_len"} for n in cross_names}},
            opset_version=17, dynamo=False,
        )
        cross = encoder(dummy_src)
        past = [torch.zeros(1, heads, 3, dh) for _ in range(2 * n_dec)]
        torch.onnx.export(
            decoder, (torch.tensor([[1]]), torch.tensor([3]), *past, *cross), str(dec_fp32),
            input_names=["token", "step", *past_names, *cross_names],
            output_names=["logits", *present_names],
            dynamic_axes={
                **{n: {2: "past_len"} for n in past_names},
                **{n: {2: "src_len"} for n in cross_names},
                **{n: {2: "total_len"} for n in present_names},
            },
            opset_version=17, dynamo=False,
        )
    print("exported fp32 ONNX:", enc_fp32.stat().st_size >> 20, "MB +", dec_fp32.stat().st_size >> 20, "MB")

    # ---------------- int8 quantisation ----------------
    enc_q = work / "encoder_int8.onnx"
    dec_q = work / "decoder_int8.onnx"
    if want_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        for src, dst in ((enc_fp32, enc_q), (dec_fp32, dec_q)):
            quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm", "Gather"], per_channel=True)
        print("quantised int8:", enc_q.stat().st_size >> 20, "MB +", dec_q.stat().st_size >> 20, "MB")

    # ---------------- tokenizer exports ----------------
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as spm_pb2

    sp_src = spm.SentencePieceProcessor(model_file=src_spm)
    sp_tgt = spm.SentencePieceProcessor(model_file=tgt_spm)
    proto = spm_pb2.ModelProto()
    proto.ParseFromString(open(src_spm, "rb").read())
    model_type = proto.trainer_spec.model_type
    norm = proto.normalizer_spec
    print(f"src spm: type={model_type} (1=unigram) normalizer={norm.name} byte_fallback={proto.trainer_spec.byte_fallback} "
          f"dummy_prefix={norm.add_dummy_prefix} remove_ws={norm.remove_extra_whitespaces}")
    if model_type != 1:
        sys.exit("source SentencePiece model is not unigram; the app's tokenizer only supports unigram")

    missing = 0
    shared = work / "shared"
    shared.mkdir(exist_ok=True)
    with open(shared / "src_spm.tsv", "w", encoding="utf-8", newline="\n") as f:
        for p in proto.pieces:
            mid = src_index.get(p.piece, -1)
            if mid < 0 and p.type == 1:
                missing += 1
            if "\t" in p.piece or "\n" in p.piece:
                continue
            f.write(f"{p.piece}\t{p.score}\t{p.type}\t{mid}\n")
    print(f"src_spm.tsv: {len(proto.pieces)} pieces, {missing} normal pieces not in model vocab")
    with open(shared / "tgt_vocab.txt", "w", encoding="utf-8", newline="\n") as f:
        for t in tgt_vocab:
            f.write(t.replace("\n", " ") + "\n")

    model_json = {
        "source": f"https://huggingface.co/{REPO}",
        "revision": args.revision,
        "license": "CC-BY-4.0",
        "hidden_size": d, "heads": heads, "head_dim": dh,
        "encoder_layers": cfg["enc_layers"], "decoder_layers": n_dec,
        "max_positions": args.max_len,
        "src_vocab_size": int(src_vocab_size), "tgt_vocab_size": int(tgt_vocab_size),
        "src_add_eos": False,  # CTranslate2 config: add_source_bos/eos = false
        "byte_fallback": bool(proto.trainer_spec.byte_fallback),
        **specials,
    }

    # ---------------- verification against CTranslate2 ----------------
    if not args.skip_verify:
        import ctranslate2
        import onnxruntime as ort

        ct2_dir = Path(dl("model.bin")).parent
        for name in ("config.json", "source_vocabulary.json", "target_vocabulary.json"):
            dl(name)
        ct2 = ctranslate2.Translator(str(ct2_dir), device="cpu", compute_type="float32")

        def run_check(enc_path, dec_path, label):
            enc, dec = ort_sessions(enc_path, dec_path)
            exact, rows = 0, []
            for sent in VERIFY_SENTENCES:
                pieces = sp_src.encode(sent, out_type=str)
                ids = [src_index.get(p, specials["src_unk"]) for p in pieces]
                ours = greedy_onnx(enc, dec, ids, n_dec, heads, dh, specials["tgt_bos"], specials["tgt_eos"], 256)
                ours_txt = sp_tgt.decode([tgt_vocab[i] for i in ours]) if ours else ""
                ref = ct2.translate_batch([pieces], beam_size=1, max_decoding_length=256)[0].hypotheses[0]
                ref_txt = sp_tgt.decode(ref)
                same = [tgt_vocab[i] for i in ours] == ref
                exact += same
                rows.append((sent, ours_txt, ref_txt, same))
            print(f"\n[{label}] {exact}/{len(VERIFY_SENTENCES)} identical to CTranslate2 greedy")
            for sent, o, r, same in rows:
                print(f"  {'OK ' if same else 'DIF'} {sent}\n      onnx: {o}\n      ct2 : {r}")
            return exact

        fp32_exact = run_check(enc_fp32, dec_fp32, "fp32")
        if fp32_exact < len(VERIFY_SENTENCES) - 1:
            sys.exit("fp32 ONNX export does not reproduce CTranslate2 -- refusing to package")
        if want_int8:
            run_check(enc_q, dec_q, "int8")

    # ---------------- int8 vs fp32 on real text ----------------
    if args.eval_sentences > 0:
        report = evaluate(args.eval_sentences, enc_fp32, dec_fp32, enc_q, dec_q, sp_src, sp_tgt, src_index,
                          tgt_vocab, specials, n_dec, heads, dh, args.max_len)
        print("\n" + report)
        if args.eval_report:
            Path(args.eval_report).write_text(report, encoding="utf-8")

    # ---------------- package ----------------
    variants = []
    if args.int8_zip:
        variants.append(("int8", enc_q, dec_q, args.int8_zip, "int8-dynamic-matmul"))
    if args.fp32_zip:
        variants.append(("fp32", enc_fp32, dec_fp32, args.fp32_zip, "none"))
    for name, enc_path, dec_path, zip_path, quant in variants:
        package(out / name, shared, enc_path, dec_path, Path(zip_path), {**model_json, "quantization": quant}, args.revision)


def ort_sessions(enc_path, dec_path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(enc_path), so), ort.InferenceSession(str(dec_path), so)


def load_wmt_zh_en(n):
    """First n source/reference pairs of the newest WMT zh-en news test set sacrebleu can fetch."""
    for test_set in ("wmt20", "wmt19", "wmt18"):
        try:
            echo = lambda side: subprocess.run(
                [sys.executable, "-m", "sacrebleu", "-t", test_set, "-l", "zh-en", "--echo", side],
                check=True, capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
            src, ref = echo("src"), echo("ref")
            if src and len(src) == len(ref):
                return test_set, src[:n], ref[:n]
        except Exception as e:
            print(f"could not fetch {test_set} zh-en: {e}")
    return None, [], []


def evaluate(n, enc_fp32, dec_fp32, enc_q, dec_q, sp_src, sp_tgt, src_index, tgt_vocab, specials,
             n_dec, heads, dh, max_len):
    import sacrebleu

    test_set, src, ref = load_wmt_zh_en(n)
    if not src:
        return "## int8 vs fp32\n\nSkipped: no WMT zh-en test set could be downloaded.\n"
    results = {}
    for label, e, d in (("fp32", enc_fp32, dec_fp32), ("int8", enc_q, dec_q)):
        enc, dec = ort_sessions(e, d)
        hyps, t0 = [], time.time()
        for sent in src:
            # Same limits as the app (QuickMtTranslator.translateSentence).
            ids = [src_index.get(p, specials["src_unk"]) for p in sp_src.encode(sent, out_type=str)][:250]
            steps = min(max_len - 1, len(ids) * 2 + 16)
            out = greedy_onnx(enc, dec, ids, n_dec, heads, dh, specials["tgt_bos"], specials["tgt_eos"], steps) if ids else []
            hyps.append(sp_tgt.decode([tgt_vocab[i] for i in out]) if out else "")
        results[label] = (hyps, time.time() - t0)
        print(f"[eval] {label}: {len(src)} sentences in {results[label][1]:.0f} s")

    fp, q = results["fp32"][0], results["int8"][0]
    same = sum(a == b for a, b in zip(fp, q))
    lines = [
        f"## int8 vs fp32 on {test_set} zh-en (first {len(src)} sentences, greedy)",
        "",
        "| model | BLEU | chrF | CPU time (Python ORT, runner) |",
        "|---|---|---|---|",
    ]
    for label in ("fp32", "int8"):
        hyps, secs = results[label]
        bleu = sacrebleu.corpus_bleu(hyps, [ref]).score
        chrf = sacrebleu.corpus_chrf(hyps, [ref]).score
        lines.append(f"| {label} | {bleu:.2f} | {chrf:.2f} | {secs:.0f} s |")
    lines += ["", f"Identical output: {same}/{len(src)} sentences ({100.0 * same / len(src):.1f}%).", ""]
    diffs = [(s, a, b) for s, a, b in zip(src, fp, q) if a != b]
    if diffs:
        lines += ["### Sentences where they differ (first 15)", ""]
        for s, a, b in diffs[:15]:
            lines += [f"- {s}", f"  - fp32: {a}", f"  - int8: {b}"]
    return "\n".join(lines) + "\n"


def package(out, shared, enc_path, dec_path, zpath, model_json, revision):
    out.mkdir(parents=True)
    quantised = model_json["quantization"] != "none"
    shutil.copy(enc_path, out / "encoder.onnx")
    shutil.copy(dec_path, out / "decoder.onnx")
    for name in ("src_spm.tsv", "tgt_vocab.txt"):
        shutil.copy(shared / name, out / name)
    (out / "model.json").write_text(json.dumps(model_json, indent=2), encoding="utf-8")
    (out / "LICENSE.txt").write_text(
        "quickmt-zh-en by quickmt (https://huggingface.co/quickmt/quickmt-zh-en)\n"
        "Licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0):\n"
        "https://creativecommons.org/licenses/by/4.0/\n"
        "Changes: converted from the eole checkpoint to ONNX"
        + (" and quantised to int8" if quantised else "") + ".\n",
        encoding="utf-8",
    )
    (out / "README.txt").write_text(
        f"quickmt zh->en for Pop-Up OCR (ONNX Runtime), {'int8' if quantised else 'fp32'}.\n"
        "encoder.onnx: src_ids -> cross_k_i/cross_v_i; decoder.onnx: one greedy/beam step with KV cache.\n"
        "Decoding: start with token tgt_bos at step 0, feed empty past (T=0), stop at tgt_eos.\n"
        "Source tokens: SentencePiece unigram (src_spm.tsv), no BOS/EOS added.\n",
        encoding="utf-8",
    )
    files = sorted(p for p in out.iterdir() if p.is_file())
    manifest = {
        "model": REPO, "revision": revision,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    zpath.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for p in sorted(out.iterdir()):
            z.write(p, p.name)
    print(f"wrote {zpath} ({zpath.stat().st_size >> 20} MB)")


if __name__ == "__main__":
    main()
