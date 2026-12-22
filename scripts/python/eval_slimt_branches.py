"""Compare two slimt builds on Chinese -> English with the Bergamot model popup-ocr downloads.

  prepare    WMT20, WMT21 and WMT22 zh-en test sets (all sentences) -> src_<set>.txt, ref_<set>.txt
  translate  run the slimt that is installed now -> hyp_<name>_<set>.txt (one call per sentence,
             default Config and Options like the app's JNI)
  score      COMET, BLEU and chrF per system, plus a sentence-by-sentence comparison of two systems
             -> report.md, segments.json
"""
import argparse
import gzip
import json
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SETS = ("wmt20", "wmt21", "wmt22")
SET_NOTES = {"wmt20": "news", "wmt21": "news", "wmt22": "conversation, e-commerce, social, news"}
BASE = ("https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/"
        "models/zh-en/cjk_retrain_base-memory_cNY_yaJCStGwnTeXgW8A5w/exported/")
FILES = ("model.zhen.intgemm.alphas.bin", "vocab.zhen.spm", "lex.50.50.zhen.s2t.bin")


def read_lines(p):
    return Path(p).read_text(encoding="utf-8").split("\n")[:-1]


def write_lines(p, lines):
    Path(p).write_text("".join(l.replace("\n", " ") + "\n" for l in lines), encoding="utf-8")


def prepare(d):
    for s in SETS:
        echo = lambda side: subprocess.run(
            [sys.executable, "-m", "sacrebleu", "-t", s, "-l", "zh-en", "--echo", side],
            check=True, capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
        src, ref = echo("src"), echo("ref")
        assert len(src) == len(ref), (s, len(src), len(ref))
        write_lines(d / f"src_{s}.txt", src)
        write_lines(d / f"ref_{s}.txt", ref)
        print(f"{s}: {len(src)} sentences")


def translate(d, name):
    import slimt

    mdir = d / "bergamot-model"
    mdir.mkdir(exist_ok=True)
    for f in FILES:
        if not (mdir / f).exists():
            with urllib.request.urlopen(BASE + f + ".gz") as r:
                (mdir / f).write_bytes(gzip.decompress(r.read()))
    cfg = slimt.Config()
    cfg.encoder_layers, cfg.decoder_layers, cfg.feed_forward_depth, cfg.num_heads = 6, 4, 2, 8
    pkg = slimt.Package(model=str(mdir / FILES[0]), vocabulary=str(mdir / FILES[1]), shortlist=str(mdir / FILES[2]))
    model = slimt.Model(cfg, pkg)
    service = slimt.Service(workers=1, cache_size=0)
    for s in SETS:
        src = read_lines(d / f"src_{s}.txt")
        t0 = time.time()
        hyp = [service.translate(model, [x], html=False)[0].target.text for x in src]
        secs = time.time() - t0
        write_lines(d / f"hyp_{name}_{s}.txt", hyp)
        (d / f"time_{name}_{s}.txt").write_text(f"{secs:.1f}\n")
        print(f"{name} {s}: {len(src)} sentences in {secs:.0f} s")


def words(t):
    return re.findall(r"[\w']+", t.lower())


def repeats(t):
    """Number of word 3-grams that occur more than once (a sign of a decoding loop)."""
    w = words(t)
    grams = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return len(grams) - len(set(grams))


def bootstrap(diffs, n=2000, seed=1313):
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def score(d, a, b):
    import sacrebleu
    from comet import download_model, load_from_checkpoint

    comet = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    systems = (a, b)
    lines = [f"# Bergamot zh -> en: slimt `{a}` vs `{b}`", "",
             "Same model files (Mozilla zh-en base-memory, the ones popup-ocr downloads), same default Config and "
             "Options as the app's JNI, one call per sentence, greedy decoding. COMET = Unbabel/wmt22-comet-da x 100.", ""]
    segs, total = [], {x: {"comet": [], "hyp": [], "ref": []} for x in systems}
    lines += ["## Scores", "", "| set | sentences | system | COMET | BLEU | chrF | time |", "|---|---|---|---|---|---|---|"]
    for s in SETS:
        src, ref = read_lines(d / f"src_{s}.txt"), read_lines(d / f"ref_{s}.txt")
        hyps = {x: read_lines(d / f"hyp_{x}_{s}.txt") for x in systems}
        for x in systems:
            assert len(hyps[x]) == len(src), (x, s, len(hyps[x]), len(src))
        cs = {x: comet.predict([{"src": p, "mt": q, "ref": r} for p, q, r in zip(src, hyps[x], ref)],
                               batch_size=32, gpus=0, progress_bar=False).scores for x in systems}
        for x in systems:
            bleu = sacrebleu.corpus_bleu(hyps[x], [ref]).score
            chrf = sacrebleu.corpus_chrf(hyps[x], [ref]).score
            secs = float((d / f"time_{x}_{s}.txt").read_text())
            lines.append(f"| {s} | {len(src)} | {x} | {100 * sum(cs[x]) / len(src):.2f} | {bleu:.2f} | {chrf:.2f} | {secs:.0f} s |")
            total[x]["comet"] += cs[x]
            total[x]["hyp"] += hyps[x]
            total[x]["ref"] += ref
            print(f"{s} {x}: COMET {100 * sum(cs[x]) / len(src):.2f} BLEU {bleu:.2f} chrF {chrf:.2f}")
        for i in range(len(src)):
            segs.append({"set": s, "i": i, "src": src[i], "ref": ref[i],
                         **{x: hyps[x][i] for x in systems}, **{f"comet_{x}": cs[x][i] for x in systems}})
    n = len(segs)
    for x in systems:
        t = total[x]
        lines.append(f"| all | {n} | {x} | {100 * sum(t['comet']) / n:.2f} | "
                     f"{sacrebleu.corpus_bleu(t['hyp'], [t['ref']]).score:.2f} | "
                     f"{sacrebleu.corpus_chrf(t['hyp'], [t['ref']]).score:.2f} | |")

    diffs = [100 * (g[f"comet_{b}"] - g[f"comet_{a}"]) for g in segs]
    lo, hi = bootstrap(diffs)
    same = sum(g[a] == g[b] for g in segs)
    better = sum(x > 0.5 for x in diffs)
    worse = sum(x < -0.5 for x in diffs)
    lines += ["", f"## `{b}` minus `{a}`, sentence by sentence", "",
              f"- Mean COMET difference: {sum(diffs) / n:+.2f} (95% bootstrap interval {lo:+.2f} to {hi:+.2f}).",
              f"- Identical output: {same} of {n} sentences ({100 * same / n:.1f}%).",
              f"- Where they differ by more than 0.5 COMET: `{b}` better in {better}, worse in {worse}.", ""]

    lines += ["| measure | " + " | ".join(f"`{x}`" for x in systems) + " |", "|---|" + "---|" * len(systems)]

    def row(label, f):
        lines.append(f"| {label} | " + " | ".join(str(f(x)) for x in systems) + " |")

    row("outputs with a repeated word 3-gram the reference does not repeat",
        lambda x: sum(repeats(g[x]) > repeats(g["ref"]) for g in segs))
    row("outputs under half the reference's word count", lambda x: sum(len(words(g[x])) < 0.5 * len(words(g["ref"])) for g in segs))
    row("empty outputs", lambda x: sum(not g[x].strip() for g in segs))
    row("words per reference word", lambda x: f"{sum(len(words(g[x])) for g in segs) / sum(len(words(g['ref'])) for g in segs):.3f}")

    lines += ["", "### By source length", "", f"| source characters | sentences | identical | COMET `{a}` | COMET `{b}` | difference |",
              "|---|---|---|---|---|---|"]
    for lo_c, hi_c in ((0, 20), (20, 40), (40, 70), (70, 100000)):
        grp = [g for g in segs if lo_c <= len(g["src"]) < hi_c]
        if grp:
            ca = 100 * sum(g[f"comet_{a}"] for g in grp) / len(grp)
            cb = 100 * sum(g[f"comet_{b}"] for g in grp) / len(grp)
            label = f"{lo_c}+" if hi_c > 1000 else f"{lo_c}-{hi_c - 1}"
            lines.append(f"| {label} | {len(grp)} | {sum(g[a] == g[b] for g in grp)} | {ca:.2f} | {cb:.2f} | {cb - ca:+.2f} |")

    ranked = sorted((g for g in segs if g[a] != g[b]), key=lambda g: g[f"comet_{b}"] - g[f"comet_{a}"])
    for title, pick in ((f"`{b}` much better", ranked[::-1][:15]), (f"`{b}` much worse", ranked[:15])):
        lines += ["", f"## Examples: {title}", ""]
        for g in pick:
            lines += [f"- **{g['set']} #{g['i']}** {g['src']}", f"  - ref: {g['ref']}"]
            lines += [f"  - {x} ({100 * g[f'comet_{x}']:.1f}): {g[x]}" for x in systems]
    (d / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (d / "segments.json").write_text(json.dumps(segs, ensure_ascii=False, indent=0), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "translate", "score"])
    ap.add_argument("--dir", default="build/slimt-branches")
    ap.add_argument("--name")
    ap.add_argument("--a", default="fork")
    ap.add_argument("--b", default="upstream")
    o = ap.parse_args()
    d = Path(o.dir)
    d.mkdir(parents=True, exist_ok=True)
    {"prepare": lambda: prepare(d), "translate": lambda: translate(d, o.name),
     "score": lambda: score(d, o.a, o.b)}[o.cmd]()


if __name__ == "__main__":
    main()
