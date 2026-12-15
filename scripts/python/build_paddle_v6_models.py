#!/usr/bin/env python3
"""
Builds the PP-OCRv6 models Pop-Up OCR uses, from Baidu's official ONNX files. One zip per set:

  paddle-v6-tiny.zip, paddle-v6-small.zip            weights stored as fp16
  paddle-v6-tiny-int8.zip, paddle-v6-small-int8.zip  weights stored as int8 (channel-wise, asymmetric)

Each zip holds det.mnn (finds the text), rec.mnn (reads it), keys.txt (the recognizer's characters;
tiny and small differ!) and manifest.json (sources, sizes, hashes, check results).

int8 only computes in int8 (and so only gains speed) if libMNN was built with -DMNN_LOW_MEMORY=ON and
the session asks for BackendConfig::Memory_Low. Otherwise MNN turns the weights back into floats.

Every converted model is checked: the recognizers must read a drawn line exactly like the original
does in ONNX Runtime, and the detectors must mark the same pixels as text.

The app ships tiny in app/src/main/assets/ocr/ and downloads the other sets (PaddleModels.kt).
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont

REVISIONS = {
    "PP-OCRv6_tiny_det_onnx": "2ba1506c0380b8f0b03dd142459aac66d4421f6c",
    "PP-OCRv6_tiny_rec_onnx": "2612ab37152ae0a677521bae4e1e3d4fb4cf7c30",
    "PP-OCRv6_small_det_onnx": "28fe5895c24fd108c19eb3e8479f4ab385fbfc62",
    "PP-OCRv6_small_rec_onnx": "b8f84f0b80c529de40b4fbb3544b84fa7233a513",
}
LINE = "PP-OCRv6 reads 2026 lines"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def converter():
    exe = shutil.which("mnnconvert")
    return [exe] if exe else [sys.executable, "-m", "MNN.tools.mnnconvert"]


def convert(onnx, out, int8):
    cmd = converter() + ["-f", "ONNX", "--modelFile", str(onnx), "--MNNModel", str(out), "--bizCode", "ocr"]
    cmd += ["--weightQuantBits", "8", "--weightQuantAsymmetric"] if int8 else ["--fp16"]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    if not out.is_file():
        sys.exit(f"ERROR: mnnconvert did not write {out}")


def drawn_line():
    font = ImageFont.load_default(size=32)
    im = Image.new("RGB", (int(font.getlength(LINE)) + 16, 48), (250, 247, 238))
    ImageDraw.Draw(im).text((8, 4), LINE, font=font, fill=(30, 30, 30))
    return im


def rec_input():
    a = np.asarray(drawn_line(), dtype=np.float32) / 127.5 - 1
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])


def det_input():
    page = Image.new("RGB", (640, 640), (250, 247, 238))
    for y in range(40, 600, 80):
        page.paste(drawn_line(), (40, y))
    a = (np.asarray(page, dtype=np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None].astype(np.float32))


def run_onnx(path, x):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return s.run(None, {s.get_inputs()[0].name: x})[0]


def run_mnn(path, x, int8):
    import MNN
    import MNN.expr as F
    import MNN.nn as nn
    rt = nn.create_runtime_manager(({"backend": "CPU", "precision": "high", "memory": "low" if int8 else "normal", "numThread": 2},))
    net = nn.load_module_from_file(str(path), [], [], runtime_manager=rt)
    v = F.convert(F.const(x, list(x.shape), F.NCHW), F.NC4HW4)
    out = net.onForward([v])[0]
    if out.data_format == F.NC4HW4:
        out = F.convert(out, F.NCHW)
    return np.array(out.read())


def decode(logits, keys):
    ids = logits.reshape(-1, logits.shape[-1]).argmax(1)
    labels = [""] + keys + [" "]
    return "".join(labels[c] for i, c in enumerate(ids) if c and (i == 0 or ids[i - 1] != c))


def check(kind, onnx, mnn, int8, keys):
    if kind == "rec":
        x = rec_input()
        want, got = decode(run_onnx(onnx, x), keys), decode(run_mnn(mnn, x, int8), keys)
        ok, info = want == got, {"original_reads": want, "converted_reads": got}
    else:
        x = det_input()
        a, b = run_onnx(onnx, x).ravel() > 0.3, run_mnn(mnn, x, int8).ravel() > 0.3
        iou = float((a & b).sum() / max(1, (a | b).sum()))
        ok, info = a.any() and iou > 0.9, {"text_area_overlap": round(iou, 4)}
    print(f"check {mnn.name}: {'ok' if ok else 'FAILED'} {info}", flush=True)
    if not ok:
        sys.exit(f"ERROR: {mnn.name} does not match the original model")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="build/paddle-v6")
    out = Path(ap.parse_args().out_dir)
    shutil.rmtree(out, ignore_errors=True)

    for tier in ("tiny", "small"):
        def get(kind, f):
            name = f"PP-OCRv6_{tier}_{kind}_onnx"
            return Path(hf_hub_download(f"PaddlePaddle/{name}", f, revision=REVISIONS[name]))

        cfg = yaml.safe_load(get("rec", "inference.yml").read_text(encoding="utf-8"))
        keys = [str(c) for c in cfg["PostProcess"]["character_dict"]]
        for int8 in (False, True):
            name = f"paddle-v6-{tier}{'-int8' if int8 else ''}"
            folder = out / name
            folder.mkdir(parents=True)
            (folder / "keys.txt").write_bytes("\n".join(keys).encode("utf-8"))
            models = []
            for kind in ("det", "rec"):
                onnx, path = get(kind, "inference.onnx"), folder / f"{kind}.mnn"
                convert(onnx, path, int8)
                source = f"PP-OCRv6_{tier}_{kind}_onnx"
                models.append({"file": path.name, "source": f"PaddlePaddle/{source}", "revision": REVISIONS[source],
                               "weights": "int8" if int8 else "fp16", "check": check(kind, onnx, path, int8, keys)})
            files = [folder / f for f in ("det.mnn", "rec.mnn", "keys.txt")]
            manifest = {
                "set": name, "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "license": "Apache-2.0 (PaddleOCR)", "models": models,
                "files": [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files],
            }
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            archive = out / f"{name}.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
                for p in files + [folder / "manifest.json"]:
                    z.write(p, p.name)
            print(archive.stat().st_size, sha256(archive), archive.name, flush=True)
            for f in manifest["files"]:
                print("  ", f["bytes"], f["sha256"], f["name"], flush=True)


if __name__ == "__main__":
    main()
