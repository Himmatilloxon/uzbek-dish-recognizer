"""Export the recognizer to one ONNX file for in-browser inference (onnxruntime-web).

    python scripts/export_onnx.py                 # -> models/onnx/udr.onnx (int8) + catalog.json
    python scripts/export_onnx.py --check data/extra_eval data/telegram/labeled

The graph takes a 1x3x224x224 float tensor (already resized, center-cropped and normalised as open_clip
does) and returns `probs` (calibrated dish probabilities, in catalogue order) and `food` (food-gate
probability). It holds both image towers (fine-tuned one for dishes, pretrained one for the food gate),
the head with the zero-shot rows for untrained dishes, the temperature and the gate's text embeddings,
so the page only has to apply the threshold. --check compares the ONNX answers with PyTorch's.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from udr.common import released_backbone, DEFAULT_BACKBONE  # noqa: E402
from udr.predict import FOOD_PROMPTS, FOOD_THRESHOLD, Recognizer  # noqa: E402

OUT = ROOT / "models" / "onnx"
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


class Full(torch.nn.Module):
    def __init__(self, rec: Recognizer):
        super().__init__()
        self.visual = rec.model.visual
        self.gate_visual = rec.gate_visual if rec.gate_visual is not None else rec.model.visual
        self.register_buffer("w", (rec.head.log_scale.exp() * rec.head.weight).detach().clone())
        self.register_buffer("b", rec.head.bias.detach().clone())
        self.register_buffer("gate", rec.gate.clone())
        self.t = float(rec.temperature)
        self.n_food = len(FOOD_PROMPTS)

    def forward(self, x):
        e = F.normalize(self.visual(x), dim=-1)
        probs = ((e @ self.w.T + self.b) / self.t).softmax(-1)
        g = F.normalize(self.gate_visual(x), dim=-1)
        food = (100 * g @ self.gate.T).softmax(-1)[:, : self.n_food].sum(-1)
        return probs, food


def browser_preprocess(path: Path) -> np.ndarray:
    """What the page does: EXIF rotation, center square crop, resize to 224 (bilinear canvas), normalise."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((224, 224), Image.BILINEAR, reducing_gap=3.0)
    a = (np.asarray(im, dtype=np.float32) / 255 - MEAN) / STD
    return a.transpose(2, 0, 1)[None].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", nargs="*", type=Path, default=None, help="folders laid out as <dish id>/*.jpg")
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--bits", type=int, default=8, help="weight-only MatMul quantization (4 or 8); 0 = dynamic int8")
    ap.add_argument("--backbone", default=released_backbone())
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rec = Recognizer(args.backbone)
    rec.model.cpu(), rec.gate_visual.cpu() if rec.gate_visual is not None else None
    full = Full(rec).eval()
    fp32 = OUT / "udr_fp32.onnx"
    torch.onnx.export(full, torch.zeros(1, 3, 224, 224), fp32, input_names=["pixels"],
                      output_names=["probs", "food"], opset_version=17, dynamo=False)
    final = OUT / "udr.onnx"
    if args.no_quantize:
        fp32.replace(final)
    elif args.bits:
        # weight-only: activations stay float. Dynamic int8 (activations too) cost B/16 25 points of top-1.
        import onnx
        from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
        q = MatMulNBitsQuantizer(onnx.load(str(fp32)), algo_config=DefaultWeightOnlyQuantConfig(
            block_size=32, is_symmetric=True, bits=args.bits))
        q.process()
        q.model.save_model_to_file(str(final), use_external_data_format=False)
        fp32.unlink()
    else:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(fp32, final, weight_type=QuantType.QUInt8)
        fp32.unlink()
    catalog = {
        "model": {"kind": rec.kind, "threshold": rec.threshold, "food_threshold": FOOD_THRESHOLD,
                  "trained": len(rec.trained), "input": 224, "mean": MEAN, "std": STD},
        "dishes": [
            {"id": d.id, "uz": d.uz, "ru": d.ru, "en": d.en, "kcal": d.kcal, "serving_g": d.serving_g,
             "kcal_serving": d.kcal_serving, "ingredients": list(d.ingredients), "how": d.how,
             "how_uz": d.how_uz or d.how, "keywords": list(d.keywords), "trained": d.id in rec.trained}
            for d in rec.dishes
        ],
    }
    (OUT / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
    print(f"{final}: {final.stat().st_size / 2**20:.0f} MB")

    if args.check is not None:
        import onnxruntime as ort
        from PIL import Image
        sess = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
        ids = [d.id for d in rec.dishes]
        n = same = ok_torch = ok_onnx = 0
        verdict_same = 0
        for folder in args.check:
            for p in sorted(folder.rglob("*.jpg")):
                truth = p.parent.name
                if truth not in ids:
                    continue
                t = rec.predict(Image.open(p))
                probs, food = sess.run(None, {"pixels": browser_preprocess(p)})
                o_top = ids[int(probs[0].argmax())]
                o_best = float(probs[0].max())
                o_verdict = ("not_food" if food[0] < FOOD_THRESHOLD else
                             "unsure" if o_best < rec.threshold else "ok")
                n += 1
                same += o_top == t["top"][0][0].id
                verdict_same += o_verdict == t["verdict"]
                ok_torch += t["top"][0][0].id == truth
                ok_onnx += o_top == truth
        print(f"{n} photos: same top-1 {same / n:.1%}, same verdict {verdict_same / n:.1%}, "
              f"top-1 accuracy PyTorch {ok_torch / n:.1%} vs ONNX+browser preprocessing {ok_onnx / n:.1%}")


if __name__ == "__main__":
    main()
