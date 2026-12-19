"""Evaluate the saved recogniser on any folder laid out as <root>/<dish id>/<image>.

    python -m udr.eval_folder data/extra_eval

Useful for dishes that have no training photos (zero-shot classes) and for your own phone photos.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from .common import released_backbone, DEFAULT_BACKBONE, REPORTS_DIR, list_images
from .predict import Recognizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--backbone", default=released_backbone())
    ap.add_argument("--frozen", action="store_true", help="use the frozen-backbone head even if a fine-tuned model exists")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    rec = Recognizer(args.backbone, finetuned=False if args.frozen else None)
    ids = [d.id for d in rec.dishes]
    stats = defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0, "zs_top1": 0, "wrong_as": defaultdict(int)})
    for cls_dir in sorted(p for p in args.root.iterdir() if p.is_dir() and p.name in ids):
        for path in list_images(cls_dir):
            x = rec.embed([Image.open(path)])
            top5 = [ids[i] for i in rec.head(x)[0].topk(5).indices.tolist()]
            zs = ids[(x @ rec.text_protos.T)[0].argmax().item()]
            s = stats[cls_dir.name]
            s["n"] += 1
            s["top1"] += top5[0] == cls_dir.name
            s["top5"] += cls_dir.name in top5
            s["zs_top1"] += zs == cls_dir.name
            if top5[0] != cls_dir.name:
                s["wrong_as"][top5[0]] += 1

    n = sum(s["n"] for s in stats.values())
    print(f"{'dish':18s} {'n':>3s} {'top1':>5s} {'top5':>5s}  most common wrong answer")
    for name, s in stats.items():
        wrong = max(s["wrong_as"].items(), key=lambda kv: kv[1], default=("", 0))
        kind = "" if name in rec.trained else " (zero-shot)"
        print(f"{name:18s} {s['n']:3d} {s['top1']:5d} {s['top5']:5d}  {wrong[0]} x{wrong[1]}{kind}" if wrong[1] else
              f"{name:18s} {s['n']:3d} {s['top1']:5d} {s['top5']:5d}{kind}")
    summary = {k: round(100 * sum(s[k] for s in stats.values()) / n, 1) for k in ("top1", "top5", "zs_top1")}
    print(f"\n{n} images, {len(stats)} dishes: head top-1 {summary['top1']}%, top-5 {summary['top5']}%, "
          f"pure zero-shot top-1 {summary['zs_top1']}%")
    out = REPORTS_DIR / (args.backbone + ("-ft" if rec.kind == "finetuned" else "")) / f"eval_{args.root.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": n, **summary, "per_dish": {
        k: {**{m: v[m] for m in ("n", "top1", "top5", "zs_top1")}, "wrong_as": dict(v["wrong_as"])} for k, v in stats.items()
    }}, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
