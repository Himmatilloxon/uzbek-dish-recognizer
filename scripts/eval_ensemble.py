"""Measure cheap accuracy gains without retraining: test-time flip and an ensemble of the fine-tuned head
with the frozen-backbone head (models/clip-b32/head.pt), whose input the app already computes for the
food gate (pretrained image tower).

    python scripts/eval_ensemble.py            # embeds once (cached), then prints a table

The ensemble weight is chosen on CAFD val only; results are reported on CAFD test, the hand-checked
Telegram hold-out (data/telegram/holdout.csv) and the web photos in data/extra_eval.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from udr.common import CAFD_DIR, MODELS_DIR, list_images  # noqa: E402
from udr.predict import Recognizer  # noqa: E402
from udr.train import Head  # noqa: E402



def sets(ids: list[str]) -> dict[str, list[tuple[Path, int]]]:
    out = {}
    for split in ("val", "test"):
        out[f"cafd_{split}"] = [(p, ids.index(p.parent.name)) for p in list_images(CAFD_DIR / split)
                                if p.parent.name in ids]
    tg = []
    for r in csv.DictReader(open(ROOT / "data/telegram/holdout.csv", encoding="utf-8")):
        c = r["checked"].strip()
        if c and c != "drop" and c in ids:
            tg.append((ROOT / "data/telegram/labeled" / r["file"], ids.index(c)))
    out["telegram"] = tg
    out["web"] = [(p, ids.index(p.parent.name)) for p in list_images(ROOT / "data/extra_eval") if p.parent.name in ids]
    return out


@torch.no_grad()
def embed_all(rec: Recognizer, items, bs=32):
    """-> dict of [N, D] tensors: ft / pre embeddings of the photo and of its mirror image."""
    out = {k: [] for k in ("ft", "ft_flip", "pre", "pre_flip")}
    for i in range(0, len(items), bs):
        ims = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p, _ in items[i:i + bs]]
        x = torch.stack([rec.preprocess(im) for im in ims])
        xf = torch.flip(x, dims=[3])
        n = torch.nn.functional.normalize
        out["ft"].append(n(rec.model.visual(x), dim=-1)); out["ft_flip"].append(n(rec.model.visual(xf), dim=-1))
        out["pre"].append(n(rec.gate_visual(x), dim=-1)); out["pre_flip"].append(n(rec.gate_visual(xf), dim=-1))
        print(f"  {min(i + bs, len(items))}/{len(items)}", end="\r", flush=True)
    print()
    return {k: torch.cat(v) for k, v in out.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="clip-b32")
    args = ap.parse_args()
    torch.set_num_threads(8)
    rec = Recognizer(args.backbone)
    suffix = "" if args.backbone == "clip-b32" else "_" + args.backbone
    CACHE = ROOT / "data" / "features" / f"eval_cache{suffix}.pt"
    ids = [d.id for d in rec.dishes]
    data = sets(ids)
    cache = torch.load(CACHE) if CACHE.exists() else {}
    for name, items in data.items():
        if name not in cache or len(cache[name]["y"]) != len(items):
            print(f"embedding {name} ({len(items)} photos)")
            cache[name] = {**embed_all(rec, items), "y": torch.tensor([y for _, y in items])}
            torch.save(cache, CACHE)

    # frozen head, reordered to the fine-tuned model's dish order; untrained rows use text prototypes
    ck = torch.load(MODELS_DIR / args.backbone / "head.pt", map_location="cpu")
    fh = Head(torch.zeros_like(ck["state"]["weight"]), 1.0)
    fh.load_state_dict(ck["state"])
    order = [ck["dish_ids"].index(i) for i in ids]
    T = rec.temperature

    def ft_logits(c, flip):
        e = c["ft"] if not flip else torch.nn.functional.normalize(c["ft"] + c["ft_flip"], dim=-1)
        return rec.head(e)

    def fr_logits(c, flip):
        e = c["pre"] if not flip else torch.nn.functional.normalize(c["pre"] + c["pre_flip"], dim=-1)
        return fh(e)[:, order]

    def probs(c, flip, w):
        p = (ft_logits(c, flip) / T).softmax(-1)
        if w:
            p = (1 - w) * p + w * fr_logits(c, flip).softmax(-1)
        return p

    def acc(c, flip, w, k=1):
        return (probs(c, flip, w).topk(k).indices == c["y"][:, None]).any(1).float().mean().item() * 100

    val = cache["cafd_val"]
    best = max(((acc(val, f, w), f, w) for f in (False, True) for w in [i / 20 for i in range(0, 11)]),
               key=lambda t: t[0])
    print(f"chosen on CAFD val: flip={best[1]} weight={best[2]:.2f} (val {best[0]:.1f} %)")
    rows = [("fine-tuned (current)", False, 0.0), ("+ flip", True, 0.0),
            (f"+ frozen head w={best[2]:.2f}", False, best[2]), ("chosen (val)", best[1], best[2])]
    for w in (0.2, 0.3, 0.4, 0.5):
        rows.append((f"flip + frozen w={w}", True, w))
    print(f"{'setting':28s}" + "".join(f"{n:>16s}" for n in ("cafd_test", "telegram@1/@5", "web")))
    result = {}
    for label, f, w in rows:
        r = [acc(cache["cafd_test"], f, w), acc(cache["telegram"], f, w), acc(cache["telegram"], f, w, 5),
             acc(cache["web"], f, w)]
        result[label] = r
        print(f"{label:28s}{r[0]:16.1f}{r[1]:10.1f}/{r[2]:4.1f}{r[3]:16.1f}")
    (ROOT / "reports" / f"{args.backbone}-ft" / "ensemble_eval.json").write_text(
        json.dumps({"chosen": {"flip": best[1], "weight": best[2]}, "rows": result,
                    "n": {k: len(v["y"]) for k, v in cache.items()}}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
