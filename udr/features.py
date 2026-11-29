"""Embed images with the frozen backbone and cache the result.

    python -m udr.features                       # CAFD train/val/test with the default backbone
    python -m udr.features --backbone clip-b16
    python -m udr.features --telegram            # data/telegram/labeled/<dish id>/*.jpg
    python -m udr.features --extra               # data/extra/<dish id>/*.jpg (udr.extra_data, web, video frames)

Output: data/features/<backbone>/<split>.npz with
    x      float16 [N, D]  L2-normalised image embeddings
    y      int32   [N]     index into dishes.json
    paths  str     [N]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .common import (BACKBONES, CAFD_DIR, DATA, DEFAULT_BACKBONE, FEATURES_DIR, TELEGRAM_DIR, list_images, load_backbone,
                     load_dishes)


class FolderDataset(torch.utils.data.Dataset):
    """<root>/<dish id>/<image>. Folders that are not a dish id are skipped."""

    def __init__(self, root: Path, preprocess, limit_per_class: int | None = None):
        ids = {d.id: i for i, d in enumerate(load_dishes())}
        self.items = []
        for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            if cls_dir.name.startswith("_"):  # scratch folders such as data/extra/_web_raw
                continue
            if cls_dir.name not in ids:
                print(f"  skipping unknown class folder: {cls_dir.name}")
                continue
            imgs = list_images(cls_dir)[:limit_per_class]
            self.items += [(p, ids[cls_dir.name]) for p in imgs]
        self.preprocess = preprocess

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        try:
            img = Image.open(path)
            img.draft("RGB", (512, 512))  # cheap JPEG downscale for very large photos
            return self.preprocess(img.convert("RGB")), label, i
        except Exception as e:  # corrupt file: embed a blank and drop it afterwards (label -1)
            print(f"  unreadable image {path}: {e}")
            return self.preprocess(Image.new("RGB", (224, 224))), -1, i


@torch.no_grad()
def embed_folder(model, preprocess, root: Path, batch_size=64, workers=3, limit_per_class=None):
    ds = FolderDataset(root, preprocess, limit_per_class)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=workers)
    xs, ys, idx = [], [], []
    device = next(model.parameters()).device
    for imgs, labels, i in tqdm(dl, desc=root.name):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            feats = torch.nn.functional.normalize(model.encode_image(imgs.to(device)).float(), dim=-1)
        xs.append(feats.half().cpu().numpy()); ys.append(labels.numpy()); idx.append(i.numpy())
    x, y, idx = np.concatenate(xs), np.concatenate(ys).astype(np.int32), np.concatenate(idx)
    keep = y >= 0
    paths = np.array([str(ds.items[i][0].relative_to(root)) for i in idx])
    return x[keep], y[keep], paths[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=BACKBONES)
    ap.add_argument("--telegram", action="store_true", help="embed data/telegram/labeled instead of CAFD")
    ap.add_argument("--extra", action="store_true", help="embed data/extra instead of CAFD")
    ap.add_argument("--limit-per-class", type=int, default=None, help="for quick smoke tests")
    ap.add_argument("--workers", type=int, default=2, help="image-loading processes; lower this if RAM is tight")
    ap.add_argument("--splits", nargs="+", default=["val", "test", "train"], help="redo only some CAFD splits")
    args = ap.parse_args()

    model, preprocess, _ = load_backbone(args.backbone)
    model.to("cuda" if torch.cuda.is_available() else "cpu")  # GPU on Colab / Kaggle
    out = FEATURES_DIR / args.backbone
    out.mkdir(parents=True, exist_ok=True)
    jobs = {s: CAFD_DIR / s for s in args.splits}
    if args.telegram or args.extra:
        jobs = {**({"telegram": TELEGRAM_DIR / "labeled"} if args.telegram else {}),
                **({"extra": DATA / "extra"} if args.extra else {})}
    for name, root in jobs.items():
        t = time.time()
        x, y, paths = embed_folder(model, preprocess, root, workers=args.workers, limit_per_class=args.limit_per_class)
        np.savez(out / f"{name}.npz", x=x, y=y, paths=paths)
        print(f"{name}: {len(y)} images, dim {x.shape[1]}, {len(y) / (time.time() - t):.1f} img/s")


if __name__ == "__main__":
    main()
