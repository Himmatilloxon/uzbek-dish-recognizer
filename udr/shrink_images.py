"""Shrink photos in place so that their longer side is at most --max-side pixels.

    python -m udr.shrink_images data/raw/cafd data/telegram/labeled

CAFD photos are several megapixels; on a 2-core Colab VM decoding them limits training to about
10 images/s however fast the GPU is. The model sees 224 px crops, so 512 px loses nothing. JPEGs
are decoded at reduced scale (PIL draft mode), which makes this one pass take minutes.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .common import list_images


def shrink(path: Path, max_side: int) -> int:
    try:
        with Image.open(path) as im:
            if max(im.size) <= max_side:
                return 0
            fmt = im.format
            im.draft("RGB", (max_side, max_side))
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side))
        tmp = path.with_name(path.name + ".tmp")
        im.save(tmp, format=fmt if fmt in ("JPEG", "PNG", "WEBP") else "JPEG", quality=92)
        os.replace(tmp, path)
        return 1
    except OSError:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--max-side", type=int, default=512)
    args = ap.parse_args()
    paths = [p for f in args.folders if f.exists() for p in list_images(f)]
    with ProcessPoolExecutor() as ex:
        done = sum(tqdm(ex.map(shrink, paths, [args.max_side] * len(paths), chunksize=64), total=len(paths), desc="shrink"))
    print(f"shrunk {done} of {len(paths)} images to <= {args.max_side} px")


if __name__ == "__main__":
    main()
