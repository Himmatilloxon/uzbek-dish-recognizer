"""Build extra training photos from open datasets into data/extra/<dish id>/<source>_<n>.jpg.

    python -m udr.extra_data                        # CAFSD crops + TurkishFoods-25 dolma
    python -m udr.extra_data --folders /kaggle/input # also class folders of attached datasets

Meant to run on Kaggle or Colab (needs internet; CAFSD is about 3 GB). Sources:

  cafsd    Central Asian Food Scenes Dataset (ISSAI, CC BY 4.0). Scene photos with YOLO boxes;
           every box of a class we know is cropped (10 % padding, shorter side >= --min-side).
  turkish  TurkishFoods-25 (Hugging Face): biber_dolmasi and yaprak_sarma -> dolma.
  folders  any attached dataset laid out as .../<class name>/*.jpg whose class name is in
           FOLDER_MAP, e.g. Kaggle sarmuh/uzbek-foods-7-classes (perashki) or the Fast Food
           Classification V2 set (burger, fries, hot dog, pizza).

At most --per-class photos are kept per dish and source (largest crops first), so a big source
does not swamp the rest. Duplicates of CAFD or Telegram photos are removed later, in
udr.finetune --extra, where the image embeddings are computed anyway.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .common import DATA, IMAGE_EXTS, load_dishes

EXTRA_DIR = DATA / "extra"

# CAFSD class name -> our dish id (names identical to CAFD ids are matched automatically)
CAFSD_MAP = {
    "beef shashlyk": "shashlyk-kuskovoi", "beef shashlyk-v": "shashlyk-kuskovoi-v",
    "chicken shashlyk": "shashlyk-chicken", "chicken shashlyk-v": "shashlyk-chicken-v",
    "minced meat shashlyk": "shashlyk-minced-meat",
    "borsch": "borsh", "buckwheat": "grechka", "cakes": "tort", "crepe": "blinchik", "crepe w filling": "blinchik",
    "cutlet": "kotlet", "fried chicken": "tovuq", "boiled chicken": "tovuq", "french fries": "kartoshka-fri",
    "fried fish": "qovurma-baliq", "fruits": "meva", "hamburger": "burger", "hot dog": "hot-dog",
    "mashed potato": "kartoshka-pyure", "olivie": "olivye", "pasta": "makaron", "tea": "choy",
    "salad fresh": "salat", "tomato-cucumber-salad": "salat",
}
# Ambiguous in CAFSD: 'beshbarmak' (CAFD splits it into with / without kazy), 'pie', 'pancakes'.
CAFSD_SKIP = {"beshbarmak"}

TURKISH_MAP = {"biber_dolmasi": "dolma", "yaprak_sarma": "dolma"}

# folder name (lower case, '_' and '-' -> ' ') -> dish id
FOLDER_MAP = {
    "perashka": "perashki", "perashki": "perashki", "pirozhki": "perashki",
    "palov": "plov", "plov": "plov", "manti": "manty", "somsa": "samsa", "shorva": "shorpa",
    "burger": "burger", "hamburger": "burger", "fries": "kartoshka-fri", "french fries": "kartoshka-fri",
    "hot dog": "hot-dog", "pizza": "pizza",
}


def save(img: Image.Image, dish: str, name: str, max_side: int) -> None:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    out = EXTRA_DIR / dish
    out.mkdir(parents=True, exist_ok=True)
    img.save(out / f"{name}.jpg", quality=90)


CAFSD_ZIP = "https://issai.nu.edu.kz/wp-content/themes/issai-new/data/models/CAFSD/CAFSD.zip"  # 3.1 GB


def build_cafsd(ids: set, args) -> dict:
    """Crops are read straight from the official zip (one 3 GB file downloads far faster than the
    42,613 separate files of the Hugging Face copy, and nothing is unpacked)."""
    import subprocess
    import zipfile

    args.cache.mkdir(parents=True, exist_ok=True)
    path = args.cache / "CAFSD.zip"
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(["wget", "-q", "--show-progress", "--progress=dot:giga", "-c", "-O", str(tmp), CAFSD_ZIP], check=True)
        tmp.rename(path)
    z = zipfile.ZipFile(path)
    members = z.namelist()
    yaml = next(m for m in members if m.endswith("data.yaml"))
    names = re.search(r"names:\s*\[(.*?)\]", z.read(yaml).decode(), re.S).group(1)
    names = [n.strip().strip("'\"") for n in names.split(",")]
    to_dish = {}
    for i, n in enumerate(names):
        dish = CAFSD_MAP.get(n, n if n in ids else None)
        if dish in ids and n not in CAFSD_SKIP:
            to_dish[i] = dish

    # labels/<x>.txt <-> images/<x>.jpg, also for labels_part1 <-> images_part1
    images = {}
    for m in members:
        d, _, f = m.rpartition("/")
        stem, dot, ext = f.rpartition(".")
        if dot and ext.lower() in ("jpg", "jpeg", "png") and "images" in d:
            images[(d.replace("images", "labels"), stem)] = m
    boxes = defaultdict(list)  # dish -> (area, image member, box)
    for m in members:
        if not m.endswith(".txt") or "labels" not in m:
            continue
        d, _, f = m.rpartition("/")
        img = images.get((d, f[:-4]))
        if img is None:
            continue
        for line in z.read(m).decode(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) != 5 or not parts[0].isdigit() or int(parts[0]) not in to_dish:
                continue
            c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
            boxes[to_dish[c]].append((w * h, img, (cx, cy, w, h)))
    print(f"cafsd: {len(images)} images, {sum(map(len, boxes.values()))} boxes of {len(boxes)} of our dishes")

    counts = {}
    for dish, items in tqdm(sorted(boxes.items()), desc="cafsd crops"):
        items.sort(key=lambda t: -t[0])
        n = 0
        for _, member, (cx, cy, w, h) in items:
            if n >= args.per_class:
                break
            try:
                im = Image.open(io.BytesIO(z.read(member)))
                im.load()
            except OSError:
                continue
            W, H = im.size
            bw, bh = w * W * 1.1, h * H * 1.1
            x0, y0 = max(0, cx * W - bw / 2), max(0, cy * H - bh / 2)
            x1, y1 = min(W, cx * W + bw / 2), min(H, cy * H + bh / 2)
            if min(x1 - x0, y1 - y0) < args.min_side:
                continue
            stem = member.rpartition("/")[2].rpartition(".")[0]
            save(im.crop((int(x0), int(y0), int(x1), int(y1))), dish, f"cafsd_{stem[:60]}_{n}", args.max_side)
            n += 1
        counts[dish] = n
    return counts


def build_turkish(ids: set, args) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download("yunusserhat/TurkishFoods-25", repo_type="dataset", allow_patterns=["data/*"],
                                  local_dir=args.cache / "turkish"))
    counts = defaultdict(int)
    for part in sorted(root.glob("data/*.parquet")):
        pf = pq.ParquetFile(part)
        names = json.loads(pf.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        for row in pf.read().to_pylist():
            dish = TURKISH_MAP.get(names[row["label"]])
            if dish in ids and counts[dish] < args.per_class:
                save(Image.open(io.BytesIO(row["image"]["bytes"])), dish, f"turkish_{part.stem}-{counts[dish]}_0", args.max_side)
                counts[dish] += 1
    return dict(counts)


def build_folders(ids: set, args) -> dict:
    counts = defaultdict(int)
    for top in args.folders:
        found = defaultdict(list)
        for d in Path(top).rglob("*"):
            if d.is_dir():
                dish = FOLDER_MAP.get(re.sub(r"[_\-]+", " ", d.name.lower()).strip())
                if dish in ids:
                    found[dish] += [p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        for dish, files in found.items():
            random.Random(0).shuffle(files)
            for p in files:
                if counts[dish] >= args.per_class:
                    break
                try:
                    save(Image.open(p), dish, f"folder_{p.parent.parent.name[:20]}-{counts[dish]}_0", args.max_side)
                    counts[dish] += 1
                except OSError:
                    pass
    return dict(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["cafsd", "turkish"], choices=["cafsd", "turkish"])
    ap.add_argument("--folders", nargs="*", default=[], help="roots to scan for class folders (e.g. /kaggle/input)")
    ap.add_argument("--per-class", type=int, default=600)
    ap.add_argument("--min-side", type=int, default=96)
    ap.add_argument("--max-side", type=int, default=384)
    ap.add_argument("--cache", type=Path, default=DATA / "raw" / "extra_cache")
    args = ap.parse_args()

    ids = {d.id for d in load_dishes()}
    if EXTRA_DIR.exists():
        shutil.rmtree(EXTRA_DIR)
    report = {}
    if "cafsd" in args.sources:
        report["cafsd"] = build_cafsd(ids, args)
    if "turkish" in args.sources:
        report["turkish"] = build_turkish(ids, args)
    if args.folders:
        report["folders"] = build_folders(ids, args)
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    (EXTRA_DIR / "sources.json").write_text(json.dumps(report, indent=1))
    for src, c in report.items():
        print(f"{src}: {sum(c.values())} photos, {len(c)} dishes: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()
