"""Fixed, hand-checked Telegram test set.

    python -m udr.telegram_review split              # choose the held-out photos -> data/telegram/holdout.csv
    python -m udr.telegram_review sheets             # numbered contact sheets -> data/telegram/review_sheets/
    python -m udr.telegram_review mark 0-39 5=plov 7=drop   # rows 0..39 checked; 5 and 7 corrected
    python -m udr.telegram_review status
    python -m udr.telegram_review --set train init  # every other labelled photo -> data/telegram/train_checked.csv
    python -m udr.telegram_review --set train sheets / mark ... / status   # same review for training photos

`split` needs data/features/<backbone>/telegram.npz (python -m udr.features --telegram) so that
near-duplicate photos are grouped. holdout.csv has one row per held-out photo: file (relative to
data/telegram/labeled), label (automatic) and checked ('' = not yet, a dish id, or 'drop' when the
photo shows no single recognisable dish). udr.train and udr.finetune read it via common.telegram_split.
With --set train the same commands work on train_checked.csv (all labelled photos outside the
hold-out); checked labels replace the automatic ones in training and 'drop' rows are left out
(common.telegram_train_labels). Rows of photos that are no longer in labeled/ are discarded by init.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .common import (DEFAULT_BACKBONE, FEATURES_DIR, IMAGE_EXTS, TELEGRAM_DIR, TELEGRAM_HOLDOUT, TELEGRAM_TRAIN_CHECKED,
                     load_dishes, telegram_holdout)

FIELDS = ["file", "label", "checked"]
SETS = {"holdout": (TELEGRAM_HOLDOUT, TELEGRAM_DIR / "review_sheets"),
        "train": (TELEGRAM_TRAIN_CHECKED, TELEGRAM_DIR / "review_sheets_train")}
CSV, SHEETS = SETS["holdout"]


def read() -> list[dict]:
    with CSV.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(rows: list[dict]) -> None:
    with CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def split(args):
    if TELEGRAM_HOLDOUT.exists() and not args.force:
        raise SystemExit(f"{TELEGRAM_HOLDOUT} exists (it may hold checked labels); pass --force to replace it")
    f = np.load(FEATURES_DIR / args.backbone / "telegram.npz")
    paths = [str(p).replace("\\", "/") for p in f["paths"]]
    held = telegram_holdout(paths, f["y"], torch.from_numpy(f["x"].astype(np.float32)), held_fraction=args.fraction)
    rows = sorted(({"file": p, "label": p.split("/")[0], "checked": ""} for p, h in zip(paths, held.tolist()) if h),
                  key=lambda r: (r["label"], r["file"]))
    write(rows)
    print(f"{len(rows)} of {len(paths)} photos held out -> {TELEGRAM_HOLDOUT}")
    print(dict(Counter(r["label"] for r in rows).most_common()))


def init_train(args):
    """train_checked.csv = every labelled photo that is not held out; keeps earlier checks."""
    with TELEGRAM_HOLDOUT.open(encoding="utf-8") as f:
        held = {r["file"] for r in csv.DictReader(f)}
    old = {r["file"]: r["checked"] for r in read()} if CSV.exists() else {}
    root = TELEGRAM_DIR / "labeled"
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    rows = [{"file": f, "label": f.split("/")[0], "checked": old.get(f, "")} for f in files if f not in held]
    write(rows)
    print(f"{len(rows)} training photos -> {CSV} ({sum(bool(r['checked']) for r in rows)} already checked)")


def sheets(args):
    rows = read()
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob("*.jpg"):
        old.unlink()
    font = ImageFont.load_default(size=22) if hasattr(ImageFont, "load_default") else None
    size, cols = args.size, args.cols
    for start in range(0, len(rows), args.per_sheet):
        chunk = rows[start:start + args.per_sheet]
        lines = (len(chunk) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * size, lines * (size + 30)), "white")
        d = ImageDraw.Draw(canvas)
        for k, r in enumerate(chunk):
            im = Image.open(TELEGRAM_DIR / "labeled" / r["file"]).convert("RGB")
            im.thumbnail((size - 4, size - 4))
            x, y = (k % cols) * size, (k // cols) * (size + 30)
            canvas.paste(im, (x + 2, y + 2))
            d.text((x + 4, y + size), f"{start + k}: {r['label']}", fill="black", font=font)
        out = SHEETS / f"{start:04d}-{start + len(chunk) - 1:04d}.jpg"
        canvas.save(out, quality=88)  # file names keep the row numbers that `mark` takes
        print(out)


def mark(args):
    rows = read()
    ids = {d.id for d in load_dishes()} | {"drop"}
    fixes = {}
    for item in args.items:
        if "=" in item:
            i, lab = item.split("=")
            if lab not in ids:
                raise SystemExit(f"unknown dish id {lab!r}")
            fixes[int(i)] = lab
        else:
            a, _, b = item.partition("-")
            for i in range(int(a), int(b or a) + 1):
                fixes.setdefault(i, None)
    for i, lab in fixes.items():
        rows[i]["checked"] = lab or rows[i]["label"]
    write(rows)
    changed = {i: l for i, l in fixes.items() if l and l != rows[i]["label"]}
    print(f"marked {len(fixes)} rows, {len(changed)} corrected: {changed}")
    status(args)


def status(args):
    rows = read()
    done = [r for r in rows if r["checked"]]
    wrong = [r for r in done if r["checked"] != r["label"]]
    print(f"{len(done)} of {len(rows)} checked; automatic label wrong for {len(wrong)}"
          f" ({100 * len(wrong) / max(1, len(done)):.0f} %), of which {sum(r['checked'] == 'drop' for r in wrong)} dropped")
    per = Counter((r["label"], r["checked"]) for r in wrong)
    for (a, b), n in per.most_common(20):
        print(f"  {a} -> {b}: {n}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ap.add_argument("--set", choices=list(SETS), default="holdout", help="hold-out (test) photos or training photos")
    p = sub.add_parser("split"); p.add_argument("--backbone", default=DEFAULT_BACKBONE)
    p.add_argument("--fraction", type=float, default=0.2); p.add_argument("--force", action="store_true")
    p = sub.add_parser("sheets"); p.add_argument("--per-sheet", type=int, default=30)
    p.add_argument("--cols", type=int, default=6); p.add_argument("--size", type=int, default=260)
    p = sub.add_parser("mark"); p.add_argument("items", nargs="+")
    sub.add_parser("status")
    sub.add_parser("init")
    args = ap.parse_args()
    global CSV, SHEETS
    CSV, SHEETS = SETS[args.set]
    if (args.cmd == "split") != (args.set == "holdout") and args.cmd in ("split", "init"):
        raise SystemExit("split is for --set holdout, init for --set train")
    {"split": split, "init": init_train, "sheets": sheets, "mark": mark, "status": status}[args.cmd](args)


if __name__ == "__main__":
    main()
