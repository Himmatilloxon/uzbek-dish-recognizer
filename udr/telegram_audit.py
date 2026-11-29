"""Per-dish audit of the Telegram hold-out: frozen head vs fine-tuned model, and how many errors
look like label noise rather than model mistakes.

    python -m udr.telegram_audit            # writes reports/telegram_audit.json and error sheets

The hold-out is the one udr.train and udr.finetune use (common.telegram_split): the hand-checked
data/telegram/holdout.csv when it exists, else the grouped split over the cached telegram.npz. For each wrong prediction it checks whether the predicted dish is
also named in the post caption: such posts show several dishes (a set lunch) and the automatic
label picked one of them, so the "error" may be a correct answer for another plate in the photo.
Contact sheets of errors go to reports/telegram_audit/<dish>.jpg for a quick look by eye.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image, ImageDraw

from .common import DEFAULT_BACKBONE, FEATURES_DIR, REPORTS_DIR, TELEGRAM_DIR, load_dishes, telegram_split
from .predict import Recognizer


def named_dishes() -> dict:
    """'<channel>_<post>' -> set of dish ids named in the caption (from review.csv)."""
    out = defaultdict(set)
    with open(TELEGRAM_DIR / "review.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[f"{r['channel']}_{r['post']}"].update(r["named"].split())
    return out


@torch.no_grad()
def predict_all(rec: Recognizer, paths, bs=64):
    logits = []
    for s in range(0, len(paths), bs):
        x = rec.embed([Image.open(p) for p in paths[s:s + bs]])
        logits.append(rec.head(x))
    return torch.cat(logits)


def sheet(items, path, size=160, cols=8):
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * size, rows * (size + 28)), "white")
    d = ImageDraw.Draw(canvas)
    for k, (p, text) in enumerate(items):
        im = Image.open(p).convert("RGB")
        im.thumbnail((size, size))
        x, y = (k % cols) * size, (k // cols) * (size + 28)
        canvas.paste(im, (x, y))
        d.text((x + 2, y + size + 2), text[:26], fill="black")
    canvas.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--sheets", type=int, default=24, help="max error thumbnails per dish (0 = none)")
    args = ap.parse_args()

    f = np.load(FEATURES_DIR / args.backbone / "telegram.npz")
    rel = [str(p).replace("\\", "/") for p in f["paths"]]
    root = TELEGRAM_DIR / "labeled"
    dish_ids = [d.id for d in load_dishes()]
    held, test_y = telegram_split(rel, f["y"], {d: i for i, d in enumerate(dish_ids)}, torch.from_numpy(f["x"].astype(np.float32)))
    keep = (held & (test_y >= 0)).tolist()
    labels = [dish_ids[t] for t, k in zip(test_y.tolist(), keep) if k]
    rel = [r for r, k in zip(rel, keep) if k]
    paths = [root / r for r in rel]
    print(f"{len(paths)} held-out photos")

    named = named_dishes()
    results = {}
    for kind, ft in (("frozen", False), ("finetuned", True)):
        rec = Recognizer(args.backbone, finetuned=ft)
        ids = [d.id for d in rec.dishes]
        top = predict_all(rec, paths).topk(5, -1).indices
        results[kind] = [[ids[i] for i in row] for row in top.tolist()]

    per_dish = defaultdict(lambda: Counter())
    confusions = Counter()
    errors = defaultdict(list)
    for i, (r, y) in enumerate(zip(rel, labels)):
        post = r.split("/")[1].rsplit("_", 1)[0]
        c = per_dish[y]
        c["n"] += 1
        for kind in results:
            pred = results[kind][i]
            c[f"{kind}_top1"] += pred[0] == y
            c[f"{kind}_top5"] += y in pred
        p = results["finetuned"][i][0]
        if p != y:
            confusions[(y, p)] += 1
            in_caption = p in named.get(post, set())
            c["err_named_in_caption"] += in_caption
            errors[y].append((paths[i], f"{p}{' *' if in_caption else ''}"))

    rows = []
    for y, c in sorted(per_dish.items(), key=lambda t: -t[1]["n"]):
        n = c["n"]
        rows.append({"dish": y, "n": n, **{k: round(100 * c[k] / n, 1) for k in
                     ("frozen_top1", "finetuned_top1", "frozen_top5", "finetuned_top5")},
                     "ft_errors": n - c["finetuned_top1"], "errors_named_in_caption": c["err_named_in_caption"]})
    N = len(paths)
    tot = lambda k: round(100 * sum(c[k] for c in per_dish.values()) / N, 1)
    n_err = sum(r["ft_errors"] for r in rows)
    n_named = sum(r["errors_named_in_caption"] for r in rows)
    summary = {"n": N, **{k: tot(k) for k in ("frozen_top1", "finetuned_top1", "frozen_top5", "finetuned_top5")},
               "ft_errors": n_err, "errors_where_prediction_is_named_in_caption": n_named}
    report = {"summary": summary, "per_dish": rows,
              "top_confusions": [{"label": a, "predicted": b, "n": n} for (a, b), n in confusions.most_common(30)]}
    out = REPORTS_DIR / "telegram_audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    if args.sheets:
        for y, items in errors.items():
            sheet(items[: args.sheets], out / f"{y}.jpg")

    print(json.dumps(summary))
    print(f"{'dish':22} {'n':>4} {'frz1':>6} {'ft1':>6} {'frz5':>6} {'ft5':>6} {'err':>4} {'named':>5}")
    for r in rows:
        print(f"{r['dish']:22} {r['n']:4} {r['frozen_top1']:6} {r['finetuned_top1']:6} {r['frozen_top5']:6} "
              f"{r['finetuned_top5']:6} {r['ft_errors']:4} {r['errors_named_in_caption']:5}")
    print("top confusions (label -> fine-tuned prediction):")
    for (a, b), n in confusions.most_common(15):
        print(f"  {a} -> {b}: {n}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
