"""Recover dish crops from rejected Telegram posts (menu posters, collages, reposts).

Run from the project root with .venv/Scripts/python. The work dir must be outside the repo (the photos are private).

    python scripts/crop_telegram_posters.py sources --work W [--sheets S]
        Selects review.csv rows whose caption names a target dish and whose decision is not_food / ambiguous /
        duplicate_conflict / caption_rejected_by_model, drops every post of the hold-out set and images that are
        near-duplicates (CLIP cosine > 0.93) of hold-out or data/extra_eval images, collapses reposts
        (cosine > 0.95) and writes W/sources.csv (column uid) plus contact sheets of the whole posters.
        Captions of the menu channels list the whole day's menu, so the dish of each poster has to be read
        from the poster itself (its printed title) or recognised by eye.
    Write a labels file by eye, one line per dish photo:  <uid> <dish> [x0,y0,x1,y1]
        (optional box as fractions of width/height for collages or when the automatic crop is wrong).
    python scripts/crop_telegram_posters.py crop --work W --labels L [--sheets S]
        Crops each labelled source: candidate boxes = plates/bowls found by a Hough circle transform plus a
        3-scale 3x3 grid (<= 30 boxes); keeps the box with the best CLIP food probability x (1 - text/poster
        probability), slightly favouring larger boxes. Drops crops near hold-out/extra_eval, dedupes crops
        (cosine > 0.95), writes W/candidates.csv (column id), W/crops/<id>.jpg and numbered crop sheets.
    python scripts/crop_telegram_posters.py export --work W [--drop D]
        Writes data/extra/<dish>/tgcrop_<channel>_<post>_<k>.jpg and data/extra/sources_tgcrop.csv for all
        candidates whose id is not in D (ids separated by spaces/commas/newlines). Only tgcrop_* files are touched.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TG = ROOT / "data" / "telegram"
OUT = ROOT / "data" / "extra"

TARGETS = ["dimlama", "mastava", "moshxorda", "moshkichiri", "ganfan", "halim", "tandir-kabob",
           "tuxum-barak", "shivit-oshi", "sumalak"]
DECISIONS = {"not_food", "ambiguous", "duplicate_conflict", "caption_rejected_by_model"}
HOLDOUT_SIM = 0.93   # near-duplicate of a hold-out / extra_eval image -> excluded
DEDUPE_SIM = 0.95    # near-duplicate crops -> keep one
MAX_BOXES = 30
TEXT_PROMPTS = ["a screenshot of text", "an advertisement poster with text"]


def load_rec():
    from udr.predict import Recognizer
    return Recognizer("clip-b32", finetuned=False)


def open_rgb(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def embed_paths(rec, paths, bs=32):
    out = []
    for i in range(0, len(paths), bs):
        out.append(rec.embed([open_rgb(p) for p in paths[i:i + bs]]))
        print(f"  embedded {min(i + bs, len(paths))}/{len(paths)}", flush=True)
    return torch.cat(out) if out else torch.zeros(0, 512)


def boxes_for(w, h):
    """Full image plus square windows at three scales on a 3x3 grid."""
    bx = [(0, 0, w, h)]
    m = min(w, h)
    for frac in (0.5, 0.7, 0.9):
        s = int(m * frac)
        for fy in (0, 0.5, 1):
            for fx in (0, 0.5, 1):
                x0, y0 = int((w - s) * fx), int((h - s) * fy)
                bx.append((x0, y0, x0 + s, y0 + s))
    return list(dict.fromkeys(bx))


def plate_boxes(im):
    """Square boxes around the largest circles (plates/bowls) found by a Hough transform."""
    import cv2
    w, h = im.size
    s = 400 / max(w, h)
    g = cv2.cvtColor(np.asarray(im.resize((max(1, int(w * s)), max(1, int(h * s))))), cv2.COLOR_RGB2GRAY)
    g = cv2.medianBlur(g, 5)
    m = min(g.shape)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=m * 0.3, param1=100, param2=40,
                         minRadius=int(m * 0.18), maxRadius=int(m * 0.6))
    out = []
    if c is not None:
        for cx, cy, r in sorted(c[0][:6], key=lambda t: -t[2]):
            r = r * 1.04
            b = (int(max(0, cx - r) / s), int(max(0, cy - r) / s), int(min(g.shape[1], cx + r) / s),
                 int(min(g.shape[0], cy + r) / s))
            if (b[2] - b[0]) > 0.2 * w and (b[3] - b[1]) > 0.2 * h:
                out.append(b)
    return out


def greedy_dedupe(x, order, sim):
    keep = []
    for i in order:
        if keep and (x[keep] @ x[i]).max() > sim:
            continue
        keep.append(i)
    return keep


def holdout_posts():
    h = pd.read_csv(TG / "holdout.csv")
    posts, files = set(), []
    for f in h.file:
        m = re.match(r"(.+)_(\d+)_(\d+)\.jpg$", f.split("/", 1)[1])
        posts.add((m.group(1), int(m.group(2))))
        if (TG / "labeled" / f).exists():
            files.append(TG / "labeled" / f)
    return posts, files


def select_rows():
    r = pd.read_csv(TG / "review.csv", encoding="utf-8-sig")
    r["named_l"] = r.named.fillna("").str.split()
    r["tg"] = r.named_l.apply(lambda s: [t for t in TARGETS if t in s])
    sel = r[(r.tg.str.len() > 0) & r.decision.isin(DECISIONS)].copy()
    hposts, _ = holdout_posts()
    n0 = len(sel)
    sel = sel[[(c, int(p)) not in hposts for c, p in zip(sel.channel, sel.post)]]
    sel["path"] = [str(TG / "raw" / c / f) for c, f in zip(sel.channel, sel.file)]
    sel = sel[[Path(p).exists() for p in sel.path]].reset_index(drop=True)
    print(f"selected {n0} rows, {len(sel)} after hold-out posts / missing files")
    return sel


def ref_embeddings(rec, work: Path):
    cache = work / "ref_emb.pt"
    if cache.exists():
        return torch.load(cache)
    _, hfiles = holdout_posts()
    evalp = sorted((ROOT / "data" / "extra_eval").glob("*/*.jpg"))
    print(f"embedding {len(hfiles)} hold-out + {len(evalp)} extra_eval images")
    ref = embed_paths(rec, hfiles + evalp)
    torch.save(ref, cache)
    return ref


def sources(work: Path, sd: Path | None):
    work.mkdir(parents=True, exist_ok=True)
    sel = select_rows()
    rec = load_rec()
    ref = ref_embeddings(rec, work)
    cache = work / "full_emb.pt"
    if cache.exists():
        xf = torch.load(cache)
    else:
        xf = embed_paths(rec, list(sel.path))
        torch.save(xf, cache)
    near = (xf @ ref.T).max(1).values > HOLDOUT_SIM
    print(f"{int(near.sum())} full images near hold-out/extra_eval")
    order = sorted([i for i in range(len(sel)) if not near[i]], key=lambda i: len(sel.named_l[i]))
    uniq = sorted(greedy_dedupe(xf, order, DEDUPE_SIM))
    src = sel.iloc[uniq][["channel", "post", "file", "decision", "named"]].reset_index(drop=True)
    src.insert(0, "uid", range(len(src)))
    src.to_csv(work / "sources.csv", index=False, encoding="utf-8")
    print(f"{len(src)} unique source images -> {work / 'sources.csv'}")
    sd = sd or work / "sheets"
    sd.mkdir(parents=True, exist_ok=True)
    per, cols, cell = 12, 4, 330
    for k in range(0, len(src), per):
        ch = src.iloc[k:k + per]
        sh = Image.new("RGB", (cols * cell, ((len(ch) + cols - 1) // cols) * (cell + 20)), "white")
        dr = ImageDraw.Draw(sh)
        for n, d in enumerate(ch.itertuples()):
            im = open_rgb(TG / "raw" / d.channel / d.file)
            im.thumbnail((cell - 4, cell - 4))
            x, y = (n % cols) * cell, (n // cols) * (cell + 20)
            sh.paste(im, (x + 2, y + 20))
            dr.text((x + 4, y + 4), f"u{d.uid} {d.channel[:10]} {d.named[:34]}", fill="blue")
        sh.save(sd / f"src_{k // per:03d}.jpg", quality=85)


def parse_labels(path: Path):
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.split("#")[0].split()
        if not t:
            continue
        assert t[1] in TARGETS, line
        out.append((int(t[0]), t[1], tuple(float(v) for v in t[2].split(",")) if len(t) > 2 else None))
    return out


def crop(work: Path, labels: Path, sd: Path | None):
    from udr.predict import NOT_FOOD_PROMPTS
    (work / "crops").mkdir(parents=True, exist_ok=True)
    for f in (work / "crops").glob("*.jpg"):
        f.unlink()
    src = pd.read_csv(work / "sources.csv").set_index("uid")
    rec = load_rec()
    ref = ref_embeddings(rec, work)
    col = {d.id: i for i, d in enumerate(rec.dishes)}
    protos = rec.text_protos.float()
    tidx = [len(rec.gate) - len(NOT_FOOD_PROMPTS) + NOT_FOOD_PROMPTS.index(p) for p in TEXT_PROMPTS]
    rows = []
    for uid, dish, frac in parse_labels(labels):
        d = src.loc[uid]
        im = open_rgb(TG / "raw" / d.channel / d.file)
        w, h = im.size
        if frac:
            bxs = [(int(frac[0] * w), int(frac[1] * h), int(frac[2] * w), int(frac[3] * h))]
        else:
            bxs = list(dict.fromkeys(plate_boxes(im) + boxes_for(w, h)))[:MAX_BOXES]
        x = rec.embed([im.crop(b) for b in bxs])
        food = rec.food_probability(x)
        txt = (100 * x @ rec.gate.T).softmax(-1)[:, tidx].sum(-1)
        area = torch.tensor([(b[2] - b[0]) * (b[3] - b[1]) / (w * h) for b in bxs])
        score = food * (1 - txt) * (0.6 + 0.4 * area.sqrt())
        b = int(score.argmax())
        zs = (100 * x[b] @ protos.T).softmax(-1)[col[dish]]  # zero-shot prob of the dish among all dishes
        rows.append(dict(dish=dish, uid=uid, channel=d.channel, post=int(d.post), source_file=d.file,
                         box=",".join(map(str, bxs[b])), food=round(float(food[b]), 3),
                         clip_prob=round(float(zs), 3), score=float(score[b]), emb=x[b]))
    xe = torch.stack([r.pop("emb") for r in rows])
    nearc = (xe @ ref.T).max(1).values > HOLDOUT_SIM
    keep = greedy_dedupe(xe, sorted([i for i in range(len(rows)) if not nearc[i]],
                                    key=lambda i: -rows[i]["score"]), DEDUPE_SIM)
    print(f"{len(rows)} labelled crops, {int(nearc.sum())} near hold-out/extra_eval, {len(keep)} after dedupe")
    df = pd.DataFrame([rows[i] for i in keep]).sort_values(["dish", "channel", "post"]).reset_index(drop=True)
    df["id"] = range(len(df))
    for d in df.itertuples():
        c = open_rgb(TG / "raw" / d.channel / d.source_file).crop(tuple(int(v) for v in d.box.split(",")))
        c.thumbnail((640, 640))
        c.save(work / "crops" / f"{d.id}.jpg", quality=90)
    df.to_csv(work / "candidates.csv", index=False, encoding="utf-8")
    print(df.dish.value_counts().to_string())
    sheets(work, sd)


def sheets(work: Path, sd: Path | None = None, per=30, cols=6, cell=220):
    df = pd.read_csv(work / "candidates.csv")
    sd = sd or work / "sheets"
    sd.mkdir(parents=True, exist_ok=True)
    for dish, g in df.groupby("dish"):
        ids = list(g.id)
        for k in range(0, len(ids), per):
            chunk = ids[k:k + per]
            sheet = Image.new("RGB", (cols * cell, ((len(chunk) + cols - 1) // cols) * (cell + 18)), "white")
            dr = ImageDraw.Draw(sheet)
            for n, i in enumerate(chunk):
                im = Image.open(work / "crops" / f"{i}.jpg")
                im.thumbnail((cell - 4, cell - 4))
                x, y = (n % cols) * cell, (n // cols) * (cell + 18)
                sheet.paste(im, (x + 2, y + 18))
                dr.text((x + 4, y + 3), f"#{i}", fill="red")
            sheet.save(sd / f"crops_{dish}_{k // per:02d}.jpg", quality=85)
    print(f"sheets in {sd}")


def export(work: Path, drop_file: Path | None):
    df = pd.read_csv(work / "candidates.csv")
    drop = set()
    if drop_file and drop_file.exists():
        drop = {int(t) for t in re.split(r"[\s,]+", drop_file.read_text()) if t.strip()}
    df = df[~df.id.isin(drop)]
    for f in OUT.glob("*/tgcrop_*.jpg"):  # rewrite only our own files
        f.unlink()
    out, k = [], {}
    for d in df.itertuples():
        key = (d.dish, d.channel, d.post)
        k[key] = k.get(key, -1) + 1
        name = f"tgcrop_{d.channel}_{d.post}_{k[key]}.jpg"
        (OUT / d.dish).mkdir(parents=True, exist_ok=True)
        c = open_rgb(TG / "raw" / d.channel / d.source_file).crop(tuple(int(v) for v in d.box.split(",")))
        c.thumbnail((640, 640))
        c.save(OUT / d.dish / name, quality=90)
        out.append(dict(dish=d.dish, file=f"{d.dish}/{name}", channel=d.channel, post=d.post,
                        source_file=d.source_file, box=d.box, clip_prob=d.clip_prob))
    pd.DataFrame(out, columns=["dish", "file", "channel", "post", "source_file", "box", "clip_prob"]).to_csv(
        OUT / "sources_tgcrop.csv", index=False, encoding="utf-8")
    print(pd.DataFrame(out).dish.value_counts().to_string() if out else "nothing exported")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sources", "crop", "sheets", "export"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--labels", type=Path, help="eye-checked labels: <uid> <dish> [x0,y0,x1,y1 fractions]")
    ap.add_argument("--drop", type=Path, help="candidate ids rejected on the crop sheets")
    ap.add_argument("--sheets", type=Path, help="contact-sheet dir (default <work>/sheets)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    {"sources": lambda: sources(a.work, a.sheets), "crop": lambda: crop(a.work, a.labels, a.sheets),
     "sheets": lambda: sheets(a.work, a.sheets), "export": lambda: export(a.work, a.drop)}[a.stage]()


if __name__ == "__main__":
    main()
