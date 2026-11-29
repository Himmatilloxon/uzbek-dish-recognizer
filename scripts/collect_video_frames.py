"""Collect training frames of finished dishes from YouTube cooking videos.

    python scripts/collect_video_frames.py search  [--dishes a,b]      # find candidate videos (yt-dlp search)
    python scripts/collect_video_frames.py extract [--dishes a,b] [--max-videos 20] [--target 100]
    python scripts/collect_video_frames.py sheet   --dish X            # numbered contact sheets for review
    python scripts/collect_video_frames.py drop    --dish X 3 7 12     # delete frames by sheet number
    python scripts/collect_video_frames.py dedupe                     # near-dups within dish and vs data/extra_eval
    python scripts/collect_video_frames.py manifest                   # write data/extra/sources_yt.csv
    python scripts/collect_video_frames.py clean                      # delete the raw video folder

Frames go to data/extra/<dish>/yt_<videoid>_<seconds>.jpg. Only files with the "yt_" prefix are ever
written or deleted by this script. Videos are downloaded at <= 480p, sampled at ~1 fps, scored with the
frozen CLIP model (food gate + head probability + text prototype), and deleted right after extraction.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXTRA = ROOT / "data" / "extra"
EVAL = ROOT / "data" / "extra_eval"
RAW = EXTRA / "_yt_raw"
META = RAW / "meta.json"          # file -> video info; survives until `clean`
DONE = RAW / "processed.json"     # dish -> list of processed video ids
MANIFEST = EXTRA / "sources_yt.csv"

DISHES = {
    "dimlama": (["dimlama", "димлама", "дымляма"], ["dimlama", "димлама", "дымляма", "dimlyama"]),
    "mastava": (["mastava", "мастава"], ["mastava", "мастава", "mastava retsept"]),
    "moshxorda": (["moshxo", "mashxurd", "машхурд", "mashhurd", "moshxurd", "мошхурд", "машхурда"],
                  ["moshxo'rda", "mashxurda", "машхурда", "mashhurda"]),
    "moshkichiri": (["kichiri", "кичири"], ["moshkichiri", "машкичири", "mosh kichiri", "мош кичири"]),
    "tandir-kabob": (["tandir", "тандыр", "тандир"], ["tandir kabob", "тандыр кабоб", "тандыр гушт", "tandir go'sht"]),
    "tuxum-barak": (["barak", "барак"], ["tuxum barak", "тухум барак", "chuchvara tuxum barak"]),
    "shivit-oshi": (["shivit", "шивит"], ["shivit oshi", "шивит оши", "shivit oshi retsept"]),
    "ganfan": (["ganfan", "ганфан", "гаңфан", "гanfan"], ["ganfan", "ганфан", "ganfan retsept"]),
    "halim": (["halim", "халим", "холим", "xalim", "halisa", "халиса", "xalisa", "хали"],
              ["halim uzbek", "халим узбекский", "halim retsept", "халим рецепт", "халиса рецепт", "xalisa tayyorlash",
               "halisa samarqand", "халим из пшеницы с мясом", "xalim tayyorlash"]),
    "sumalak": (["sumalak", "сумаляк", "сумалак", "sumalyak", "сумелек", "sumelek", "сумалок"],
                ["sumalak", "сумаляк", "сумалак", "sumalak tayyorlash", "сумаляк рецепт", "sumalak pishirish",
                 "сумалак пишириш", "sumalak recipe", "сумаляк на навруз варим", "sumalak qozonda"]),
}
MAX_DUR, MIN_DUR = 15 * 60, 20
# zero-shot "finished dish" gate: recipe videos are mostly raw ingredients, chopping and cooking steps
FINISHED = ["a photo of a cooked dish served on a plate", "a bowl of cooked food ready to eat",
            "a cooked stew in a large pot", "a bowl of soup", "a plate of cooked food on a dining table"]
NOT_FINISHED = ["raw vegetables and raw meat on a table", "raw chopped ingredients in bowls",
                "hands cutting vegetables on a cutting board", "a person talking in a kitchen",
                "people sitting at a table", "a title card with large text", "raw meat frying in a pan",
                "pouring water into a pot", "layers of raw vegetables in a pot", "raw dough on a table"]
PER_VIDEO = 8
SKIP_WORDS = ["ft.", "песня", "qo'shiq", "klip", "clip", "maruza", "маруза", "домла", "domla", "multik", "мультик",
              "animats", "drummer", "concert", "концерт", "haleem", "shahi"]


def jload(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def jsave(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def ydl_opts(**kw):
    base = {"quiet": True, "no_warnings": True, "noprogress": True, "cachedir": False}
    base.update(kw)
    return base


# ---------------------------------------------------------------- search
def cmd_search(args):
    import yt_dlp

    for dish in args.dishes:
        keys, queries = DISHES[dish]
        old = jload(RAW / f"candidates_{dish}.json", [])
        found = {c["id"]: c for c in old}
        with yt_dlp.YoutubeDL(ydl_opts(extract_flat=True)) as ydl:
            for q in queries:
                try:
                    res = ydl.extract_info(f"ytsearch{args.n}:{q}", download=False)
                except Exception as e:
                    print("search failed", q, e)
                    continue
                for e in res.get("entries") or []:
                    vid, title, dur = e.get("id"), e.get("title") or "", e.get("duration")
                    if not vid or vid in found or re.search(r"[ঀ-৿ऀ-ॿ؀-ۿ]", title) or not dur or not (MIN_DUR <= dur <= MAX_DUR):
                        continue
                    if not any(k in title.lower() for k in keys) or any(b in title.lower() for b in SKIP_WORDS):
                        continue
                    found[vid] = {"id": vid, "title": title, "duration": dur,
                                  "channel": e.get("channel") or e.get("uploader") or ""}
        cands = old + sorted((c for c in found.values() if c not in old), key=lambda c: c["duration"])
        jsave(RAW / f"candidates_{dish}.json", cands)
        print(f"{dish}: {len(cands)} candidate videos")


# ---------------------------------------------------------------- extract
def crop_bars(img):
    """Crop near-black borders (letterbox / pillarbox)."""
    import numpy as np

    g = img.mean(axis=2)
    rows, cols = np.where(g.mean(1) > 18)[0], np.where(g.mean(0) > 18)[0]
    if len(rows) < 20 or len(cols) < 20:
        return None
    img = img[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]
    h, w = img.shape[:2]
    if h > 1.4 * w:  # vertical short: keep the central 3:4 band, where the dish usually is
        nh = int(w * 4 / 3)
        top = (h - nh) // 2
        img = img[top: top + nh]
    return img


def sample_frames(path: Path, duration: float):
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or duration * fps)
    dur = n / fps if n else duration
    step = max(1.0, dur / 300)
    out, t = [], 1.0
    while t < dur - 0.5:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            break
        fr = crop_bars(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if fr is not None and fr.shape[0] > 100 and fr.shape[1] > 100:
            out.append((t, fr))
        t += step
    cap.release()
    return out, dur


def score(rec, frames, di):
    import torch
    from PIL import Image

    xs = []
    for i in range(0, len(frames), 32):
        xs.append(rec.embed([Image.fromarray(f) for _, f in frames[i: i + 32]]))
    x = torch.cat(xs)
    food = rec.food_probability(x)
    logits = rec.head(x)
    prob = logits.softmax(-1)[:, di]
    rank = (logits > logits[:, di: di + 1]).sum(-1)
    tcos = x @ rec.text_protos[di]
    fin = (100 * x @ rec.finished_gate.T).softmax(-1)[:, : len(FINISHED)].sum(-1)
    return x, food * fin, prob, rank, tcos


def to_jpeg(arr, path: Path):
    from PIL import Image

    im = Image.fromarray(arr).convert("RGB")
    im.thumbnail((640, 640))
    im.save(path, "JPEG", quality=90)


def cmd_extract(args):
    import torch
    import yt_dlp
    from udr.predict import Recognizer

    torch.set_num_threads(args.threads)
    rec = Recognizer("clip-b32", finetuned=False)
    import open_clip
    tok = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        rec.finished_gate = torch.nn.functional.normalize(
            rec.model.encode_text(tok(FINISHED + NOT_FINISHED)).float(), dim=-1)
    ids = [d.id for d in rec.dishes]
    meta, done = jload(META, {}), jload(DONE, {})
    vdir = RAW / "video"
    vdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for dish in args.dishes:
        di = ids.index(dish)
        out = EXTRA / dish
        out.mkdir(parents=True, exist_ok=True)
        cands = jload(RAW / f"candidates_{dish}.json", [])
        dd = done.setdefault(dish, [])
        have = lambda: len(list(out.glob("yt_*.jpg")))
        for c in cands:
            if have() >= args.target or len(dd) >= args.max_videos:
                break
            if c["id"] in dd:
                continue
            dd.append(c["id"])
            jsave(DONE, done)
            url = f"https://www.youtube.com/watch?v={c['id']}"
            for f in vdir.glob("*"):
                f.unlink()
            try:
                with yt_dlp.YoutubeDL(ydl_opts(format="18/134/135/133/bestvideo[height<=480][vcodec^=avc1]/best[height<=480][ext=mp4]",
                                               outtmpl=str(vdir / "%(id)s.%(ext)s"))) as ydl:
                    ydl.download([url])
                vf = next(vdir.glob(f"{c['id']}.*"))
                frames, dur = sample_frames(vf, c["duration"])
            except Exception as e:
                print(f"  skip {c['id']}: {str(e)[:120]}")
                continue
            finally:
                for f in vdir.glob("*"):
                    try:
                        f.unlink()
                    except OSError:
                        pass
            if not frames:
                continue
            x, food, prob, rank, tcos = score(rec, frames, di)
            pos = torch.tensor([t / dur for t, _ in frames])
            ok = (food > args.min_food) & (rank < args.max_rank)
            s = prob + 0.5 * (tcos - tcos.mean()) + 0.05 * pos
            order = [i for i in s.argsort(descending=True).tolist() if ok[i]]
            sel = []
            for i in order:
                if len(sel) >= PER_VIDEO:
                    break
                if any(abs(frames[i][0] - frames[j][0]) < 2.5 for j in sel):
                    continue
                if sel and (x[sel] @ x[i]).max() > args.max_sim:
                    continue
                sel.append(i)
            for i in sel:
                t = int(round(frames[i][0]))
                name = f"yt_{c['id']}_{t}.jpg"
                to_jpeg(frames[i][1], out / name)
                meta[f"{dish}/{name}"] = {"dish": dish, "file": f"{dish}/{name}", "video_id": c["id"],
                                          "video_url": url, "title": c["title"], "channel": c["channel"],
                                          "timestamp_s": t}
            jsave(META, meta)
            print(f"  {dish} {c['id']} {int(dur)}s frames={len(frames)} ok={int(ok.sum())} kept={len(sel)} "
                  f"total={have()} [{time.time() - t0:.0f}s] {c['title'][:50]}", flush=True)
        print(f"{dish}: {have()} frames from {len(dd)} tried videos", flush=True)


# ---------------------------------------------------------------- review
def yt_files(dish):
    return sorted((EXTRA / dish).glob("yt_*.jpg"))


def cmd_sheet(args):
    from PIL import Image, ImageDraw

    files = yt_files(args.dish)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cell, cols, per = 200, 6, 36
    paths = []
    for s in range(0, len(files), per):
        chunk = files[s: s + per]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, rows * cell), "white")
        dr = ImageDraw.Draw(sheet)
        for k, f in enumerate(chunk):
            im = Image.open(f).convert("RGB")
            im.thumbnail((cell - 4, cell - 4))
            x0, y0 = (k % cols) * cell, (k // cols) * cell
            sheet.paste(im, (x0 + 2, y0 + 2))
            dr.rectangle([x0 + 2, y0 + 2, x0 + 34, y0 + 20], fill="yellow")
            dr.text((x0 + 5, y0 + 4), str(s + k), fill="black")
        p = out / f"sheet_{args.dish}_{s // per}.jpg"
        sheet.save(p, quality=85)
        paths.append(str(p))
    print("\n".join(paths), f"\n{len(files)} files")


def cmd_drop(args):
    files = yt_files(args.dish)
    for n in args.nums:
        files[n].unlink()
    print(f"dropped {len(args.nums)}, {len(files) - len(args.nums)} left")


def embed_paths(rec, paths):
    import torch
    from PIL import Image

    xs = [rec.embed([Image.open(p) for p in paths[i: i + 32]]) for i in range(0, len(paths), 32)]
    return torch.cat(xs) if xs else torch.zeros(0, 512)


def cmd_dedupe(args):
    from udr.predict import Recognizer

    rec = Recognizer("clip-b32", finetuned=False)
    for dish in args.dishes:
        mine = yt_files(dish)
        if not mine:
            continue
        others = sorted(p for p in (EXTRA / dish).glob("*.jpg") if not p.name.startswith("yt_"))
        ev = sorted((EVAL / dish).glob("*.jpg")) if (EVAL / dish).exists() else []
        xm = embed_paths(rec, mine)
        drop = set()
        if ev:
            xe = embed_paths(rec, ev)
            drop |= {i for i, v in enumerate((xm @ xe.T).max(1).values.tolist()) if v > 0.93}
        if others:
            xo = embed_paths(rec, others)
            drop |= {i for i, v in enumerate((xm @ xo.T).max(1).values.tolist()) if v > 0.95}
        sim = xm @ xm.T
        for i in range(len(mine)):
            if i in drop:
                continue
            for j in range(i + 1, len(mine)):
                if j not in drop and sim[i, j] > 0.95:
                    drop.add(j)
        for i in drop:
            mine[i].unlink()
        print(f"{dish}: removed {len(drop)}, {len(mine) - len(drop)} left")


def cmd_manifest(args):
    meta = jload(META, {})
    old = {}
    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8") as f:
            old = {r["file"]: r for r in csv.DictReader(f)}
    rows = {**old, **meta}
    keep = [r for k, r in sorted(rows.items()) if (EXTRA / k).exists()]
    with MANIFEST.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["dish", "file", "video_id", "video_url", "title", "channel", "timestamp_s"])
        w.writeheader()
        w.writerows(keep)
    from collections import Counter
    n, v = Counter(r["dish"] for r in keep), {}
    for r in keep:
        v.setdefault(r["dish"], set()).add(r["video_id"])
    for d in sorted(n):
        print(f"{d}: {n[d]} frames, {len(v[d])} videos")


def cmd_clean(args):
    import shutil

    shutil.rmtree(RAW, ignore_errors=True)
    print("removed", RAW)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["search", "extract", "dedupe", "manifest", "clean"]:
        p = sub.add_parser(name)
        p.add_argument("--dishes", default=",".join(DISHES))
    sub.choices["search"].add_argument("--n", type=int, default=25)
    e = sub.choices["extract"]
    e.add_argument("--max-videos", type=int, default=20)
    e.add_argument("--target", type=int, default=110)
    e.add_argument("--min-food", type=float, default=0.4)
    e.add_argument("--max-rank", type=int, default=6)
    e.add_argument("--max-sim", type=float, default=0.92)
    e.add_argument("--threads", type=int, default=2)
    s = sub.add_parser("sheet")
    s.add_argument("--dish", required=True)
    s.add_argument("--out", default=str(RAW / "sheets"))
    d = sub.add_parser("drop")
    d.add_argument("--dish", required=True)
    d.add_argument("nums", nargs="+", type=int)
    args = ap.parse_args()
    if hasattr(args, "dishes"):
        args.dishes = [x for x in args.dishes.split(",") if x]
    {"search": cmd_search, "extract": cmd_extract, "sheet": cmd_sheet, "drop": cmd_drop,
     "dedupe": cmd_dedupe, "manifest": cmd_manifest, "clean": cmd_clean}[args.cmd](args)


if __name__ == "__main__":
    main()
