"""Collect openly licensed dish photos from Openverse and Wikimedia Commons into data/extra/<dish>/web_<n>.jpg.

    python -I scripts/collect_web.py search            # query the APIs -> data/extra/_web_raw/candidates.json
    python -I scripts/collect_web.py download          # fetch candidates -> data/extra/_web_raw/<dish>/<hash>.img
    python -I scripts/collect_web.py filter            # size / CLIP / dedupe / eval-leak filter + contact sheets
    python -I scripts/collect_web.py finalize --reject reject.txt   # write web_<n>.jpg + sources_web.csv

Downloads are untrusted data: they are only ever opened with PIL. No accounts or API keys are needed.
reject.txt lists "<dish> <sheet index>" pairs (or "<dish> all") chosen after looking at the contact sheets.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # run with -I, so the project root has to be added explicitly
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # -I ignores PYTHONIOENCODING

import requests  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

EXTRA = ROOT / "data" / "extra"
EVAL = ROOT / "data" / "extra_eval"
RAW = EXTRA / "_web_raw"
CANDS = RAW / "candidates.json"
KEPT = RAW / "kept.json"
MANIFEST = EXTRA / "sources_web.csv"
UA = {"User-Agent": "udr-dataset-builder/0.1 (open-licence food photo collection)"}

QUERIES = {
    "dimlama": ["dimlama", "димлама", "дымляма", "dymlama", "dimlyama", "dimlama uzbek", "димлама узбекская", "bosma dimlama"],
    "mastava": ["mastava", "мастава", "mastava soup", "mastava uzbek", "мастава суп"],
    "moshxorda": ["moshxorda", "mashkhurda", "mashhurda", "машхурда", "мошхурда", "moshxo'rda", "moshxoʻrda", "mash khurda", "mashhurda soup"],
    "moshkichiri": ["moshkichiri", "mashkichiri", "машкичири", "мошкичири", "mosh kichiri", "mash kichiri", "mashkichiri uzbek"],
    "tandir-kabob": ["tandir kabob", "tandyr kebab", "tandir kebab", "тандыр кабоб", "тандыр кебаб", "тандыр гушт",
                     "tandir gosht", "tandir goʻsht", "tandoor lamb uzbek", "tandir kabob uzbek"],
    "tuxum-barak": ["tuxum barak", "тухум барак", "tukhum barak", "barak khorezm", "barak khiva", "барак хорезм"],
    "shivit-oshi": ["shivit oshi", "шивит оши", "shivit", "шивит", "green noodles khiva", "khiva dill noodles"],
    "ganfan": ["ganfan", "ганфан", "gan fan uzbek", "гань фань"],
    "halim": ["halim uzbek", "халим", "халим узбекский", "halim tashkent", "halim porridge", "haleem uzbekistan",
              "halim samarkand", "halim taomi", "xalim", "halim navruz"],
    "sumalak": ["sumalak", "сумаляк", "сумалак", "sumalyak", "sumalak navruz", "samanu", "sumanak", "сумаляк навруз"],
}
COMMONS_CATS = {
    "dimlama": ["Dimlama"], "mastava": ["Mastava"], "sumalak": ["Sumalak", "Samanu"], "halim": ["Halim (Uzbek dish)"],
    "tandir-kabob": ["Tandir kabob"], "shivit-oshi": ["Shivit oshi"], "tuxum-barak": ["Tuxum barak"],
}


def get(url, **kw):
    for attempt in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=30, **kw)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            return r
        except requests.RequestException as e:
            print("  retry", e, file=sys.stderr)
            time.sleep(3)
    return None


def openverse(q):
    out = []
    for page in range(1, 6):
        r = get(f"https://api.openverse.org/v1/images/?q={quote(q)}&license_type=all-cc&page_size=20&page={page}")
        time.sleep(1.2)
        if r is None or r.status_code != 200:
            break
        js = r.json()
        for it in js.get("results", []):
            lic = f"cc-{it.get('license')} {it.get('license_version') or ''}".strip()
            if it.get("license") in ("pdm", "cc0"):
                lic = it["license"]
            out.append({"source_url": it["url"], "page_url": it.get("foreign_landing_url") or "",
                        "license": lic, "creator": it.get("creator") or "", "title": it.get("title") or "",
                        "via": "openverse", "query": q})
        if page >= js.get("page_count", 0):
            break
    return out


def commons_info(titles):
    out = []
    for i in range(0, len(titles), 40):
        r = get("https://commons.wikimedia.org/w/api.php", params={
            "action": "query", "format": "json", "titles": "|".join(titles[i:i + 40]), "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime", "iiurlwidth": 960})
        time.sleep(1)
        if r is None or r.status_code != 200:
            continue
        for p in r.json().get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [{}])[0]
            if not ii.get("mime", "").startswith("image/") or ii["mime"] == "image/svg+xml":
                continue
            md = ii.get("extmetadata", {})
            lic = md.get("LicenseShortName", {}).get("value", "")
            creator = md.get("Artist", {}).get("value", "")
            creator = re.sub("<[^>]+>", "", creator).strip()
            out.append({"source_url": ii.get("thumburl") or ii["url"], "page_url": ii.get("descriptionurl", ""),
                        "license": lic, "creator": creator, "title": p["title"], "via": "commons"})
    return out


def commons_search(q):
    r = get("https://commons.wikimedia.org/w/api.php", params={
        "action": "query", "format": "json", "list": "search", "srsearch": q, "srnamespace": 6, "srlimit": 100})
    time.sleep(1)
    if r is None or r.status_code != 200:
        return []
    titles = [s["title"] for s in r.json().get("query", {}).get("search", [])]
    return [dict(c, query=q) for c in commons_info(titles)]


def commons_category(cat, depth=1):
    titles, sub = [], []
    r = get("https://commons.wikimedia.org/w/api.php", params={
        "action": "query", "format": "json", "list": "categorymembers", "cmtitle": f"Category:{cat}",
        "cmtype": "file|subcat", "cmlimit": 500})
    time.sleep(1)
    if r is None or r.status_code != 200:
        return []
    for m in r.json().get("query", {}).get("categorymembers", []):
        (sub if m["ns"] == 14 else titles).append(m["title"])
    out = [dict(c, query=f"Category:{cat}") for c in commons_info(titles)]
    if depth > 0:
        for s in sub:
            out += commons_category(s.split(":", 1)[1], depth - 1)
    return out


def cmd_search(args):
    RAW.mkdir(parents=True, exist_ok=True)
    cands = json.loads(CANDS.read_text("utf-8")) if CANDS.exists() else {}
    dishes = args.dishes or list(QUERIES)
    for dish in dishes:
        found = list(cands.get(dish, []))  # merge with earlier runs
        for q in QUERIES[dish]:
            ov, cs = openverse(q), commons_search(q)
            print(f"{dish:14s} {q!r}: openverse {len(ov)}, commons {len(cs)}")
            found += ov + cs
        for cat in COMMONS_CATS.get(dish, []):
            cc = commons_category(cat)
            print(f"{dish:14s} Category:{cat}: {len(cc)}")
            found += cc
        seen, uniq = set(), []
        for c in found:
            if c["source_url"] not in seen:
                seen.add(c["source_url"])
                uniq.append(c)
        cands[dish] = uniq
        print(f"{dish}: {len(uniq)} unique candidates")
        CANDS.write_text(json.dumps(cands, ensure_ascii=False, indent=1), "utf-8")


def raw_path(dish, url):
    return RAW / dish / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".img")


KEYWORDS = {  # full-text search is noisy (e.g. "халим" matches whales): require the dish name in title or URL
    "dimlama": ["dimlam", "димлам", "дымлям", "dymlam", "dimlyam"],
    "mastava": ["mastav", "мастав"],
    "moshxorda": ["moshx", "mashkh", "mashh", "машхурд", "мошхурд", "khurda", "xo'rda"],
    "moshkichiri": ["kichiri", "кичири"],
    "tandir-kabob": ["tandir", "tandyr", "тандыр", "tandoor"],
    "tuxum-barak": ["barak", "барак"],
    "shivit-oshi": ["shivit", "шивит", "noodle"],
    "ganfan": ["ganfan", "ганфан"],
    "halim": ["halim", "халим", "haleem"],
    "sumalak": ["sumal", "сумал", "samanu", "sumanak", "суман", "сумаляк"],
}


def relevant(dish, c):
    if c.get("query", "").startswith("Category:"):
        return True
    from urllib.parse import unquote
    text = (c.get("title", "") + " " + unquote(c.get("page_url", "")) + " " + unquote(c["source_url"])).lower()
    return any(k in text for k in KEYWORDS[dish])


def wikimedia_file(url):
    """'a/ab/Name.jpg' for a Wikimedia Commons original or thumbnail URL, else None."""
    m = re.search(r"wikimedia\.org/wikipedia/commons/(?:thumb/)?([0-9a-f]/[0-9a-f]{2}/[^/?]+)", url)
    return m.group(1) if m else None


def cmd_download(args):
    cands = json.loads(CANDS.read_text("utf-8"))
    done_wm = set()
    for dish, items in cands.items():  # Commons files already on disk
        for c in items:
            if wikimedia_file(c["source_url"]) and raw_path(dish, c["source_url"]).exists():
                done_wm.add(wikimedia_file(c["source_url"]))
    for dish, items in cands.items():
        if args.dishes and dish not in args.dishes:
            continue
        (RAW / dish).mkdir(parents=True, exist_ok=True)
        n = 0
        for c in items:
            p = raw_path(dish, c["source_url"])
            if p.exists() or p.with_suffix(".bad").exists() or not relevant(dish, c):
                continue
            wf = wikimedia_file(c["source_url"])
            if wf in done_wm:  # same Commons file found through Openverse and the Commons API
                continue
            # Wikimedia throttles bots that fetch originals or non-standard widths; use standard thumbnails
            urls = ([f"https://upload.wikimedia.org/wikipedia/commons/thumb/{wf}/{w}px-{wf.rsplit('/', 1)[1]}"
                     for w in (960, 500)] if wf else [c["source_url"]])
            r = None
            for url in urls:
                r = None
                for _ in range(2):
                    try:
                        r = requests.get(url, headers=UA, timeout=30)
                    except requests.RequestException:
                        r = None
                    if r is not None and r.status_code == 429:
                        wait = min(int(r.headers.get("retry-after", "60") or 60), 900)
                        print(f"  429 {url[:90]}, waiting {wait}s", flush=True)
                        time.sleep(wait)
                        continue
                    break
                time.sleep(8.0 if wf else 0.5)
                if r is not None and r.status_code == 200:
                    break
            if r is not None and r.status_code == 429:
                continue  # try again on the next run
            if wf:
                done_wm.add(wf)
            ok = r is not None and r.status_code == 200 and r.headers.get("content-type", "").startswith("image/")
            if ok and len(r.content) < 30_000_000:
                p.write_bytes(r.content)
                n += 1
            else:
                p.with_suffix(".bad").write_text(str(r.status_code if r is not None else "err"))
        print(f"{dish}: downloaded {n} new")


def load_rgb(path):
    try:
        im = Image.open(path)
        im.load()
        return im.convert("RGB")
    except Exception:
        return None


def batched(seq, n=32):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def cmd_filter(args):
    import torch
    from udr.predict import Recognizer
    rec = Recognizer("clip-b32", finetuned=False)
    ids = [d.id for d in rec.dishes]
    cands = json.loads(CANDS.read_text("utf-8"))
    # evaluation photos (all dishes) must not leak into training
    ev_paths = sorted(EVAL.glob("*/*.jpg"))
    ev = torch.cat([rec.embed([load_rgb(p) for p in b]) for b in batched(ev_paths)]) if ev_paths else torch.zeros(0, 512)
    # existing non-web photos in data/extra (yt_, tgcrop_) to avoid duplicating them
    others = [p for p in EXTRA.glob("*/*.jpg") if not p.name.startswith("web_")]
    ot = torch.cat([rec.embed([load_rgb(p) for p in b]) for b in batched(others)]) if others else torch.zeros(0, 512)
    kept_all = {}
    sheet_dir = RAW / "sheets"
    sheet_dir.mkdir(exist_ok=True)
    for dish, items in cands.items():
        if args.dishes and dish not in args.dishes:
            continue
        di = ids.index(dish)
        rows = []
        for c in items:
            p = raw_path(dish, c["source_url"])
            if not p.exists():
                continue
            im = load_rgb(p)
            if im is None or min(im.size) < 200:
                continue
            rows.append((c, p, im))
        kept, embs = [], []
        for b in batched(rows):
            x = rec.embed([im for _, _, im in b])
            food = rec.food_probability(x)
            zs = (100 * x @ rec.text_protos.T).softmax(-1)
            for (c, p, im), xi, f, z in zip(b, x, food, zs):
                rank = int((z > z[di]).sum())
                if f < args.min_food or rank >= args.max_rank:
                    continue
                if len(ev) and float((ev @ xi).max()) > 0.93:
                    continue
                if len(ot) and float((ot @ xi).max()) > 0.95:
                    continue
                if embs and float((torch.stack(embs) @ xi).max()) > 0.95:
                    continue
                embs.append(xi)
                kept.append(dict(c, raw=str(p.relative_to(ROOT)), food=round(float(f), 3), rank=rank,
                                 zs=round(float(z[di]), 3)))
        kept_all[dish] = kept
        print(f"{dish}: {len(rows)} usable downloads -> {len(kept)} kept by CLIP filter")
        for s in range(0, max(len(kept), 1), 48):
            contact_sheet(kept[s:s + 48], s, sheet_dir / f"{dish}_{s // 48}.jpg")
    old = json.loads(KEPT.read_text("utf-8")) if KEPT.exists() else {}
    old.update(kept_all)
    KEPT.write_text(json.dumps(old, ensure_ascii=False, indent=1), "utf-8")


def contact_sheet(items, start, out, cols=8, size=200):
    rows = max(1, (len(items) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * size, rows * size), "white")
    d = ImageDraw.Draw(sheet)
    for k, it in enumerate(items):
        im = load_rgb(ROOT / it["raw"])
        im.thumbnail((size - 4, size - 4))
        x, y = (k % cols) * size, (k // cols) * size
        sheet.paste(im, (x + 2, y + 2))
        d.rectangle([x + 2, y + 2, x + 40, y + 22], fill="black")
        d.text((x + 5, y + 6), str(start + k), fill="yellow")
    sheet.save(out, quality=85)


def cmd_finalize(args):
    kept = json.loads(KEPT.read_text("utf-8"))
    reject = {}
    for line in Path(args.reject).read_text("utf-8").splitlines():
        parts = line.split("#")[0].split()
        if parts:
            reject.setdefault(parts[0], set()).update(parts[1:])
    new_file = not MANIFEST.exists()
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["dish", "file", "source_url", "page_url", "license", "creator"])
        for dish, items in kept.items():
            rej = reject.get(dish, set())
            if "all" in rej:
                continue
            out_dir = EXTRA / dish
            out_dir.mkdir(parents=True, exist_ok=True)
            n = max([int(p.stem[4:]) for p in out_dir.glob("web_*.jpg") if p.stem[4:].isdigit()] + [-1]) + 1
            written = 0
            for k, it in enumerate(items):
                if str(k) in rej:
                    continue
                im = load_rgb(ROOT / it["raw"])
                im.thumbnail((640, 640), Image.LANCZOS)
                name = f"web_{n}.jpg"
                im.save(out_dir / name, "JPEG", quality=90)
                w.writerow([dish, f"{dish}/{name}", it["source_url"], it["page_url"], it["license"], it["creator"]])
                n += 1
                written += 1
            print(f"{dish}: wrote {written}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["search", "download", "filter", "finalize"])
    ap.add_argument("--dishes", nargs="*")
    ap.add_argument("--min-food", type=float, default=0.5)
    ap.add_argument("--max-rank", type=int, default=15, help="keep if the dish is within this zero-shot rank")
    ap.add_argument("--reject")
    args = ap.parse_args()
    {"search": cmd_search, "download": cmd_download, "filter": cmd_filter, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
