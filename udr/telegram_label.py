"""Turn collected Telegram posts into a weakly-labelled image dataset.

    python -m udr.telegram_label

For every downloaded image:
  1. A zero-shot gate drops non-food pictures (posters, price lists, people).
  2. The post caption is matched against the dish keywords in dishes.json
     (Uzbek Latin, Uzbek Cyrillic and Russian spellings).
  3. One dish named  -> accepted if the model also ranks that dish in its top 10.
     Several named   -> the model chooses among the named dishes only; accepted if it is confident.
     None named      -> left unlabeled; the model's guess is written to the review sheet.
  4. Near-duplicate photos (channels repost the same picture daily) are removed across all dishes.
     A copy under the same dish is dropped; copies under different dishes contradict each other,
     so every copy is dropped and marked "duplicate_conflict" in the review sheet.

Output:  data/telegram/labeled/<dish id>/<channel>_<file>.jpg
         data/telegram/review.csv   one row per image with caption, decision and model guess

The model gate uses models/<backbone>/before_telegram/head.pt (else head.pt) unless --head names
another checkpoint: a head that was itself trained on Telegram labels would confirm its own mistakes.

Set-lunch channels list salad, bread, fruit and tea as extras in almost every caption. Such side
dishes are ignored when they appear only in lines the channel repeats, and a photo is labelled as
a side dish only when the model's own first choice is that dish (otherwise it shows a main dish).

Open review.csv, spot-check the accepted rows, and move any wrong files by hand. Then run
`python -m udr.features --telegram` and `python -m udr.train` to retrain with the new photos.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from .common import DEFAULT_BACKBONE, MODELS_DIR, TELEGRAM_DIR, load_dishes
from .predict import Recognizer

RAW = TELEGRAM_DIR / "raw"
LABELED = TELEGRAM_DIR / "labeled"
SUFFIX = r"(?:lari|lar|si|ni|ga|dan|li|miz|i|лари|лар|ами|ни|га|дан|ли|ом|ов|ы|а|у|и|е)?"


def normalise(text: str) -> str:
    return re.sub(r"[ʻʼ’‘`´]", "'", text.lower())


def build_matchers():
    """dish id -> compiled regex matching any of its keywords as a whole word (plus common suffixes)."""
    out = {}
    for d in load_dishes():
        if d.keywords:
            alts = "|".join(re.escape(normalise(k)) for k in sorted(d.keywords, key=len, reverse=True))
            out[d.id] = re.compile(rf"(?<![\w'])(?:{alts}){SUFFIX}(?![\w'])")
    return out


def match_caption(text: str, matchers) -> list[str]:
    text = normalise(text)
    return [dish_id for dish_id, rx in matchers.items() if rx.search(text)]


# Dishes that set-lunch channels list as extras in every post ("Bonuslar: • Salat • Issiq non • Kompot").
SIDE_DISHES = {"salat", "taba-nan", "choy", "meva", "achichuk"}
SEGMENT_SEP = re.compile(r"[\n•|+/,▪➤✅—–]+|[\U0001F300-\U0001FAFF☀-➿]")


def segments(text: str) -> list[str]:
    return [s for s in (t.strip(" .,:;-!*\t") for t in SEGMENT_SEP.split(normalise(text))) if s]


def boilerplate(posts: list[str], min_share: float = 0.1) -> set[str]:
    """Caption segments one channel repeats in at least `min_share` of its posts (footer lines)."""
    from collections import Counter

    counts = Counter(s for text in posts for s in set(segments(text)))
    return {s for s, n in counts.items() if n >= max(5, min_share * len(posts))}


def named_dishes(text: str, matchers, repeated: set[str]) -> list[str]:
    """Dishes named in a caption. A side dish counts only if it is named outside the channel's
    repeated footer lines, so 'Bonus: salat, non' does not label the main-dish photo as salat."""
    named = match_caption(text, matchers)
    if any(d in SIDE_DISHES for d in named):
        own = match_caption(" | ".join(s for s in segments(text) if s not in repeated), matchers)
        named = [d for d in named if d not in SIDE_DISHES or d in own]
    return named


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--food-threshold", type=float, default=0.5)
    ap.add_argument("--choice-threshold", type=float, default=0.6, help="min confidence when a caption names several dishes")
    ap.add_argument("--dup-threshold", type=float, default=0.97, help="cosine similarity above which two photos are duplicates")
    ap.add_argument("--head", type=Path, default=None, help="checkpoint for the model gate (default models/<backbone>/before_telegram/head.pt if present, else head.pt)")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    if args.head is None:  # a head trained before any Telegram photos does not confirm its own past labels
        before = MODELS_DIR / args.backbone / "before_telegram" / "head.pt"
        args.head = before if before.exists() else MODELS_DIR / args.backbone / "head.pt"
    print(f"model gate: {args.head}")
    rec = Recognizer(args.backbone, args.head)
    matchers = build_matchers()
    if LABELED.exists():
        shutil.rmtree(LABELED)  # rebuilt from raw every run

    rows = []
    # Every accepted photo, across all dishes: its embedding, and the review row it belongs to.
    # A row whose label is "" was dropped as a conflicting duplicate but still catches later copies.
    bank, kept_rows = torch.empty(4096, rec.text_protos.shape[1]), []

    def keep(x, row):
        nonlocal bank
        if len(kept_rows) == len(bank):
            bank = torch.cat([bank, torch.empty_like(bank)])
        bank[len(kept_rows)] = x[0]
        kept_rows.append(row)

    for channel_dir in sorted(p for p in RAW.iterdir() if p.is_dir()):
        log = channel_dir / "posts.jsonl"
        if not log.exists():
            continue
        posts = {}
        for line in log.read_text(encoding="utf-8").splitlines():
            rec_ = json.loads(line)
            posts[rec_["post"]] = rec_
        repeated = boilerplate([p["text"] for p in posts.values()])
        for post in tqdm(posts.values(), desc=channel_dir.name):
            named = named_dishes(post["text"], matchers, repeated)
            for name in post["files"]:
                path = channel_dir / name
                row = {"channel": channel_dir.name, "post": post["post"], "file": name,
                       "caption": " ".join(post["text"].split())[:200], "named": " ".join(named),
                       "decision": "", "label": "", "model_top1": "", "model_prob": ""}
                rows.append(row)
                try:
                    image = Image.open(path).convert("RGB")
                except Exception:  # bundles for Colab leave out photos of posts that name no dish
                    row["decision"] = "unreadable" if named or path.exists() else "no_dish_in_caption"
                    continue
                x = rec.embed([image])
                if rec.food_probability(rec.embed([image], gate=True)).item() < args.food_threshold:
                    row["decision"] = "not_food"
                    continue
                probs = rec.head(x)[0].softmax(-1)
                top10 = [rec.dishes[i].id for i in probs.topk(10).indices.tolist()]
                row["model_top1"], row["model_prob"] = top10[0], f"{probs.max().item():.2f}"

                label = None
                if len(named) == 1:
                    label = named[0] if named[0] in top10 else None
                    row["decision"] = "caption" if label else "caption_rejected_by_model"
                elif len(named) > 1:
                    dish, p = rec.predict(image, k=1, restrict_to=named)["top"][0]
                    label = dish.id if p >= args.choice_threshold else None
                    row["decision"] = "caption+model" if label else "ambiguous"
                else:
                    row["decision"] = "no_dish_in_caption"
                if label in SIDE_DISHES and label != top10[0]:
                    label, row["decision"] = None, "side_dish_not_main"
                if label is None:
                    continue

                if kept_rows:
                    sim = bank[:len(kept_rows)] @ x[0]
                    copies = [kept_rows[i] for i in (sim > args.dup_threshold).nonzero().flatten().tolist()]
                    if copies:
                        if all(c["label"] == label for c in copies):
                            row["decision"] = "duplicate"
                            continue
                        row["decision"] = "duplicate_conflict"
                        for c in copies:  # the earlier copies are now in doubt too
                            if c["label"]:
                                (LABELED / c["label"] / f"{c['channel']}_{c['file']}").unlink(missing_ok=True)
                                c["label"], c["decision"] = "", "duplicate_conflict"
                        keep(x, row)
                        continue
                keep(x, row)
                row["label"] = label
                dest = LABELED / label
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest / f"{channel_dir.name}_{name}")

    with (TELEGRAM_DIR / "review.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["channel"])
        writer.writeheader()
        writer.writerows(rows)

    from collections import Counter
    print("\ndecisions:", dict(Counter(r["decision"] for r in rows)))
    print("labelled images per dish:", dict(Counter(r["label"] for r in rows if r["label"]).most_common()))
    print(f"review sheet: {TELEGRAM_DIR / 'review.csv'}")


if __name__ == "__main__":
    main()
