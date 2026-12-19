"""Score the released model on the hand-checked Telegram test set and the web photos, and save every
prediction (reports/<backbone>-ft/test_predictions.csv) for error analysis.

    python scripts/eval_testsets.py [--backbone clip-b16]
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from PIL import Image  # noqa: E402

from udr.common import list_images, released_backbone  # noqa: E402
from udr.predict import Recognizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default=released_backbone())
args = ap.parse_args()
rec = Recognizer(args.backbone)
tg = [(ROOT / "data/telegram/labeled" / r["file"], r["checked"])
      for r in csv.DictReader(open(ROOT / "data/telegram/holdout.csv", encoding="utf-8"))
      if r["checked"] and r["checked"] != "drop"]
web = [(p, p.parent.name) for p in list_images(ROOT / "data/extra_eval")]
rows, summary = [], {}
for name, items in (("telegram", tg), ("web", web)):
    c = Counter()
    for p, y in items:
        out = rec.predict(Image.open(p), k=5)
        top = [d.id for d, _ in out["top"]]
        rows.append({"set": name, "file": p.relative_to(ROOT).as_posix(), "true": y, "pred": top[0],
                     "p": round(out["top"][0][1], 4), "verdict": out["verdict"], "top5": " ".join(top)})
        c["n"] += 1; c["top1"] += top[0] == y; c["top5"] += y in top
        c["answered"] += out["verdict"] == "ok"; c["answered_right"] += out["verdict"] == "ok" and top[0] == y
    summary[name] = {"n": c["n"], "top1": round(100 * c["top1"] / c["n"], 1), "top5": round(100 * c["top5"] / c["n"], 1),
                     "answered": round(100 * c["answered"] / c["n"], 1),
                     "accuracy_when_answered": round(100 * c["answered_right"] / max(1, c["answered"]), 1)}
out_dir = ROOT / "reports" / f"{args.backbone}-ft"
with open(out_dir / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(out_dir / "test_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
