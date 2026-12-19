"""Confidence calibration and the "unknown dish" threshold.

    python -m udr.calibrate                                  # CAFD val
    python -m udr.calibrate --folder data/extra_eval --unknown data/unknown_food

Softmax scores of the head do not match its real accuracy, and every photo is mapped to one of the known dishes.
Two fixes, both fitted on labelled photos the model was not trained on:

1. Temperature scaling (Guo et al. 2017): one scalar T divides the logits and is chosen to minimise
   the negative log-likelihood. It changes the confidence, never the ranking.
2. A rejection threshold on the calibrated top-1 probability (selective prediction): below it the
   answer is "unsure" instead of a dish. It is the lowest threshold whose accepted predictions reach
   --target-accuracy on the calibration photos, but never below --min-threshold: the labelled photos
   show only known dishes, so accuracy on them says nothing about dishes outside the catalogue.

With --unknown <folder> (any photos of food that is NOT in the catalogue, in any layout) the script
also reports how many of them are rejected, which is the number that matters for a bot.

Writes models/<backbone>[-ft]/calibration.json, which predict.Recognizer loads automatically.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from .common import released_backbone, CAFD_DIR, DEFAULT_BACKBONE, IMAGE_EXTS, REPORTS_DIR, ROOT, list_images
from .predict import Recognizer, calibration_path

# 402 Food-101 photos of dishes outside the catalogue, fine-tuned clip-b32: 47 % got a confident (wrong)
# answer at the 0.62 that 95 % accuracy on known dishes asks for, 30 % at 0.8
MIN_THRESHOLD = 0.8


def collect_labelled(rec: Recognizer, roots: list[Path]) -> list[tuple[Path, int]]:
    ids = {d.id: i for i, d in enumerate(rec.dishes)}
    items = []
    for root in roots:
        for cls_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name in ids):
            items += [(p, ids[cls_dir.name]) for p in list_images(cls_dir)]
    return items


def logits_for(rec: Recognizer, paths: list[Path], bs: int = 64) -> torch.Tensor:
    out = []
    for s in range(0, len(paths), bs):
        x = rec.embed([Image.open(p) for p in paths[s:s + bs]])
        out.append(rec.head(x))
        print(f"\r  {min(s + bs, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    return torch.cat(out)


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    log_t = torch.zeros(1, requires_grad=True)  # optimise log T so that T stays positive
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def ece(probs: torch.Tensor, y: torch.Tensor, bins: int = 15) -> float:
    """Expected calibration error: average |accuracy - confidence| over equal-width confidence bins."""
    conf, pred = probs.max(1)
    correct = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean().item() * abs(correct[m].mean().item() - conf[m].mean().item())
    return total


def pick_threshold(conf: torch.Tensor, correct: torch.Tensor, target: float) -> float:
    """Lowest threshold t such that predictions with conf >= t are at least `target` accurate."""
    order = conf.argsort(descending=True)
    acc = correct[order].float().cumsum(0) / torch.arange(1, len(order) + 1)
    ok = (acc >= target).nonzero()
    if len(ok) == 0:
        return 1.0
    return float(conf[order][ok.max()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=released_backbone())
    ap.add_argument("--frozen", action="store_true", help="calibrate the frozen-backbone head even if a fine-tuned model exists")
    ap.add_argument("--folder", type=Path, action="append", default=[],
                    help="extra labelled folder <root>/<dish id>/*.jpg, not used in training (repeatable)")
    ap.add_argument("--no-cafd", action="store_true", help="do not use the CAFD val split")
    ap.add_argument("--unknown", type=Path, help="photos of dishes that are not in the catalogue, any layout")
    ap.add_argument("--target-accuracy", type=float, default=0.95)
    ap.add_argument("--min-threshold", type=float, default=MIN_THRESHOLD, help="floor for the threshold, against unknown dishes")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    rec = Recognizer(args.backbone, finetuned=False if args.frozen else None, calibrated=False)
    roots = ([] if args.no_cafd else [CAFD_DIR / "val"]) + args.folder
    roots = [r for r in roots if r.exists()]
    if not roots:
        raise SystemExit("no calibration photos: run udr.download_data or pass --folder")
    items = collect_labelled(rec, roots)
    print(f"model: {rec.kind}; {len(items)} labelled photos from {', '.join(map(str, roots))}")
    logits = logits_for(rec, [p for p, _ in items])
    y = torch.tensor([t for _, t in items])

    with torch.enable_grad():
        T = fit_temperature(logits, y)
    before, after = logits.softmax(1), (logits / T).softmax(1)
    conf, pred = after.max(1)
    correct = pred == y
    thr = max(pick_threshold(conf, correct, args.target_accuracy), args.min_threshold)
    keep = conf >= thr
    report = {
        "model": rec.kind,
        "temperature": round(T, 4),
        "threshold": round(thr, 4),
        "target_accuracy": args.target_accuracy,
        "min_threshold": args.min_threshold,
        "n": len(items),
        "sources": [r.resolve().relative_to(ROOT).as_posix() if r.resolve().is_relative_to(ROOT) else str(r) for r in roots],
        "top1": round(100 * correct.float().mean().item(), 2),
        "ece_before": round(100 * ece(before, y), 2),
        "ece_after": round(100 * ece(after, y), 2),
        "coverage": round(100 * keep.float().mean().item(), 2),
        "accuracy_when_answered": round(100 * correct[keep].float().mean().item(), 2) if keep.any() else None,
    }
    if args.unknown:
        paths = [p for p in sorted(args.unknown.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
        if paths:
            u_conf = (logits_for(rec, paths) / T).softmax(1).max(1).values
            report["unknown"] = {"n": len(paths), "rejected": round(100 * (u_conf < thr).float().mean().item(), 2)}

    text = json.dumps(report, indent=1)
    out = calibration_path(rec.backbone, rec.kind)
    rep = REPORTS_DIR / out.parent.name / "calibration.json"  # models/ is not in git, reports/ is
    for path in (out, rep):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print(f"saved {out} and {rep}")


if __name__ == "__main__":
    main()
