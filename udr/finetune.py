"""End-to-end fine-tuning of the CLIP image encoder (needs a GPU; use Google Colab or Kaggle).

    python -m udr.finetune --epochs 8                 # on a GPU machine
    python -m udr.finetune --epochs 8 --telegram      # also train on data/telegram/labeled
    python -m udr.finetune --smoke                  # 2 tiny steps on CPU, only checks the code runs

The frozen-backbone pipeline (udr.features + udr.train) is what runs on a laptop. This script is
the heavier alternative for comparison: the image tower is unfrozen and trained with a small
learning rate, the classifier starts from the text prototypes (as in udr.train), and layer-wise
learning-rate decay keeps the early, generic layers close to their pretrained values.

Saves models/<backbone>-ft/finetuned.pt and prints val/test accuracy per epoch.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from .common import BACKBONES, CAFD_DIR, DEFAULT_BACKBONE, FEATURES_DIR, MODELS_DIR, REPORTS_DIR, TELEGRAM_DIR, list_images, load_backbone, load_dishes, \
    telegram_holdout, text_prototypes
from .common import telegram_split as common_telegram_split
from .common import telegram_train_labels


class Folder(torch.utils.data.Dataset):
    def __init__(self, root, transform, ids, limit=None):
        self.items = [(p, ids[p.parent.name]) for p in list_images(root) if p.parent.name in ids][:limit]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), y


def telegram_split(ids, cafd_classes: set, min_class_images: int, backbone: str, seed: int = 0, extra_counts=None):
    """data/telegram/labeled -> (train items, held-out items), about 80/20 per dish.

    Uses the same split as train.py (common.telegram_split: data/telegram/holdout.csv when it exists,
    with hand-checked labels; else grouped by post and near-duplicates). Held-out items carry the
    checked label, and unchecked or dropped ones are not returned (but never trained on).
    A dish that CAFD does not cover is used only if it has at least `min_class_images` photos;
    with fewer it is swamped by the large classes, so it is left as a zero-shot dish.
    """
    import numpy as np

    root = TELEGRAM_DIR / "labeled"
    items, skipped = [], []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name in ids):
        imgs = list_images(cls_dir)
        y = ids[cls_dir.name]
        if y not in cafd_classes and len(imgs) + (extra_counts or {}).get(y, 0) < min_class_images:
            skipped.append(cls_dir.name)
            continue
        items += [(p, y) for p in imgs]
    if skipped:
        print(f"telegram: fewer than {min_class_images} photos, kept zero-shot: {', '.join(skipped)}")

    rel = [p.relative_to(root).as_posix() for p, _ in items]
    x = None
    cache = FEATURES_DIR / backbone / "telegram.npz"
    if cache.exists():  # cached embeddings let the split also group near-duplicates, as train.py does
        f = np.load(cache)
        row = {str(q).replace("\\", "/"): i for i, q in enumerate(f["paths"])}
        if all(r in row for r in rel):
            x = torch.from_numpy(f["x"][[row[r] for r in rel]].astype(np.float32))
    if x is None:
        print("telegram: no up-to-date telegram.npz, grouping by post only (run `python -m udr.features --telegram`)")
    held, test_y = common_telegram_split(rel, [y for _, y in items], ids, x)
    train_y = telegram_train_labels(rel, [y for _, y in items], ids)  # hand-checked training labels
    train = [(p, t) for (p, _), h, t in zip(items, held.tolist(), train_y.tolist()) if not h and t >= 0]
    held_items = [(p, t) for (p, _), h, t in zip(items, held.tolist(), test_y.tolist()) if h and t >= 0]
    print(f"telegram: +{len(train)} train, {int(held.sum())} held out, {len(held_items)} scored")
    return train, held_items


@torch.no_grad()
def embed(model, preprocess, paths, device, bs=256, workers=4):
    """Pretrained image embeddings (L2-normalised, fp16 on CPU) for duplicate search."""
    ds = Folder(CAFD_DIR / "val", preprocess, {}, 0)
    ds.items = [(p, 0) for p in paths]
    out = []
    model.eval()
    for x, _ in torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=workers):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(F.normalize(model.encode_image(x.to(device)).float(), dim=-1).half().cpu())
    return torch.cat(out) if out else torch.empty(0, 1)


def extra_split(model, preprocess, ids, cafd_classes, telegram_counts, eval_paths, min_class_images, device,
                dup_threshold=0.92, workers=4):
    """data/extra -> (train items, held-out items).

    Extra photos that nearly copy a CAFD val/test photo or a held-out Telegram photo are dropped:
    CAFSD and the Kaggle sets re-use CAFD and web images, and a copy on both sides would inflate the
    test scores. The rest is split with common.telegram_holdout (crops of one scene stay together).
    A dish without CAFD photos is trained only if Telegram + extra photos reach `min_class_images`.
    """
    from .extra_data import EXTRA_DIR

    items = [(p, ids[d.name]) for d in sorted(EXTRA_DIR.iterdir()) if d.is_dir() and d.name in ids for p in list_images(d)]
    if not items:
        return [], []
    x = embed(model, preprocess, [p for p, _ in items], device, workers=workers).to(device)
    ref = embed(model, preprocess, eval_paths, device, workers=workers).to(device)
    keep = torch.ones(len(items), dtype=torch.bool)
    for s in range(0, len(items), 2048):
        keep[s:s + 2048] = ((x[s:s + 2048] @ ref.T).max(1).values < dup_threshold).cpu()
    print(f"extra: {int((~keep).sum())} of {len(items)} photos dropped as copies of CAFD val/test or Telegram hold-out")
    y = torch.tensor([t for _, t in items])
    counts = torch.bincount(y[keep], minlength=len(ids))
    small = {int(c) for c in y.unique() if int(c) not in cafd_classes
             and int(counts[c]) + telegram_counts.get(int(c), 0) < min_class_images}
    keep &= torch.tensor([t not in small for t in y.tolist()])
    idx = keep.nonzero().flatten()
    items = [items[i] for i in idx.tolist()]
    rel = [p.relative_to(EXTRA_DIR).as_posix() for p, _ in items]
    held = telegram_holdout(rel, y[idx], x[idx].float().cpu(), held_fraction=0.15)
    train = [it for it, h in zip(items, held.tolist()) if not h]
    held_items = [it for it, h in zip(items, held.tolist()) if h]
    print(f"extra: +{len(train)} train, {len(held_items)} held out, {len({t for _, t in items})} dishes")
    return train, held_items


def evaluate(model, head, loader, device, seen):
    model.eval()
    correct = total = 0
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for x, y in loader:
            logits = head(F.normalize(model.encode_image(x.to(device)), dim=-1).float())
            mask = torch.full_like(logits, -1e9)
            mask[:, seen] = logits[:, seen]
            correct += (mask.argmax(1).cpu() == y).sum().item()
            total += len(y)
    return 100 * correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=BACKBONES)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5, help="learning rate of the last transformer block")
    ap.add_argument("--layer-decay", type=float, default=0.75)
    ap.add_argument("--telegram", action="store_true", help="add data/telegram/labeled (about 80 %% train, 20 %% held out, grouped by post)")
    ap.add_argument("--min-class-images", type=int, default=50,
                    help="Telegram photos a dish without CAFD photos needs before it becomes a trained class")
    ap.add_argument("--extra", action="store_true", help="add data/extra (built by udr.extra_data), 85 %% train, 15 %% held out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dishes = load_dishes()
    ids = {d.id: i for i, d in enumerate(dishes)}
    model, preprocess, tokenizer = load_backbone(args.backbone)
    protos = text_prototypes(model, tokenizer, dishes)
    scale = min(model.logit_scale.exp().item(), 100.0)

    from .train import Head
    head = Head(protos, scale).to(device)
    model.transformer = None  # text tower is no longer needed
    model.visual.requires_grad_(True)
    model.to(device)

    norm = preprocess.transforms[-1]
    size = preprocess.transforms[1].size
    train_tf = T.Compose([
        T.RandomResizedCrop(size, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.2), T.ToTensor(), norm, T.RandomErasing(p=0.25),
    ])
    limit = 16 if args.smoke else None
    bs = 8 if args.smoke else args.batch_size
    mk = lambda split, tf, shuffle: torch.utils.data.DataLoader(
        Folder(CAFD_DIR / split, tf, ids, limit), batch_size=bs, shuffle=shuffle, num_workers=0 if args.smoke else args.workers,
        drop_last=shuffle)
    train_dl, val_dl, test_dl = mk("train", train_tf, True), mk("val", preprocess, False), mk("test", preprocess, False)
    tg_dl = ex_dl = None
    cafd_classes = {ids[p.name] for p in (CAFD_DIR / "train").iterdir() if p.name in ids}
    workers = 0 if args.smoke else args.workers
    from .extra_data import EXTRA_DIR
    extra_counts = {}
    if args.extra and EXTRA_DIR.exists():
        for d in EXTRA_DIR.iterdir():
            if d.is_dir() and d.name in ids:
                extra_counts[ids[d.name]] = len(list_images(d))
    tg_train, tg_held = [], []
    if args.telegram:
        tg_train, tg_held = telegram_split(ids, cafd_classes, args.min_class_images, args.backbone, extra_counts=extra_counts)
        train_dl.dataset.items += tg_train[:limit]
        held = Folder(CAFD_DIR / "val", preprocess, ids, 0)
        held.items = tg_held[:limit]
        tg_dl = torch.utils.data.DataLoader(held, batch_size=bs, num_workers=workers)
    if args.extra:
        tg_counts = {}
        for _, y in tg_train + tg_held:
            tg_counts[y] = tg_counts.get(y, 0) + 1
        eval_paths = [p for p, _ in val_dl.dataset.items + test_dl.dataset.items + tg_held]
        ex_train, ex_held = extra_split(model, preprocess, ids, cafd_classes, tg_counts, eval_paths,
                                        args.min_class_images, device, workers=workers)
        train_dl.dataset.items += ex_train[:limit]
        held = Folder(CAFD_DIR / "val", preprocess, ids, 0)
        held.items = ex_held[:limit]
        ex_dl = torch.utils.data.DataLoader(held, batch_size=bs, num_workers=workers)
    seen = torch.tensor(sorted({y for _, y in train_dl.dataset.items}), device=device)

    # layer-wise lr decay: block i of n gets lr * decay^(n - 1 - i); stem gets the smallest
    blocks = list(model.visual.transformer.resblocks)
    groups = [{"params": head.parameters(), "lr": args.lr * 50}]
    block_ids = set()
    for i, b in enumerate(blocks):
        groups.append({"params": b.parameters(), "lr": args.lr * args.layer_decay ** (len(blocks) - 1 - i)})
        block_ids.update(id(p) for p in b.parameters())
    rest = [p for p in model.visual.parameters() if id(p) not in block_ids]
    groups.append({"params": rest, "lr": args.lr * args.layer_decay ** len(blocks)})
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    epochs = 1 if args.smoke else args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                total_steps=epochs * len(train_dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, history = 0.0, []
    for epoch in range(epochs):
        model.train()
        for step, (x, y) in enumerate(train_dl):
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                feats = F.normalize(model.encode_image(x.to(device)), dim=-1).float()
                loss = F.cross_entropy(head(feats), y.to(device), label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(train_dl)} loss {loss.item():.3f}", flush=True)
        val = evaluate(model, head, val_dl, device, seen)
        print(f"epoch {epoch}: val top-1 {val:.2f}")
        history.append({"epoch": epoch, "val_top1": val})
        if val >= best and not args.smoke:
            best = val
            out = MODELS_DIR / f"{args.backbone}-ft"
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"visual": model.visual.state_dict(), "head": head.state_dict(), "backbone": args.backbone,
                        "dish_ids": [d.id for d in dishes], "trained_ids": [dishes[i].id for i in seen.tolist()]},
                       out / "finetuned.pt")
    metrics = {"backbone": args.backbone, "epochs": epochs, "n_train": len(train_dl.dataset), "trained_classes": len(seen),
               "history": history}
    if not args.smoke:
        ckpt = torch.load(MODELS_DIR / f"{args.backbone}-ft" / "finetuned.pt", map_location=device)
        model.visual.load_state_dict(ckpt["visual"]); head.load_state_dict(ckpt["head"])
        metrics["best_val_top1"] = best
        metrics["cafd_test_top1"] = evaluate(model, head, test_dl, device, seen)
        print(f"best val {best:.2f}, test top-1 {metrics['cafd_test_top1']:.2f}")
    for name, dl in (("telegram", tg_dl), ("extra", ex_dl)):
        if dl is not None and len(dl.dataset):
            metrics[f"{name}_holdout"] = {"n": len(dl.dataset), "top1": evaluate(model, head, dl, device, seen)}
            print(f"{name} hold-out top-1 {metrics[name + '_holdout']['top1']:.2f} ({len(dl.dataset)} photos)")
    out = REPORTS_DIR / f"{args.backbone}-ft"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
