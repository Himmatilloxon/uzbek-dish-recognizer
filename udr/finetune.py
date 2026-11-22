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

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from .common import BACKBONES, CAFD_DIR, DEFAULT_BACKBONE, FEATURES_DIR, MODELS_DIR, TELEGRAM_DIR, list_images, load_backbone, load_dishes, \
    telegram_holdout, text_prototypes


class Folder(torch.utils.data.Dataset):
    def __init__(self, root, transform, ids, limit=None):
        self.items = [(p, ids[p.parent.name]) for p in list_images(root) if p.parent.name in ids][:limit]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), y


def telegram_split(ids, cafd_classes: set, min_class_images: int, backbone: str, seed: int = 0):
    """data/telegram/labeled -> (train items, held-out items), about 80/20 per dish.

    Uses the same grouped split as train.py (common.telegram_holdout), so whole posts and
    near-duplicate photos stay on one side and the two hold-out numbers are comparable.
    A dish that CAFD does not cover is used only if it has at least `min_class_images` photos;
    with fewer it is swamped by the large classes, so it is left as a zero-shot dish.
    """
    import numpy as np

    root = TELEGRAM_DIR / "labeled"
    items, skipped = [], []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name in ids):
        imgs = list_images(cls_dir)
        y = ids[cls_dir.name]
        if y not in cafd_classes and len(imgs) < min_class_images:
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
    held = telegram_holdout(rel, [y for _, y in items], x, seed=seed)
    train = [it for it, h in zip(items, held.tolist()) if not h]
    held_items = [it for it, h in zip(items, held.tolist()) if h]
    print(f"telegram: +{len(train)} train, {len(held_items)} held out")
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
    tg_dl = None
    if args.telegram:
        cafd_classes = {ids[p.name] for p in (CAFD_DIR / "train").iterdir() if p.name in ids}
        tg_train, tg_held = telegram_split(ids, cafd_classes, args.min_class_images, args.backbone)
        train_dl.dataset.items += tg_train[:limit]
        held = Folder(CAFD_DIR / "val", preprocess, ids, 0)
        held.items = tg_held[:limit]
        tg_dl = torch.utils.data.DataLoader(held, batch_size=bs, num_workers=0 if args.smoke else args.workers)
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

    best = 0.0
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
        if val >= best and not args.smoke:
            best = val
            out = MODELS_DIR / f"{args.backbone}-ft"
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"visual": model.visual.state_dict(), "head": head.state_dict(), "backbone": args.backbone,
                        "dish_ids": [d.id for d in dishes]}, out / "finetuned.pt")
    if not args.smoke:
        ckpt = torch.load(MODELS_DIR / f"{args.backbone}-ft" / "finetuned.pt", map_location=device)
        model.visual.load_state_dict(ckpt["visual"]); head.load_state_dict(ckpt["head"])
        print(f"best val {best:.2f}, test top-1 {evaluate(model, head, test_dl, device, seen):.2f}")
    if tg_dl is not None and len(tg_dl.dataset):
        print(f"telegram hold-out top-1 {evaluate(model, head, tg_dl, device, seen):.2f} ({len(tg_dl.dataset)} photos)")


if __name__ == "__main__":
    main()
