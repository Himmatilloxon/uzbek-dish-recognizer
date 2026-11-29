"""Train and compare classifiers on cached embeddings (runs on CPU in about a minute).

    python -m udr.train
    python -m udr.train --backbone clip-b16

Methods compared on the CAFD test split:
    zero-shot   image embedding vs. text prototype, no training
    knn         cosine k-nearest-neighbours on the training embeddings
    logreg      scikit-learn logistic regression, random init, trained classes only
    text-init   linear head initialised from the text prototypes and fine-tuned; dishes with no
                training images keep their text prototype, so the model stays open-vocabulary

"closed" = scored over the classes that have training images; "open" = scored over every dish in
dishes.json, including the zero-shot-only ones as distractors.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

from .common import BACKBONES, DEFAULT_BACKBONE, FEATURES_DIR, MODELS_DIR, REPORTS_DIR, load_backbone, load_dishes, \
    telegram_split, telegram_train_labels, text_prototypes


def load_split(backbone: str, name: str):
    f = np.load(FEATURES_DIR / backbone / f"{name}.npz")
    return torch.from_numpy(f["x"].astype(np.float32)), torch.from_numpy(f["y"].astype(np.int64))


def scores(logits: torch.Tensor, y: torch.Tensor) -> dict:
    top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices
    pred = top5[:, 0]
    return {
        "top1": round((pred == y).float().mean().item() * 100, 2),
        "top5": round((top5 == y[:, None]).any(1).float().mean().item() * 100, 2),
        "macro_f1": round(f1_score(y.numpy(), pred.numpy(), average="macro", labels=y.unique().numpy()) * 100, 2),
    }


def closed(logits: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
    """Mask out classes without training images."""
    out = torch.full_like(logits, -1e9)
    out[:, seen] = logits[:, seen]
    return out


class Head(torch.nn.Module):
    """logits = scale * x @ W^T + b, with W initialised from text prototypes."""

    def __init__(self, protos: torch.Tensor, scale: float):
        super().__init__()
        self.weight = torch.nn.Parameter(protos.clone())
        self.bias = torch.nn.Parameter(torch.zeros(len(protos)))
        self.log_scale = torch.nn.Parameter(torch.tensor(float(np.log(scale))))

    def forward(self, x):
        return self.log_scale.exp() * x @ self.weight.T + self.bias


def train_head(protos, scale, xtr, ytr, seen, reg, epochs=60, lr=2e-3, bs=256, seed=0):
    torch.manual_seed(seed)
    head = Head(protos, scale)
    frozen = torch.ones(len(protos), dtype=torch.bool)
    frozen[seen] = False
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    steps = epochs * (len(xtr) // bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for _ in range(epochs):
        for idx in torch.randperm(len(xtr)).split(bs):
            x = xtr[idx]
            x = F.normalize(x + 0.03 * torch.randn_like(x), dim=-1)  # light feature-space augmentation
            loss = F.cross_entropy(head(x), ytr[idx], label_smoothing=0.1)
            loss = loss + reg * (head.weight - protos).pow(2).sum(1).mean()  # stay near the text prototypes
            opt.zero_grad()
            loss.backward()
            head.weight.grad[frozen] = 0  # zero-shot-only dishes keep their text prototype
            head.bias.grad[frozen] = 0
            opt.step()
            sched.step()
    return head.eval()


def choose_seen_offset(protos, scale, xtr, ytr, xva, yva, reg, max_seen_drop, n_holdout=8, n_splits=3):
    """Calibrated stacking (Chao et al., 2016) with the offset chosen by simulating unseen dishes.

    A head trained on some classes scores those classes too high on photos of classes it never saw.
    Subtracting a constant gamma from the trained-class logits corrects this, but gamma cannot be
    chosen on normal validation data, which contains trained classes only. So: hide `n_holdout`
    CAFD classes from training (their rows stay text prototypes, exactly like the real zero-shot
    dishes), train, and measure validation accuracy on the trained and on the hidden classes for
    each gamma, averaged over `n_splits` random class splits. The chosen gamma is the largest one
    that lowers trained-class accuracy by at most `max_seen_drop` points: trained dishes are the
    common ones, so they are protected, and the hidden classes get whatever that budget buys.
    """
    gammas = [g / 2 for g in range(0, 13)]
    classes = ytr.unique()
    table = torch.zeros(n_splits, len(gammas), 2)
    for s in range(n_splits):
        perm = classes[torch.randperm(len(classes), generator=torch.Generator().manual_seed(s))]
        hidden, seen = perm[:n_holdout], perm[n_holdout:]
        keep = ~torch.isin(ytr, hidden)
        head = train_head(protos, scale, xtr[keep], ytr[keep], seen, reg, seed=s)
        seen_mask = torch.zeros(len(protos))
        seen_mask[seen] = 1
        is_hidden = torch.isin(yva, hidden)
        with torch.no_grad():
            logits = head(xva)
        for j, g in enumerate(gammas):
            correct = (logits - g * seen_mask).argmax(1) == yva
            table[s, j, 0] = correct[~is_hidden].float().mean()
            table[s, j, 1] = correct[is_hidden].float().mean()
    seen_acc, hidden_acc = table.mean(0).T
    hmean = 2 * seen_acc * hidden_acc / (seen_acc + hidden_acc + 1e-9)
    ok = (seen_acc[0] - seen_acc) * 100 <= max_seen_drop
    best = int(ok.nonzero().max())
    curve = [{"gamma": g, "seen": round(a.item() * 100, 1), "hidden": round(b.item() * 100, 1),
              "hmean": round(h.item() * 100, 1)} for g, a, b, h in zip(gammas, seen_acc, hidden_acc, hmean)]
    return gammas[best], curve


def plots(cm: np.ndarray, names: list[str], out_dir, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    """cm: [n classes, n classes + 1]; the last column counts predictions of a zero-shot-only dish."""
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names) + 1), names + ["(zero-shot dish)"], rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{title}: row-normalised confusion matrix")
    fig.colorbar(im, fraction=0.04)
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=130); plt.close(fig)

    acc = norm[:, :-1].diagonal() * 100
    order = np.argsort(acc)
    fig, ax = plt.subplots(figsize=(7, 10))
    ax.barh([names[i] for i in order], acc[order], color="#3b6ea5")
    ax.set_xlabel("per-class accuracy (recall), %"); ax.set_xlim(0, 100); ax.set_title(title)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(out_dir / "per_class_accuracy.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=BACKBONES)
    ap.add_argument("--max-seen-drop", type=float, default=1.5,
                    help="accuracy points the trained dishes may lose so that zero-shot dishes stay reachable")
    ap.add_argument("--min-class-images", type=int, default=50,
                    help="Telegram + extra photos a dish without CAFD photos needs before it becomes a trained class")
    args = ap.parse_args()

    dishes = load_dishes()
    xtr, ytr = load_split(args.backbone, "train")
    xva, yva = load_split(args.backbone, "val")
    xte, yte = load_split(args.backbone, "test")

    id_index = {d.id: i for i, d in enumerate(dishes)}
    extra_x, extra_y = [], []  # photos beyond CAFD; filtered per dish below
    tg_path = FEATURES_DIR / args.backbone / "telegram.npz"
    tg_test = None
    if tg_path.exists():  # Telegram photos: the fixed hold-out is test only, the rest joins training
        xtg, ytg = load_split(args.backbone, "telegram")
        tg_paths = np.load(tg_path)["paths"]
        # holdout.csv if present (fixed, hand-checked labels), else grouped by post and near-duplicates
        held, test_y = telegram_split(tg_paths, ytg, id_index, xtg)
        train_y = telegram_train_labels(tg_paths, ytg, id_index)  # hand-checked training labels
        use = ~held & (train_y >= 0)
        scored = held & (test_y >= 0)
        tg_test = (xtg[scored], test_y[scored])
        extra_x.append(xtg[use]); extra_y.append(train_y[use])
        print(f"telegram: {int(use.sum())} for training ({int((~held & (train_y < 0)).sum())} dropped by the hand check), "
              f"{int(held.sum())} held out, {int(scored.sum())} scored")
    if (FEATURES_DIR / args.backbone / "extra.npz").exists():  # data/extra: open datasets, web, video frames
        xex, yex = load_split(args.backbone, "extra")
        extra_x.append(xex); extra_y.append(yex)
        print(f"extra: {len(yex)} photos of {len(yex.unique())} dishes")
    if extra_x:
        xadd, yadd = torch.cat(extra_x), torch.cat(extra_y)
        # A new dish with only a handful of photos is swamped by the ~250-photo CAFD classes and ends
        # up worse than its text prototype, so it stays zero-shot until it has enough photos.
        counts = torch.bincount(yadd, minlength=len(dishes))
        enough = torch.isin(yadd, ytr.unique()) | (counts[yadd] >= args.min_class_images)
        skipped = sorted({dishes[i].id for i in yadd[~enough].tolist()})
        if skipped:
            print(f"fewer than {args.min_class_images} photos, kept zero-shot: {', '.join(skipped)}")
        xtr, ytr = torch.cat([xtr, xadd[enough]]), torch.cat([ytr, yadd[enough]])

    seen = ytr.unique()
    print(f"{len(ytr)} train / {len(yva)} val / {len(yte)} test, {len(seen)} trained classes, {len(dishes)} dishes")

    model, _, tokenizer = load_backbone(args.backbone)
    protos = text_prototypes(model, tokenizer, dishes)
    scale = min(model.logit_scale.exp().item(), 100.0)
    del model

    results = {}

    def record(name, logits_te):
        results[name] = {"closed": scores(closed(logits_te, seen), yte), "open": scores(logits_te, yte)}
        print(f"{name:10s} closed {results[name]['closed']}  open {results[name]['open']}")

    # 1. zero-shot
    record("zero-shot", xte @ protos.T)

    # 2. kNN (k chosen on val)
    def knn_logits(x, k):
        sim, idx = (x @ xtr.T).topk(k, dim=1)
        out = torch.zeros(len(x), len(dishes))
        return out.scatter_add_(1, ytr[idx], sim.clamp(min=0) ** 3)  # similarity-weighted vote
    k = max((1, 5, 10, 20), key=lambda k: scores(knn_logits(xva, k), yva)["top1"])
    results_k = k
    record("knn", knn_logits(xte, k))

    # 3. logistic regression (C chosen on val)
    best = None
    for C in (1, 3, 10, 30, 100):
        clf = LogisticRegression(C=C, max_iter=2000).fit(xtr.numpy(), ytr.numpy())
        acc = clf.score(xva.numpy(), yva.numpy())
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    _, C, clf = best
    lr_logits = torch.full((len(xte), len(dishes)), -1e9)
    lr_logits[:, torch.from_numpy(clf.classes_)] = torch.from_numpy(clf.decision_function(xte.numpy())).float()
    results["logreg"] = {"closed": scores(lr_logits, yte), "open": None}
    print(f"logreg     closed {results['logreg']['closed']}  (C={C})")

    # 4. text-initialised head (regularisation chosen on val, open-set top-1)
    best = None
    for reg in (0.0, 0.3, 1.0, 3.0):
        head = train_head(protos, scale, xtr, ytr, seen, reg)
        with torch.no_grad():
            acc = scores(head(xva), yva)["top1"]
        print(f"  text-init reg={reg}: val open top-1 {acc}")
        if best is None or acc > best[0]:
            best = (acc, reg, head)
    _, reg, head = best
    with torch.no_grad():
        te_logits = head(xte)
    record("text-init", te_logits)

    # 5. calibrate trained vs. zero-shot-only classes, then bake the offset into the bias
    gamma, gamma_curve = choose_seen_offset(protos, scale, xtr, ytr, xva, yva, reg, args.max_seen_drop)
    print(f"  seen-class offset gamma = {gamma}")
    for row in gamma_curve:
        print(f"    gamma {row['gamma']:.1f}: seen {row['seen']}  hidden {row['hidden']}  H {row['hmean']}")
    with torch.no_grad():
        head.bias[seen] -= gamma
        te_logits = head(xte)
    record("calibrated", te_logits)

    out_dir = REPORTS_DIR / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = te_logits.argmax(1)
    labels = sorted(set(yte.tolist()))
    cm = confusion_matrix(yte.numpy(), pred.numpy(), labels=list(range(len(dishes))))
    leaked = int(cm[:, [i for i in range(len(dishes)) if i not in labels]].sum())
    leak_targets = {dishes[i].id: int(cm[:, i].sum()) for i in range(len(dishes)) if i not in labels and cm[:, i].sum()}
    others = [i for i in range(len(dishes)) if i not in labels]
    cm_seen = np.concatenate([cm[np.ix_(labels, labels)], cm[np.ix_(labels, others)].sum(1, keepdims=True)], axis=1)
    plots(cm_seen, [dishes[i].id for i in labels], out_dir, f"{args.backbone} calibrated head, CAFD test")
    off = cm_seen[:, :-1].copy(); np.fill_diagonal(off, 0)
    confusions = [
        {"true": dishes[labels[i]].id, "pred": dishes[labels[j]].id, "count": int(off[i, j]),
         "share_of_true": round(off[i, j] / cm_seen[i].sum(), 3)}
        for i, j in zip(*np.unravel_index(np.argsort(-off, axis=None)[:15], off.shape))
    ]
    per_class = {dishes[l].id: round(cm_seen[i, i] / max(cm_seen[i].sum(), 1) * 100, 1) for i, l in enumerate(labels)}

    metrics = {
        "backbone": args.backbone, "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte),
        "trained_classes": len(seen), "total_dishes": len(dishes),
        "chosen": {"knn_k": results_k, "logreg_C": C, "text_init_reg": reg, "seen_offset_gamma": gamma},
        "gamma_selection_on_hidden_classes": gamma_curve,
        "test": results,
        "test_predictions_into_zero_shot_only_classes": leaked,
        "zero_shot_classes_receiving_them": dict(sorted(leak_targets.items(), key=lambda kv: -kv[1])),
        "top_confusions": confusions, "per_class_accuracy": per_class,
    }
    if tg_test is not None:
        with torch.no_grad():
            metrics["telegram_holdout"] = {"n": len(tg_test[1]), **scores(head(tg_test[0]), tg_test[1])}
        print("telegram hold-out:", metrics["telegram_holdout"])
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    model_dir = MODELS_DIR / args.backbone
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state": head.state_dict(), "backbone": args.backbone, "dish_ids": [d.id for d in dishes],
                "trained_ids": [dishes[i].id for i in seen.tolist()]}, model_dir / "head.pt")
    print(f"saved {model_dir / 'head.pt'} and {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
