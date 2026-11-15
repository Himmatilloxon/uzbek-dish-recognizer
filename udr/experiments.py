"""Extra experiments for the report (CPU, a few minutes, uses cached embeddings).

    python -m udr.experiments

1. Data efficiency: test accuracy vs. number of training photos per class, comparing a randomly
   initialised logistic regression with the text-initialised head. Shows how many photos per dish
   need to be collected from Telegram before a new class is learned well.
2. t-SNE map of the test embeddings, coloured by class.

Writes reports/<backbone>/few_shot.json, few_shot.png and tsne.png.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE

from .common import BACKBONES, DEFAULT_BACKBONE, REPORTS_DIR, load_backbone, load_dishes, text_prototypes
from .train import closed, load_split, scores, train_head

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SHOTS = (1, 2, 4, 8, 16, 32, 64)
SEEDS = (0, 1, 2)


def subsample(y: torch.Tensor, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    keep = []
    for c in y.unique():
        idx = (y == c).nonzero().squeeze(1)
        keep.append(idx[torch.randperm(len(idx), generator=g)[:k]])
    return torch.cat(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=BACKBONES)
    args = ap.parse_args()
    out_dir = REPORTS_DIR / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    dishes = load_dishes()
    xtr, ytr = load_split(args.backbone, "train")
    xte, yte = load_split(args.backbone, "test")
    seen = ytr.unique()
    model, _, tokenizer = load_backbone(args.backbone)
    protos = text_prototypes(model, tokenizer, dishes)
    scale = min(model.logit_scale.exp().item(), 100.0)
    del model

    zero_shot = scores(closed(xte @ protos.T, seen), yte)["top1"]
    curve = {"shots": list(SHOTS), "zero_shot": zero_shot, "logreg": [], "text_init": []}
    for k in SHOTS:
        lr_acc, ti_acc = [], []
        for seed in SEEDS:
            idx = subsample(ytr, k, seed)
            clf = LogisticRegression(C=10, max_iter=2000).fit(xtr[idx].numpy(), ytr[idx].numpy())
            lr_acc.append(clf.score(xte.numpy(), yte.numpy()) * 100)
            head = train_head(protos, scale, xtr[idx], ytr[idx], seen, reg=1.0, epochs=60, bs=64, seed=seed)
            with torch.no_grad():
                ti_acc.append(scores(closed(head(xte), seen), yte)["top1"])
        curve["logreg"].append([round(float(np.mean(lr_acc)), 2), round(float(np.std(lr_acc)), 2)])
        curve["text_init"].append([round(float(np.mean(ti_acc)), 2), round(float(np.std(ti_acc)), 2)])
        print(f"{k:3d} shots: logreg {curve['logreg'][-1]}  text-init {curve['text_init'][-1]}", flush=True)
    (out_dir / "few_shot.json").write_text(json.dumps(curve, indent=1))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, label, color in (("text_init", "text-initialised head", "#c0392b"), ("logreg", "logistic regression (random init)", "#3b6ea5")):
        mean, std = np.array(curve[key]).T
        ax.errorbar(SHOTS, mean, yerr=std, marker="o", capsize=3, label=label, color=color)
    ax.axhline(zero_shot, ls="--", color="gray", label=f"zero-shot ({zero_shot:.1f}%)")
    ax.set_xscale("log", base=2); ax.set_xticks(SHOTS, [str(s) for s in SHOTS])
    ax.set_xlabel("training photos per class"); ax.set_ylabel("CAFD test top-1, %")
    ax.set_title(f"Data efficiency ({args.backbone}, mean ± std over {len(SEEDS)} samples)")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "few_shot.png", dpi=130); plt.close(fig)

    emb = TSNE(n_components=2, init="pca", perplexity=30, random_state=0).fit_transform(xte.numpy())
    fig, ax = plt.subplots(figsize=(11, 9))
    cmap = plt.get_cmap("tab20")
    for n, c in enumerate(yte.unique().tolist()):
        pts = emb[(yte == c).numpy()]
        ax.scatter(pts[:, 0], pts[:, 1], s=6, color=cmap(n % 20), marker="o^s"[n // 20])
        ax.text(*np.median(pts, 0), dishes[c].id, fontsize=7, ha="center",
                bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=0.5))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"t-SNE of frozen {args.backbone} embeddings, CAFD test set (labels at class medians)")
    fig.tight_layout(); fig.savefig(out_dir / "tsne.png", dpi=130); plt.close(fig)
    print(f"saved plots to {out_dir}")


if __name__ == "__main__":
    main()
