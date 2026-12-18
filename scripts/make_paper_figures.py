"""Figures for docs/paper/paper.html, from the saved metrics (no model needed).

    python scripts/make_paper_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "paper"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none"})


def results():
    sets = ["Telegram\n(152, ours)", "Web photos\n(97, ours)", "CAFD test\n(2,698)"]
    b32, b16 = [75.7, 79.4, 92.3], [82.9, 85.6, 93.2]
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    x = range(len(sets)); w = 0.36
    for off, vals, color, name in ((-w / 2 - 0.01, b32, BLUE, "B/32"), (w / 2 + 0.01, b16, ORANGE, "B/16")):
        bars = ax.bar([i + off for i in x], vals, w, color=color, label=name, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(list(x)); ax.set_xticklabels(sets)
    ax.set_ylim(60, 100); ax.set_ylabel("top-1 accuracy (%)")
    ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_results.svg"); plt.close(fig)


def curves():
    fig, ax = plt.subplots(figsize=(3.3, 1.8))
    for bb, color, name in (("clip-b32-ft", BLUE, "B/32"), ("clip-b16-ft", ORANGE, "B/16")):
        h = json.loads((ROOT / "reports" / bb / "metrics.json").read_text(encoding="utf-8"))["history"]
        xs = [e["epoch"] + 1 for e in h]; ys = [e["val_top1"] for e in h]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=3.5, zorder=3)
        ax.text(xs[-1] + 0.25, ys[-1], name, color=INK, va="center", fontsize=7)
    ax.set_xlabel("epoch"); ax.set_ylabel("CAFD val top-1 (%)")
    ax.set_xlim(0.5, 11.2); ax.set_xticks(range(1, 11))
    ax.yaxis.grid(True, color=GRID, zorder=0)
    fig.tight_layout(); fig.savefig(OUT / "fig_curves.svg"); plt.close(fig)


def fewshot():
    d = json.loads((ROOT / "reports" / "clip-b32" / "few_shot.json").read_text(encoding="utf-8"))
    shots = d["shots"]; lr = [m for m, _ in d["logreg"]]
    fig, ax = plt.subplots(figsize=(3.3, 1.8))
    ax.plot(shots, lr, color=BLUE, lw=2, marker="o", ms=3.5, zorder=3)
    ax.axhline(d["zero_shot"], color=INK2, lw=1, ls="--")
    ax.text(64, d["zero_shot"] - 4.5, f"zero-shot {d['zero_shot']:.1f}", fontsize=6.5, color=INK2, ha="right")
    for s, v in zip(shots, lr):
        if s in (1, 8, 32, 64):
            ax.text(s * (1.12 if s == 1 else 1), v + 2.2, f"{v:.0f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xscale("log", base=2); ax.set_xticks(shots); ax.set_xticklabels(shots)
    ax.set_xlabel("training photos per dish (log scale)"); ax.set_ylabel("CAFD test top-1 (%)")
    ax.set_ylim(40, 95); ax.yaxis.grid(True, color=GRID, zorder=0)
    fig.tight_layout(); fig.savefig(OUT / "fig_fewshot.svg"); plt.close(fig)


def per_dish_photos():
    import csv
    rows = list(csv.DictReader(open(ROOT / "shared_data" / "dataset_summary.csv", encoding="utf-8")))
    rows = [r for r in rows if r["dish"] not in ("total", "TOTAL", "all")]
    extra = json.loads((ROOT / "reports" / "clip-b16-ft" / "extra_sources.json").read_text(encoding="utf-8")) \
        if (ROOT / "reports" / "clip-b16-ft" / "extra_sources.json").exists() else {}
    cafsd = {**extra.get("cafsd", {}), **{k: v for k, v in extra.get("turkish", {}).items()}}
    n = lambda r, cols: sum(int(r[c] or 0) for c in cols)
    pub = {r["dish"]: n(r, ("cafd_train", "cafd_val", "cafd_test")) + cafsd.get(r["dish"], 0) for r in rows}
    ours = {r["dish"]: n(r, ("telegram_train_checked", "telegram_test_checked", "youtube_frames", "open_web_photos",
                            "telegram_poster_crops", "web_test_photos")) for r in rows}
    dishes = sorted(pub, key=lambda k: pub[k] + ours[k], reverse=True)
    fig, ax = plt.subplots(figsize=(7.0, 1.75))
    x = range(len(dishes))
    ax.bar(x, [pub[k] for k in dishes], 0.8, color=BLUE, label="public (CAFD, CAFSD crops, dolma)", zorder=2)
    ax.bar(x, [ours[k] for k in dishes], 0.8, bottom=[pub[k] for k in dishes], color=ORANGE,
           label="collected by us (Telegram, video frames, web)", zorder=2)
    ax.set_yscale("log"); ax.set_ylim(5, 3000); ax.set_ylabel("photos (log)")
    ax.set_xticks(list(x)); ax.set_xticklabels(dishes, rotation=90, fontsize=4.6)
    ax.set_xlim(-0.7, len(dishes) - 0.3)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=2)
    fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_dishes.svg"); plt.close(fig)
    return sum(1 for k in dishes if pub[k] == 0 and ours[k] > 0)


def telegram_per_dish():
    import csv
    from collections import Counter
    rows = [r for r in csv.DictReader(open(ROOT / "reports" / "clip-b16-ft" / "test_predictions.csv", encoding="utf-8"))
            if r["set"] == "telegram"]
    n, ok = Counter(r["true"] for r in rows), Counter(r["true"] for r in rows if r["true"] == r["pred"])
    dishes = sorted(n, key=lambda k: (ok[k] / n[k], n[k]))
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    y = range(len(dishes))
    ax.barh(y, [100 * ok[k] / n[k] for k in dishes], 0.72, color=ORANGE, zorder=2)
    for i, k in enumerate(dishes):
        ax.text(101, i, f"{ok[k]}/{n[k]}", va="center", fontsize=5.8, color=INK2)
    ax.set_yticks(list(y)); ax.set_yticklabels(dishes, fontsize=6)
    ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("top-1 accuracy (%), right / photos")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_telegram_dishes.svg"); plt.close(fig)


results(); curves(); fewshot(); telegram_per_dish()
print("dishes with only our photos:", per_dish_photos())
print("wrote", sorted(p.name for p in OUT.glob("fig_*.svg")))
