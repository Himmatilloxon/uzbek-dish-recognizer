"""Shared paths, dish catalogue and backbone loading."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CAFD_DIR = DATA / "raw" / "cafd"
TELEGRAM_DIR = DATA / "telegram"
FEATURES_DIR = DATA / "features"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# name -> (open_clip architecture, pretrained tag)
BACKBONES = {
    "clip-b32": ("ViT-B-32", "laion2b_s34b_b79k"),
    "clip-b16": ("ViT-B-16", "laion2b_s34b_b88k"),
    "siglip-b16": ("ViT-B-16-SigLIP", "webli"),
}
DEFAULT_BACKBONE = "clip-b32"  # training scripts; the app uses released_backbone()
RELEASED_BACKBONES = ("clip-b16", "clip-b32")  # best first: CLIP ViT-B/16 fine-tuned on Kaggle, 2026-12-19

PROMPT_TEMPLATES = [
    "a photo of {}, a type of food.",
    "a photo of {}, Uzbek cuisine.",
    "a close-up photo of {} on a table.",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class Dish:
    id: str
    src: str  # "cafd" = has training images, "zs" = zero-shot only so far
    uz: str
    ru: str
    en: str
    prompt: str
    kcal: int  # approximate kcal per 100 g
    serving_g: int  # typical portion in grams
    ingredients: tuple
    how: str  # one line, English (web demo)
    keywords: tuple
    how_uz: str = ""  # the same line in Uzbek (Telegram bot); empty means use `how`

    @property
    def kcal_serving(self) -> int:
        return round(self.kcal * self.serving_g / 100)


def load_dishes() -> list[Dish]:
    raw = json.loads((Path(__file__).parent / "dishes.json").read_text(encoding="utf-8"))
    dishes = [
        Dish(**{**d, "ingredients": tuple(d["ingredients"]), "keywords": tuple(d["keywords"])})
        for d in raw
    ]
    ids = [d.id for d in dishes]
    assert len(ids) == len(set(ids)), "duplicate dish ids in dishes.json"
    return dishes


def released_backbone() -> str:
    """The best backbone with a fine-tuned model in models/ (app, bot, predict, calibrate, export)."""
    for b in RELEASED_BACKBONES:
        if (MODELS_DIR / f"{b}-ft" / "finetuned.pt").exists():
            return b
    return DEFAULT_BACKBONE


def load_backbone(name: str = DEFAULT_BACKBONE):
    """Returns (model, image_preprocess, tokenizer). Model is frozen and in eval mode."""
    import open_clip

    arch, tag = BACKBONES[name]
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag)
    model.eval().requires_grad_(False)
    return model, preprocess, open_clip.get_tokenizer(arch)


@torch.no_grad()
def text_prototypes(model, tokenizer, dishes: list[Dish]) -> torch.Tensor:
    """One L2-normalised text embedding per dish, averaged over prompt templates."""
    protos = []
    for d in dishes:
        tokens = tokenizer([t.format(d.prompt) for t in PROMPT_TEMPLATES])
        emb = torch.nn.functional.normalize(model.encode_text(tokens), dim=-1).mean(0)
        protos.append(torch.nn.functional.normalize(emb, dim=-1))
    return torch.stack(protos).float()


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._"))


def telegram_post(rel_path: str) -> str:
    """'<dish>/<channel>_<post>_<n>.jpg' -> '<channel>_<post>': photos of one Telegram post."""
    return Path(str(rel_path).replace("\\", "/")).stem.rsplit("_", 1)[0]


def telegram_holdout(paths, y, x: torch.Tensor | None = None, held_fraction: float = 0.2,
                     dup_threshold: float = 0.9, seed: int = 0) -> torch.Tensor:
    """Boolean mask of the Telegram photos to hold out, split by group rather than by photo.

    A group is every photo of one post plus, when embeddings `x` are given, every photo whose
    cosine similarity to it exceeds `dup_threshold` (channels repost the same picture). A random
    per-photo split puts copies of one plate on both sides and inflates the held-out score.
    Per dish, whole groups are held out until about `held_fraction` of its photos are; the last
    group of a dish always stays in training.
    """
    import random
    from collections import Counter, defaultdict

    n = len(paths)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    first = {}
    for i, p in enumerate(paths):
        union(i, first.setdefault(telegram_post(p), i))
    if x is not None:
        x = torch.nn.functional.normalize(x.float(), dim=-1)
        for s in range(0, n, 1024):
            rows, cols = ((x[s:s + 1024] @ x.T) > dup_threshold).nonzero(as_tuple=True)
            for i, j in zip((rows + s).tolist(), cols.tolist()):
                union(i, j)

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    by_dish = defaultdict(list)
    for members in groups.values():
        by_dish[Counter(int(y[i]) for i in members).most_common(1)[0][0]].append(members)

    held = torch.zeros(n, dtype=torch.bool)
    rng = random.Random(seed)
    for dish in sorted(by_dish):
        dish_groups = sorted(by_dish[dish])
        rng.shuffle(dish_groups)
        target = held_fraction * sum(len(g) for g in dish_groups)
        taken = 0
        for g in dish_groups[:-1]:
            if taken >= target:
                break
            held[g] = True
            taken += len(g)
    return held


TELEGRAM_HOLDOUT = TELEGRAM_DIR / "holdout.csv"
TELEGRAM_TRAIN_CHECKED = TELEGRAM_DIR / "train_checked.csv"


def telegram_train_labels(paths, y, ids: dict) -> torch.Tensor:
    """Training labels for Telegram photos after the hand check in data/telegram/train_checked.csv
    (`udr.telegram_review --set train`): a checked dish id replaces the automatic label, 'drop'
    gives -1 (left out of training); unchecked rows keep the automatic label."""
    import csv

    y = torch.as_tensor(y).clone()
    if not TELEGRAM_TRAIN_CHECKED.exists():
        return y
    with TELEGRAM_TRAIN_CHECKED.open(encoding="utf-8") as f:
        rows = {r["file"]: r["checked"] for r in csv.DictReader(f) if r["checked"]}
    for i, p in enumerate(str(p).replace("\\", "/") for p in paths):
        if p in rows:
            y[i] = ids[rows[p]] if rows[p] in ids else -1
    return y


def telegram_split(paths, y, ids: dict, x: torch.Tensor | None = None):
    """Telegram photos -> (held-out mask, test labels).

    With data/telegram/holdout.csv (written by `udr.telegram_review split`) the held-out photos are
    exactly the ones listed there, so every model is tested on the same photos. Once some rows have
    a hand-checked label, only checked rows are scored, with the checked label; rows marked 'drop'
    and unchecked rows get -1 (not scored). Held-out photos never go into training either way.
    Without the file the split is computed with telegram_holdout() and the automatic labels.
    """
    import csv

    paths = [str(p).replace("\\", "/") for p in paths]
    y = torch.as_tensor(y)
    if not TELEGRAM_HOLDOUT.exists():
        held = telegram_holdout(paths, y, x)
        return held, y.clone()
    with TELEGRAM_HOLDOUT.open(encoding="utf-8") as f:
        rows = {r["file"]: r["checked"] for r in csv.DictReader(f)}
    held = torch.tensor([p in rows for p in paths])
    any_checked = any(rows.values())
    test_y = y.clone()
    for i, p in enumerate(paths):
        if p in rows and any_checked:
            c = rows[p]
            test_y[i] = ids[c] if c in ids else -1
    return held, test_y
