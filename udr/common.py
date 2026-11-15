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
DEFAULT_BACKBONE = "clip-b32"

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
    how: str
    keywords: tuple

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
