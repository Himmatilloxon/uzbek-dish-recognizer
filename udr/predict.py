"""Inference: image -> ranked dishes with nutrition and recipe info.

    python -m udr.predict path/to/photo.jpg [more.jpg ...]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from .common import DEFAULT_BACKBONE, MODELS_DIR, Dish, load_backbone, load_dishes, text_prototypes
from .train import Head

NOT_FOOD_PROMPTS = [
    "a photo of people", "a screenshot of text", "an advertisement poster with text", "a photo of a building",
    "a photo of a car", "a photo of an animal", "a document", "a selfie", "an empty table", "a landscape photo",
]
FOOD_PROMPTS = ["a photo of food", "a photo of a dish on a plate", "a photo of a meal", "a photo of a drink"]


class Recognizer:
    def __init__(self, backbone: str = DEFAULT_BACKBONE, head_path: Path | None = None):
        self.model, self.preprocess, tokenizer = load_backbone(backbone)
        ckpt = torch.load(head_path or MODELS_DIR / backbone / "head.pt", map_location="cpu")
        by_id = {d.id: d for d in load_dishes()}
        self.dishes: list[Dish] = [by_id[i] for i in ckpt["dish_ids"]]
        self.trained = set(ckpt["trained_ids"])
        self.head = Head(torch.zeros_like(ckpt["state"]["weight"]), 1.0)
        self.head.load_state_dict(ckpt["state"])
        self.head.eval()
        self.text_protos = text_prototypes(self.model, tokenizer, self.dishes)  # untrained zero-shot classifier
        with torch.no_grad():
            enc =lambda p: torch.nn.functional.normalize(self.model.encode_text(tokenizer(p)), dim=-1)
            self.gate = torch.cat([enc(FOOD_PROMPTS), enc(NOT_FOOD_PROMPTS)]).float()

    @torch.no_grad()
    def embed(self, images: list[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.preprocess(im.convert("RGB")) for im in images])
        return torch.nn.functional.normalize(self.model.encode_image(batch), dim=-1).float()

    @torch.no_grad()
    def food_probability(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-shot 'is this a food photo' gate, used to filter Telegram posts and warn in the app."""
        p = (100 * x @ self.gate.T).softmax(-1)
        return p[:, : len(FOOD_PROMPTS)].sum(-1)

    @torch.no_grad()
    def predict(self, image: Image.Image, k: int = 5, restrict_to: list[str] | None = None) -> dict:
        x = self.embed([image])
        logits = self.head(x)[0]
        if restrict_to:  # e.g. only the dishes named in a Telegram caption
            mask = torch.tensor([d.id not in restrict_to for d in self.dishes])
            logits = logits.masked_fill(mask, -1e9)
        probs = logits.softmax(-1)
        top = probs.topk(min(k, len(self.dishes)))
        return {
            "food_probability": self.food_probability(x).item(),
            "top": [(self.dishes[i], p) for p, i in zip(top.values.tolist(), top.indices.tolist())],
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    args = ap.parse_args()
    rec = Recognizer(args.backbone)
    for path in args.images:
        out = rec.predict(Image.open(path))
        print(f"\n{path}  (food probability {out['food_probability']:.2f})")
        for dish, p in out["top"]:
            tag = "" if dish.id in rec.trained else "  [zero-shot]"
            print(f"  {p * 100:5.1f}%  {dish.uz} / {dish.en}  ~{dish.kcal} kcal/100 g{tag}")


if __name__ == "__main__":
    main()
