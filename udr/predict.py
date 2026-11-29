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


def finetuned_path(backbone: str) -> Path:
    return MODELS_DIR / f"{backbone}-ft" / "finetuned.pt"


class Recognizer:
    """finetuned=None uses models/<backbone>-ft/finetuned.pt (udr.finetune) when it exists, otherwise the
    frozen-backbone head models/<backbone>/head.pt (udr.train). head_path forces a frozen-backbone head."""

    def __init__(self, backbone: str = DEFAULT_BACKBONE, head_path: Path | None = None, finetuned: bool | None = None):
        self.model, self.preprocess, tokenizer = load_backbone(backbone)
        if finetuned is None:
            finetuned = head_path is None and finetuned_path(backbone).exists()
        by_id = {d.id: d for d in load_dishes()}
        if finetuned:
            ckpt = torch.load(finetuned_path(backbone), map_location="cpu")
            self.model.visual.load_state_dict(ckpt["visual"])
            state = ckpt["head"]
            trained = ckpt.get("trained_ids", ckpt["dish_ids"])
        else:
            ckpt = torch.load(head_path or MODELS_DIR / backbone / "head.pt", map_location="cpu")
            state, trained = ckpt["state"], ckpt["trained_ids"]
        self.kind = "finetuned" if finetuned else "frozen"
        self.dishes: list[Dish] = [by_id[i] for i in ckpt["dish_ids"]]
        self.trained = set(trained)
        self.head = Head(torch.zeros_like(state["weight"]), 1.0)
        self.head.load_state_dict(state)
        self.head.eval()
        self.text_protos = text_prototypes(self.model, tokenizer, self.dishes)  # untrained zero-shot classifier
        if finetuned:
            # Fine-tuning pushes the rows of dishes without photos down, so they are never predicted
            # (0 of 18 web photos, top-5 included). Score those dishes by their text description instead,
            # as the frozen pipeline does; the fine-tuned image tower stays aligned with the text tower.
            untrained = torch.tensor([d.id not in self.trained for d in self.dishes])
            with torch.no_grad():
                self.head.weight[untrained] = self.text_protos[untrained]
                self.head.bias[untrained] = self.head.bias[~untrained].mean()
        with torch.no_grad():
            enc =lambda p: torch.nn.functional.normalize(self.model.encode_text(tokenizer(p)), dim=-1)
            self.gate = torch.cat([enc(FOOD_PROMPTS), enc(NOT_FOOD_PROMPTS)]).float()
        # only the image tower runs per photo; it uses the GPU when there is one, the rest stays on CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    @torch.no_grad()
    def embed(self, images: list[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.device)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            x = self.model.encode_image(batch)
        return torch.nn.functional.normalize(x.float(), dim=-1).cpu()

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
    ap.add_argument("--frozen", action="store_true", help="use the frozen-backbone head even if a fine-tuned model exists")
    args = ap.parse_args()
    rec = Recognizer(args.backbone, finetuned=False if args.frozen else None)
    print(f"model: {rec.kind}")
    for path in args.images:
        out = rec.predict(Image.open(path))
        print(f"\n{path}  (food probability {out['food_probability']:.2f})")
        for dish, p in out["top"]:
            tag = "" if dish.id in rec.trained else "  [zero-shot]"
            print(f"  {p * 100:5.1f}%  {dish.uz} / {dish.en}  ~{dish.kcal} kcal/100 g{tag}")


if __name__ == "__main__":
    main()
