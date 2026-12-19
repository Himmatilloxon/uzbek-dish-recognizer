"""Inference: image -> ranked dishes with nutrition and recipe info.

    python -m udr.predict path/to/photo.jpg [more.jpg ...]
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from PIL import Image

from .common import released_backbone, DEFAULT_BACKBONE, MODELS_DIR, Dish, load_backbone, load_dishes, text_prototypes
from .train import Head

NOT_FOOD_PROMPTS = [
    "a photo of people", "a screenshot of text", "an advertisement poster with text", "a photo of a building",
    "a photo of a car", "a photo of an animal", "a document", "a selfie", "an empty table", "a landscape photo",
]
FOOD_PROMPTS = ["a photo of food", "a photo of a dish on a plate", "a photo of a meal", "a photo of a drink"]


# used when models/<...>/calibration.json is missing (udr.calibrate has not been run)
DEFAULT_THRESHOLD = 0.4
FOOD_THRESHOLD = 0.5


def finetuned_path(backbone: str) -> Path:
    return MODELS_DIR / f"{backbone}-ft" / "finetuned.pt"


def calibration_path(backbone: str, kind: str) -> Path:
    return MODELS_DIR / (f"{backbone}-ft" if kind == "finetuned" else backbone) / "calibration.json"


class Recognizer:
    """finetuned=None uses models/<backbone>-ft/finetuned.pt (udr.finetune) when it exists, otherwise the
    frozen-backbone head models/<backbone>/head.pt (udr.train). head_path forces a frozen-backbone head.
    calibrated=True applies the temperature and "unsure" threshold from calibration.json (udr.calibrate)."""

    def __init__(self, backbone: str | None = None, head_path: Path | None = None, finetuned: bool | None = None,
                 calibrated: bool = True):
        backbone = backbone or released_backbone()
        self.backbone = backbone
        self.model, self.preprocess, tokenizer = load_backbone(backbone)
        if finetuned is None:
            finetuned = head_path is None and finetuned_path(backbone).exists()
        by_id = {d.id: d for d in load_dishes()}
        # The food gate compares a photo with generic prompts ("a photo of food"). Fine-tuning moves the image
        # tower away from them: with the fine-tuned tower, 55 % of CAFD val food photos scored below 0.5,
        # against 3.5 % with the pretrained one. So the gate keeps its own copy of the pretrained tower.
        self.gate_visual = None
        if finetuned:
            self.gate_visual = copy.deepcopy(self.model.visual).eval()
            ckpt = torch.load(finetuned_path(backbone), map_location="cpu")
            self.model.visual.load_state_dict(ckpt["visual"])
            state = ckpt["head"]
            trained = ckpt.get("trained_ids", ckpt["dish_ids"])
        else:
            ckpt = torch.load(head_path or MODELS_DIR / backbone / "head.pt", map_location="cpu")
            state, trained = ckpt["state"], ckpt["trained_ids"]
        self.kind = "finetuned" if finetuned else "frozen"
        self.temperature, self.threshold, self.calibration = 1.0, DEFAULT_THRESHOLD, None
        cal = calibration_path(backbone, self.kind)
        if calibrated and head_path is None and cal.exists():
            self.calibration = json.loads(cal.read_text(encoding="utf-8"))
            self.temperature, self.threshold = self.calibration["temperature"], self.calibration["threshold"]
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
        if self.gate_visual is not None:
            self.gate_visual.to(self.device)

    @torch.no_grad()
    def embed(self, images: list[Image.Image], gate: bool = False) -> torch.Tensor:
        """Image embeddings for the head; gate=True gives the ones food_probability expects."""
        batch = torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.device)
        tower = self.gate_visual if gate and self.gate_visual is not None else self.model.visual
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            x = tower(batch)
        return torch.nn.functional.normalize(x.float(), dim=-1).cpu()

    @torch.no_grad()
    def food_probability(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-shot 'is this a food photo' gate, used to filter Telegram posts and warn in the app.
        x must come from embed(..., gate=True); with the frozen model both embeddings are the same."""
        p = (100 * x @ self.gate.T).softmax(-1)
        return p[:, : len(FOOD_PROMPTS)].sum(-1)

    @torch.no_grad()
    def predict(self, image: Image.Image, k: int = 5, restrict_to: list[str] | None = None) -> dict:
        x = self.embed([image])
        logits = self.head(x)[0]
        if restrict_to:  # e.g. only the dishes named in a Telegram caption
            mask = torch.tensor([d.id not in restrict_to for d in self.dishes])
            logits = logits.masked_fill(mask, -1e9)
        probs = (logits / self.temperature).softmax(-1)
        top = probs.topk(min(k, len(self.dishes)))
        food = self.food_probability(self.embed([image], gate=True)).item()
        best = top.values[0].item()
        # "not_food": probably not a dish at all; "unsure": below the calibrated threshold, where dishes
        # outside the catalogue and plates with several dishes end up; "ok": answer with the top dish
        verdict = "not_food" if food < FOOD_THRESHOLD else "unsure" if best < self.threshold else "ok"
        return {
            "food_probability": food,
            "verdict": verdict,
            "top": [(self.dishes[i], p) for p, i in zip(top.values.tolist(), top.indices.tolist())],
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--backbone", default=released_backbone())
    ap.add_argument("--frozen", action="store_true", help="use the frozen-backbone head even if a fine-tuned model exists")
    args = ap.parse_args()
    rec = Recognizer(args.backbone, finetuned=False if args.frozen else None)
    cal = f"calibrated, T={rec.temperature:.2f}, threshold {rec.threshold:.2f}" if rec.calibration else "not calibrated"
    print(f"model: {rec.kind} ({cal})")
    for path in args.images:
        out = rec.predict(Image.open(path))
        print(f"\n{path}  (food probability {out['food_probability']:.2f}, verdict: {out['verdict']})")
        for dish, p in out["top"]:
            tag = "" if dish.id in rec.trained else "  [zero-shot]"
            print(f"  {p * 100:5.1f}%  {dish.uz} / {dish.en}  ~{dish.kcal} kcal/100 g{tag}")


if __name__ == "__main__":
    main()
