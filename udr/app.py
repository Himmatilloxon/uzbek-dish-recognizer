"""Gradio demo.

    python -m udr.app            # opens http://127.0.0.1:7860
"""
from __future__ import annotations

import argparse

import gradio as gr

from .common import DEFAULT_BACKBONE
from .predict import Recognizer


def build(rec: Recognizer) -> gr.Blocks:
    def run(image):
        if image is None:
            return {}, "Upload a photo of a dish."
        out = rec.predict(image, k=5)
        dish, p = out["top"][0]
        notes = []
        if out["verdict"] == "not_food":
            notes.append("**This photo may not show food**, so the result below is unreliable.")
        elif out["verdict"] == "unsure":
            notes.append("**Low confidence.** The dish may be outside the model's classes, or the plate holds several dishes.")
        if dish.id not in rec.trained:
            notes.append("_This dish has no training photos yet; it was matched from its text description only (zero-shot)._")
        md = f"""## {dish.uz}
**{dish.ru} · {dish.en}** · confidence {p * 100:.0f}%

{' '.join(notes)}

| | |
|---|---|
| Energy | about **{dish.kcal} kcal per 100 g** |
| Typical portion | about {dish.serving_g} g, roughly **{dish.kcal_serving} kcal** |
| Main ingredients | {', '.join(dish.ingredients)} |

**How it is made:** {dish.how}

<sub>Calorie values are typical reference figures for a standard recipe, not a measurement of this plate.</sub>"""
        return {f"{d.uz} ({d.en})": prob for d, prob in out["top"]}, md

    with gr.Blocks(title="Uzbek Dish Recognizer") as demo:
        gr.Markdown("# Uzbek Dish Recognizer\nUpload a photo of a dish to get its name, approximate calories and how it is made.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Dish photo", height=380)
                button = gr.Button("Recognize", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=5, label="Top 5")
                info = gr.Markdown()
        button.click(run, image, [label, info])
        image.upload(run, image, [label, info])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--frozen", action="store_true", help="use the frozen-backbone head even if a fine-tuned model exists")
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    args = ap.parse_args()
    build(Recognizer(args.backbone, finetuned=False if args.frozen else None)).launch(share=args.share)


if __name__ == "__main__":
    main()
