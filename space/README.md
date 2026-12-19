---
title: Uzbek Dish Recognizer
emoji: 🍲
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
short_description: Photo of an Uzbek dish -> name, calories, ingredients
---

Upload a photo of an Uzbek or Central Asian dish and get its name (Uzbek / Russian / English), typical
calories, main ingredients and how it is made. 73 dishes; CLIP ViT-B/16 fine-tuned on our data (83 % top-1 / 98 % top-5 on our hand-checked Telegram photos).

The model runs in your browser (onnxruntime-web, 190 MB download the first time, then cached):
photos never leave your device.

- Model: https://huggingface.co/uzbek-dish-recognizer/uzbek-dish-clip
- Dataset: https://huggingface.co/datasets/uzbek-dish-recognizer/uzbek-dish-data
