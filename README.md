# Uzbek Dish Recognizer

Takes a photo of a dish and returns its name (Uzbek / Russian / English), approximate calories,
main ingredients and a one-line description of how it is made.

It recognises 73 dishes. The released model (CLIP ViT-B/16 fine-tuned on a Kaggle GPU, 2026-12-19,
on the Hugging Face model repo `uzbek-dish-recognizer/uzbek-dish-clip`) is trained on photos of 71 of them: the 42 classes of the open Central Asian Food
Dataset, plus Uzbek and catering-menu dishes (dimlama, mastava, qozon kabob, gulyash, kotlet and
others) from open datasets, YouTube cooking videos and hand-checked Telegram channel photos. The
other two, tuxum barak (48 photos, under the 50-photo minimum) and perashki, are matched from their
text description only (zero-shot).

**Try it online:** https://huggingface.co/spaces/uzbek-dish-recognizer/uzbek-dish-recognizer (the model
runs in your browser; the first visit downloads it, about 190 MB). Model:
https://huggingface.co/uzbek-dish-recognizer/uzbek-dish-clip. Dataset:
https://huggingface.co/datasets/uzbek-dish-recognizer/uzbek-dish-data.

Four-page course report (research-paper style): [docs/paper/paper.pdf](docs/paper/paper.pdf).
All experimental results, with the file behind each number: [RESULTS.md](RESULTS.md).
Full method and results: [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md).
Data sources, licences and the shareable part of the dataset: [docs/DATA.md](docs/DATA.md).

## Setup (CPU is enough)

Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS / Linux (Python 3.11 or 3.12; on Linux add the same `--index-url` for CPU-only torch):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch torchvision
.venv/bin/python -m pip install -r requirements.txt
```

Inference runs on an NVIDIA GPU when there is one and on the CPU otherwise, Apple Silicon included.

## Quick start with the released model

To try the web demo or the bot without downloading the dataset or training anything, download the
model files from the Hugging Face model repo (public, no login needed):

```bash
hf download uzbek-dish-recognizer/uzbek-dish-clip --include "clip-b16*" --local-dir models
.venv/bin/python -m udr.app        # http://127.0.0.1:7860
```

The app, the bot and `udr.predict` use the best fine-tuned model found in `models/` (B/16, else B/32;
`--backbone` overrides). The older B/32 model is in the same repo (`--include "clip-b32*"`) and in the
GitHub release `model-2026-11-29`.

The first start also downloads the pretrained CLIP weights (about 600 MB) from Hugging Face. To try the
page on a phone (camera upload included), start it with `--host 0.0.0.0` and open
`http://<laptop IP>:7860` on a phone in the same Wi-Fi network.

## Online version (static, in-browser)

`python scripts/export_onnx.py --check data/extra_eval` exports both image towers, the head, the
calibration and the food gate to one ONNX file with 8-bit weight-only MatMul quantization
(models/onnx/udr.onnx, 190 MB; same 85.6 % top-1 on the 97 web photos as PyTorch; dynamic int8, which
also quantizes activations, dropped B/16 to 58 %). `python scripts/build_static.py` builds the page into build/static/ in
"browser" mode (onnxruntime-web, no server); `--local-model` for a local test with
`python -m http.server -d build/static`, `--deploy` to publish to the Space and the model repo. Free
Hugging Face Docker Spaces and Render's free plan (512 MB) cannot run the PyTorch server, which needs
about 1.5 GB of RAM.

## Run

All commands are run from the project folder with `.venv\Scripts\python` (`.venv/bin/python` on
macOS / Linux). Steps 1 to 3 rebuild the frozen-backbone model on a CPU; the released fine-tuned model
comes from the GPU notebook (see "Training on a GPU").

| Step | Command | Time on a 4-core laptop |
|---|---|---|
| 1. Download the dataset (1 GB) | `python -m udr.download_data` | 3 min |
| 2. Embed all images with the frozen backbone | `python -m udr.features` | 35 min, once |
| 3. Train and evaluate the classifiers | `python -m udr.train` | 1 min |
| 4. Recognise a photo | `python -m udr.predict photo.jpg` | 2 s |
| 5. Web app | `python -m udr.app` then open http://127.0.0.1:7860 | |

Measured results of the released fine-tuned model (B/16): 93.2 % top-1 on the CAFD test set, 82.9 % top-1 /
98.0 % top-5 on 152 hand-checked Telegram photos and 85.6 % top-1 / 100 % top-5 on 97 web photos of 18
dishes that CAFD does not cover (B/32: 92.3, 75.7 / 92.1 and 79.4 / 95.9). The frozen-backbone model from steps 1 to 3 reaches 87.4 % on the CAFD test set.
Both are compared in "Training on a GPU" below.

Extra evaluation commands:

- `python -m udr.experiments` writes the accuracy-versus-photos-per-class curve and a t-SNE map.
- `python -m udr.eval_folder <folder>` scores any folder laid out as `<folder>/<dish id>/*.jpg`,
  for example your own phone photos.

If the embedding step runs out of memory, add `--workers 1`.

Step 3 writes `models/<backbone>/head.pt`, `reports/<backbone>/metrics.json` and two plots.
Add `--backbone clip-b16` to steps 2 to 5 to use the larger backbone.

## "Unsure" answers and calibration

The model's softmax scores do not match its real accuracy, and without a check it maps every photo to some known
dish. `udr.calibrate` fits a temperature on photos the model was not trained on (CAFD val, plus any
`--folder <root>/<dish id>/*.jpg`) and picks the lowest confidence threshold at which accepted answers
are at least 95 % correct (`--target-accuracy`), but not below 0.8 (`--min-threshold`):

```powershell
python -m udr.calibrate                                # writes models/<model>/calibration.json

# also: share of non-catalogue dishes rejected, on 402 Food-101 photos (17 MB)
python scripts/fetch_unknown_food.py data/unknown_food
python -m udr.calibrate --unknown data/unknown_food
```

`udr.predict`, the web demo and the bot load the file automatically. Each answer gets a verdict:
`ok`, `unsure` (below the threshold: a dish outside the catalogue, several dishes, a bad photo) or
`not_food`. Without the file the old fixed threshold of 0.4 is used. Run it again after every retrain.

**Known weakness: dishes outside the catalogue.** The model still names many of them with confidence
(fried rice as plov, pad thai as fried lagman). Measured with the fine-tuned `clip-b32` on 402 Food-101
photos from 67 classes that are not in the catalogue, and on CAFD val for known dishes, food check included:

| threshold | unknown dishes wrongly answered | known dishes answered | accuracy when answered |
|---|---|---|---|
| 0.62 (95 % accuracy on known dishes) | 47 % | 92 % | 95.2 % |
| **0.80 (default)** | 30 % | 87 % | 96.8 % |
| 0.90 | 21 % | 82 % | 97.8 % |
| 0.95 | 13 % | 76 % | 98.7 % |

The 0.80 was chosen on these same photos, and Food-101 is mostly Western and East Asian food, so expect
other numbers on real bot traffic.

## Telegram bot

1. Create a bot with [@BotFather](https://t.me/BotFather) and copy its token.
2. Run it on the machine that has `models/`:
   ```powershell
   $env:TG_BOT_TOKEN = "123456:ABC..."
   python -m udr.bot
   ```
   On macOS / Linux: `TG_BOT_TOKEN=123456:ABC... .venv/bin/python -m udr.bot`. Only one running
   process can use a token: a second one fails with a "terminated by other getUpdates request" conflict.
Users send a photo and get the dish card (Uzbek, Russian and English name, calories, ingredients).
"Unsure" answers ask the user to pick from the top 5. Each card has ✅ / ❌ buttons. A confirmed or
corrected photo is saved to `data/bot_feedback/photos/<dish id>/` (`_unknown/` when the dish is not
in the catalogue, `_not_food/` when the photo shows no food) and logged in `data/bot_feedback/feedback.csv`. User ids are stored only as a salted
hash (`UDR_BOT_SALT`), and photos without feedback are not stored. Score the collected photos with
`python -m udr.eval_folder data/bot_feedback/photos`, or check them and copy them into `data/extra/`
before the next retrain.

## Adding photos from Telegram channels

1. List the channels in `channels.txt`, one per line (`@username` or a t.me link).
2. Collect posts. No login is needed for public channels:
   ```powershell
   python -m udr.telegram_collect public --max-posts 2000
   ```
   For private channels you are a member of, use your own account instead. Create an
   `api_id` / `api_hash` at https://my.telegram.org, then:
   ```powershell
   $env:TG_API_ID = "123456"; $env:TG_API_HASH = "..."
   python -m udr.telegram_collect account --max-posts 2000
   ```
   Or, without any API key, export the channel from Telegram Desktop ("..." -> "Export chat
   history", tick Photos, format HTML), put the exported folder into `data/telegram/` and run:
   ```powershell
   python -m udr.telegram_import
   ```
3. Label them automatically from the captions: `python -m udr.telegram_label`.
   Check `data/telegram/review.csv` and the folders in `data/telegram/labeled/`; move or delete
   anything that is wrong.
4. Check the labels by eye. Automatic labels from lunch-channel captions are mostly wrong (61 % of
   the training photos and 52 % of the test photos were wrong or showed no single dish), so both
   the fixed test set and the training photos are reviewed on numbered contact sheets:
   ```powershell
   python -m udr.telegram_review split                        # fixed test set -> data/telegram/holdout.csv
   python -m udr.telegram_review --set train init             # the rest -> data/telegram/train_checked.csv
   python -m udr.telegram_review --set train sheets           # data/telegram/review_sheets_train/*.jpg
   python -m udr.telegram_review --set train mark 0-29 4=dolma 7=drop
   python -m udr.telegram_review --set train status
   ```
   Checked labels replace the automatic ones; `drop` rows are left out.
5. Retrain with the new photos:
   ```powershell
   python -m udr.features --telegram
   python -m udr.train
   ```

## Photos for dishes that Telegram does not cover

`data/extra/<dish id>/*.jpg` holds hand-checked photos from other sources; `python -m udr.features
--extra` embeds them and `udr.train` / `udr.finetune --extra` train on them. Collected so far for
dimlama, mastava, moshxorda, moshkichiri, tandir-kabob, tuxum-barak, shivit-oshi, ganfan, halim and
sumalak (609 photos, 48-84 per dish, see `shared_data/dataset_summary.csv`):

- `scripts/collect_video_frames.py`: frames of the finished dish from YouTube cooking videos
  (yt-dlp + OpenCV, CLIP pre-filter, then checked by eye), at most 8 frames per video.
  Manifest `data/extra/sources_yt.csv`.
- `scripts/collect_web.py`: Openverse and Wikimedia Commons photos with open licences
  (`data/extra/sources_web.csv` lists licence and author). Few exist for these dishes.
- `scripts/crop_telegram_posters.py`: dish crops from Telegram menu posters (private).

All three drop near-copies of the `data/extra_eval` test photos.

To add a new dish, add an entry to `udr/dishes.json` (names, an English description for the
`prompt`, calories, caption `keywords`, and how it is made in English `how` and Uzbek `how_uz`, the
line the bot shows). It works zero-shot immediately and becomes a trained
class once `data/telegram/labeled/<id>/` contains at least 50 photos (`--min-class-images` in
`udr.train`); with fewer, the dish stays zero-shot because a handful of photos makes it worse.

## Training on a GPU (Google Colab or Kaggle)

`notebooks/udr_train.ipynb` does everything inside the GPU session; no dataset has to be stored on
the laptop. It embeds the `udr/` code (regenerate with `python scripts/make_notebook.py` after code
changes), downloads CAFD, builds the extra training photos (`udr.extra_data`: CAFSD crops and
TurkishFoods-25 dolma), shrinks all photos to 512 px (`udr.shrink_images`), runs the frozen baseline
and then `udr.finetune --telegram --extra`.

1. Colab: File -> Upload notebook, Runtime -> T4 GPU, connect. Kaggle: needs a phone-verified account
   for GPU and internet; attach the Telegram zip as a private dataset.
2. Upload `telegram_labeled.zip` (the `labeled/` folder plus `holdout.csv`, `train_checked.csv`,
   `review.csv`) and optionally `extra_local.zip` (`data/extra/<dish id>/*.jpg`) to `/content` with
   the Files panel, and wait for the upload to finish.
3. Run all cells (about 1 h on a free T4: 12 min CAFSD download, 30 min for 8 epochs).
4. Download `udr_out.zip` (model + metrics, 330 MB) and unpack it in the project folder.

`udr.predict`, `udr.app` and `udr.eval_folder` use `models/<backbone>-ft/finetuned.pt` when it exists
(`--frozen` forces the frozen-backbone head). Dishes without training photos are scored by their text
description, because fine-tuning pushes their classifier rows below every trained dish.

Result of the first run (clip-b32, 8 epochs, 26,718 training photos, 61 trained dishes):

| | frozen backbone | fine-tuned + extra data |
|---|---|---|
| CAFD test top-1 | 88.4 % | 92.4 % |
| CAFD test top-1, all 73 dishes competing (`udr.predict`) | 87.2 % | 92.1 % |
| Telegram hold-out top-1 (grouped split) | 64.4 % | 64.3 % |
| Extra-data hold-out top-1 (3,046 photos) | | 91.5 % |
| 97 web photos, top-1 / top-5 | 73.2 / 99.0 % | 75.3 / 95.9 % |

Third run (2026-11-29), after the hand check of all Telegram labels and 609 new photos for ten rare
dishes (clip-b32, 8 epochs, 71 trained dishes), scored on the 152 hand-checked Telegram test photos:

| | frozen backbone | fine-tuned (Nov 29, noisy labels) | fine-tuned (hand-checked + new photos) |
|---|---|---|---|
| Telegram checked test, top-1 / top-5 | 60.5 / 89.5 % | 57.9 / 87.5 % | 75.7 / 92.1 % |
| CAFD test top-1 | 87.4 % | 92.1 % | 92.3 % |
| 97 web photos, top-1 | 80.4 % | | 79.4 % |

Fourth run (2026-12-19): the same data and recipe with the larger CLIP ViT-B/16 backbone, 10 epochs,
on Kaggle (T4 x2, 87 min; the notebook now downloads the Telegram and rare-dish photos from the Hugging
Face dataset). Same test photos:

| | B/32 (third run) | **B/16 (released)** |
|---|---|---|
| Telegram checked test (152), top-1 / top-5 | 75.7 / 92.1 % | **82.9 / 98.0 %** |
| CAFD test top-1 | 92.3 % | **93.2 %** |
| 97 web photos, top-1 / top-5 | 79.4 / 95.9 % | **85.6 / 100 %** |
| CAFD val answered at the 0.80 threshold / correct when answered | 87 / 96.8 % | 91 / 97.0 % |

Cheaper tricks were measured first on the B/32 model (`scripts/eval_ensemble.py`): averaging with a
mirrored copy of the photo and blending with the frozen-backbone head gained 0.4 points on CAFD and
5 on the web photos but lost 2.7 on the Telegram photos, so neither is used.

1,332 of the 18,506 extra photos were near-copies of CAFD val/test or Telegram hold-out photos and
were dropped before splitting. Data sources and licences: `reports/Food image datasets for Uzbek dishes.md`.

## Layout

```
udr/dishes.json          dish catalogue: names, prompt, kcal, ingredients, recipe line, keywords
udr/common.py            paths, backbone loading, text prototypes
udr/download_data.py     dataset download
udr/features.py          image -> embedding cache
udr/train.py             zero-shot, kNN, logistic regression, text-initialised head; metrics, plots
udr/predict.py           Recognizer class and command-line prediction
udr/app.py               web app server (FastAPI): serves udr/web/, /api/catalog and /api/predict
udr/web/                 the web page: plain HTML, CSS and JavaScript, English and Uzbek, no build step
udr/telegram_collect.py  download photos and captions from Telegram channels
udr/telegram_import.py   Telegram Desktop HTML export -> same layout as telegram_collect
udr/telegram_label.py    captions + model -> weakly-labelled dataset
udr/telegram_review.py   hand check of the Telegram test set and training photos on contact sheets
udr/telegram_audit.py    per-dish frozen vs fine-tuned accuracy on the checked test set
udr/finetune.py          end-to-end fine-tuning on a GPU (--telegram, --extra)
udr/extra_data.py        extra training photos from open datasets (CAFSD, TurkishFoods-25, Kaggle folders)
udr/shrink_images.py     shrink photos in place before GPU training
udr/calibrate.py         temperature and "unsure" threshold -> models/<model>/calibration.json
udr/eval_folder.py       score any <folder>/<dish id>/*.jpg folder
udr/experiments.py       accuracy versus photos per class, t-SNE map
udr/bot.py               Telegram bot with feedback buttons
notebooks/udr_train.ipynb  Colab / Kaggle training notebook (scripts/make_notebook.py writes it)
scripts/                 photo collection (YouTube frames, open-licence web photos, Telegram posters),
                         Food-101 photos for the unknown-dish check, notebook builder
shared_data/             the shareable part of the dataset (see docs/DATA.md)
reports/                 metrics, plots and calibration files of the trained models
docs/                    project report and data sources
tests/                   checks for the calibration and bot helpers (python -m pytest tests)
```

## Data licence

The Central Asian Food Dataset is CC BY-NC 4.0 (non-commercial, attribution required):
Karabay, Bolatov, Varol, Chan. *A Central Asian Food Dataset for Personalized Dietary
Interventions.* Nutrients 15(7), 1728, 2023. Photos collected from Telegram belong to the channel
owners; keep them for coursework and do not redistribute them.
