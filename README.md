# Uzbek Dish Recognizer

Takes a photo of a dish and returns its name (Uzbek / Russian / English), approximate calories,
main ingredients and a one-line description of how it is made.

It recognises 73 dishes: 42 are trained on the open Central Asian Food Dataset, and 31 more
(dimlama, mastava, qozon kabob, catering-menu dishes such as gulyash or kotlet) are matched from
their text description until real photos are collected from Telegram.

Full method and results: [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md).

## Setup (Windows, CPU is enough)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

All commands are run from the project folder with `.venv\Scripts\python`.

| Step | Command | Time on a 4-core laptop |
|---|---|---|
| 1. Download the dataset (1 GB) | `python -m udr.download_data` | 3 min |
| 2. Embed all images with the frozen backbone | `python -m udr.features` | 35 min, once |
| 3. Train and evaluate the classifiers | `python -m udr.train` | 1 min |
| 4. Recognise a photo | `python -m udr.predict photo.jpg` | 2 s |
| 5. Web demo | `python -m udr.app` then open http://127.0.0.1:7860 | |

Measured results: 87.8% top-1 / 98.2% top-5 on the 42 trained dishes (CAFD test set), and
68.0% top-1 / 99.0% top-5 on 97 web photos of 18 dishes that have no training photos.

Extra evaluation commands:

- `python -m udr.experiments` writes the accuracy-versus-photos-per-class curve and a t-SNE map.
- `python -m udr.eval_folder <folder>` scores any folder laid out as `<folder>/<dish id>/*.jpg`,
  for example your own phone photos.

If the embedding step runs out of memory, add `--workers 1`.

Step 3 writes `models/<backbone>/head.pt`, `reports/<backbone>/metrics.json` and two plots.
Add `--backbone clip-b16` to steps 2 to 5 to use the larger backbone.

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
4. Retrain with the new photos:
   ```powershell
   python -m udr.features --telegram
   python -m udr.train
   ```

To add a new dish, add an entry to `udr/dishes.json` (names, an English description for the
`prompt`, calories, caption `keywords`). It works zero-shot immediately and becomes a trained
class once `data/telegram/labeled/<id>/` contains at least 50 photos (`--min-class-images` in
`udr.train`); with fewer, the dish stays zero-shot because a handful of photos makes it worse.

## Training on a stronger machine (GPU)

The repository holds code only; `data/` and `models/` are not in git. To move the work:

1. On the laptop, pack the labelled Telegram photos (the raw channel photos are not needed):
   ```powershell
   tar -a -cf telegram_labeled.zip -C data/telegram labeled review.csv
   ```
   Copy `telegram_labeled.zip` to the other machine by any private route (USB, Drive, scp).
2. On the GPU machine:
   ```bash
   git clone <this repo> && cd uzbek-dish-recognizer
   pip install -r requirements.txt            # torch with CUDA is usually preinstalled
   python -m udr.download_data                # CAFD, 1 GB
   mkdir -p data/telegram && unzip telegram_labeled.zip -d data/telegram
   python -m udr.finetune --smoke --telegram  # 1 minute check that everything is in place
   python -m udr.finetune --epochs 8 --telegram
   ```
   Add `--backbone clip-b16` for the larger backbone. The result is saved to
   `models/<backbone>-ft/finetuned.pt`; CAFD test accuracy and the Telegram hold-out accuracy are
   printed at the end.

The frozen-backbone pipeline (`udr.features --telegram`, then `udr.train`) also runs there, and
much faster than on the laptop.

Not done yet: `udr.predict` and `udr.app` load only the frozen-backbone head (`head.pt`), not
`finetuned.pt`, and the Telegram labels are automatic and unreviewed.

## Layout

```
udr/dishes.json          dish catalogue: names, prompt, kcal, ingredients, recipe line, keywords
udr/common.py            paths, backbone loading, text prototypes
udr/download_data.py     dataset download
udr/features.py          image -> embedding cache
udr/train.py             zero-shot, kNN, logistic regression, text-initialised head; metrics, plots
udr/predict.py           Recognizer class and command-line prediction
udr/app.py               Gradio demo
udr/telegram_collect.py  download photos and captions from Telegram channels
udr/telegram_import.py   Telegram Desktop HTML export -> same layout as telegram_collect
udr/telegram_label.py    captions + model -> weakly-labelled dataset
udr/finetune.py          end-to-end fine-tuning on a GPU
```

## Data licence

The Central Asian Food Dataset is CC BY-NC 4.0 (non-commercial, attribution required):
Karabay, Bolatov, Varol, Chan. *A Central Asian Food Dataset for Personalized Dietary
Interventions.* Nutrients 15(7), 1728, 2023. Photos collected from Telegram belong to the channel
owners; keep them for coursework and do not redistribute them.
