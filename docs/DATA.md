# Data used by the Uzbek Dish Recognizer

This page lists every source of photos behind the model (73 dishes, 71 trained on photos), what we can
share directly, and how to rebuild what we cannot share. Numbers are as of 2026-11-29.

**All our data in one place (since 2026-12-18):** the public Hugging Face dataset
https://huggingface.co/datasets/uzbek-dish-recognizer/uzbek-dish-data. It holds the hand-checked photos
ready to train (`train_ready/`, Parquet, 986 train / 249 test, browsable in the Dataset Viewer and
loadable with `load_dataset("uzbek-dish-recognizer/uzbek-dish-data")`) and the raw archive: the full
Telegram channel exports (Dec 2026), our Nov 2026 Telegram collection, YouTube frames, web photos and
CLIP features. Teammates with write access add new data under `youtube_team/`. The table below says
how each source was shared before this; the Telegram photos and YouTube frames remain the property of
their owners and are there for non-commercial research and teaching only.

## In short

| Part | Photos | Shared here as | Licence |
|---|---|---|---|
| Central Asian Food Dataset (CAFD), 42 dishes | 16,402 (10,969 train / 2,735 val / 2,698 test) | link; `python -m udr.download_data` | CC BY-NC 4.0 |
| CAFSD crops + TurkishFoods-25 dolma | ~19,100 (built in the Colab notebook) | link; `python -m udr.extra_data` | CC BY 4.0 / unclear |
| YouTube cooking-video frames, 10 rare dishes | 576 frames from 150 videos | video links + seconds ([`youtube_frames.csv`](../shared_data/youtube_frames.csv)) | the videos' authors |
| Open-licence web photos (Wikimedia Commons) | 19 | **the photos** ([`open_photos/`](../shared_data/open_photos/)) | CC0, public domain, CC BY, CC BY-SA |
| Telegram lunch-channel photos | 529 hand-checked (377 train + 152 test) | **labels only** ([`telegram_labels/`](../shared_data/telegram_labels/)) | the channel owners; ask for the channel list |
| Telegram menu-poster crops | 14 | not shared | the channel owners |
| Web test photos for dishes without CAFD photos | 97 | not shared (sources not recorded) | unknown |

Per-dish counts for every source: [`shared_data/dataset_summary.csv`](../shared_data/dataset_summary.csv).

## Sources and links

**Main datasets**
- **CAFD**, Central Asian Food Dataset (ISSAI): https://huggingface.co/datasets/issai/Central_Asian_Food_Dataset
  (also https://github.com/IS2AI/Central-Asian-Food-Dataset). 42 classes. CC BY-NC 4.0 on Hugging Face,
  MIT on GitHub; we treat it as non-commercial. Cite: Karabay, Bolatov, Varol, Chan. *A Central Asian
  Food Dataset for Personalized Dietary Interventions.* Nutrients 15(7), 1728, 2023.
- **CAFSD**, Central Asian Food Scenes Dataset (ISSAI): https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset
  (also https://github.com/IS2AI/Central_Asian_Food_Scenes_Dataset). 21,306 scene photos with 239 box
  classes; we crop the boxes of dishes we know. CC BY 4.0, but about 75 % of its images are web-scraped.
- **TurkishFoods-25**: https://huggingface.co/datasets/yunusserhat/TurkishFoods-25. Only the
  `biber_dolmasi` and `yaprak_sarma` classes are used, as dolma. Licence unclear.

**Rare dishes** (dimlama, mastava, moshxorda, moshkichiri, tandir-kabob, tuxum-barak, shivit-oshi,
ganfan, halim, sumalak). No labelled dataset anywhere covers them, so we collected:
- **YouTube**: frames of the finished dish from 150 cooking videos, at most 8 per video, every frame
  checked by eye. The list of videos and seconds is in
  [`shared_data/youtube_frames.csv`](../shared_data/youtube_frames.csv) (`frame_link` opens the video at
  that second). Collected with [`scripts/collect_video_frames.py`](../scripts/collect_video_frames.py).
- **Wikimedia Commons / Openverse**: 19 photos with open licences, author and page link in
  [`shared_data/open_photos/attribution.csv`](../shared_data/open_photos/attribution.csv). CC BY and
  CC BY-SA photos must keep that credit; CC BY-SA also requires sharing adaptations under the same
  licence. Collected with [`scripts/collect_web.py`](../scripts/collect_web.py).
  Category pages: https://commons.wikimedia.org/wiki/Category:Cuisine_of_Uzbekistan, Openverse API:
  https://api.openverse.org/v1/images/.

**Telegram**: photos and captions from public Uzbek lunch-delivery channels, labelled from their
captions and then checked by hand. The channel list is shared separately.

**Considered but not used**: about 40 other food datasets (Kaggle, Roboflow, Food-101, ISIA Food-500,
Re-LAION and others) with links, sizes, licences and which of our dishes they cover:
[`reports/Food image datasets for Uzbek dishes.md`](../reports/Food%20image%20datasets%20for%20Uzbek%20dishes.md)
and the notes in [`research_notes/`](../research_notes/).

## What is in `shared_data/`

```
shared_data/
  dataset_summary.csv          photos per dish and source
  open_photos/<dish>/web_*.jpg 19 open-licence photos
  open_photos/attribution.csv  licence, author, page link for each of them
  youtube_frames.csv           dish, video link, second, title, channel for 576 frames
  telegram_labels/holdout.csv        fixed test set: 256 photos, hand-checked label or "drop"
  telegram_labels/train_checked.csv  training set: 809 photos, hand-checked label or "drop"
```

The Telegram label files have three columns: `file` (`<automatic label>/<channel>_<post>_<n>.jpg`),
`label` (the automatic label from the caption) and `checked` (the hand-checked dish id, or `drop` when
the photo shows no single dish). They are useful only together with the channel photos.

## Rebuilding the full dataset

```powershell
python -m udr.download_data                       # CAFD (1 GB) -> data/raw/cafd
python -m udr.extra_data                          # CAFSD crops + TurkishFoods dolma -> data/extra (3 GB download)
pip install yt-dlp opencv-python-headless
python scripts/rebuild_youtube_frames.py          # YouTube frames -> data/extra/<dish>/ (1.6 GB download)
```

Then copy `shared_data/open_photos/<dish>/` into `data/extra/<dish>/`. For the Telegram photos, collect
the channels (`python -m udr.telegram_collect`, see the README), run `python -m udr.telegram_label`,
and put the two label files into `data/telegram/`. Videos that have been deleted since are skipped.
On a metered connection, run the YouTube script in a Kaggle kernel with internet on and download only
the frames (about 25 MB zipped). YouTube may answer `HTTP Error 403` to some videos from cloud
machines; the script retries failed videos (3 passes, 2 minutes apart, `--passes`), and running it
again fetches only the frames still missing.

## Label quality

Automatic labels from Telegram captions were mostly wrong: lunch channels name the whole day's menu,
side dishes and bonuses in every caption, and many photos are set lunches with several dishes. On hand
check, **52 % of the test photos and 61 % of the training photos** were wrong or showed no single dish
(432 of 809 training photos dropped). Every photo in the YouTube, web and poster sets was also checked
by eye; a random sample of 50 found 3 doubtful ones, which were removed.

## Model

The trained models (fine-tuned CLIP ViT-B/32 `finetuned.pt`, 352 MB, and the frozen-backbone head
`head.pt`) are attached to the GitHub release
[`model-2026-11-29`](https://github.com/Himmatilloxon/uzbek-dish-recognizer/releases/tag/model-2026-11-29).
Put them in `models/clip-b32-ft/` and `models/clip-b32/`, and copy
`reports/clip-b32-ft/calibration.json` into `models/clip-b32-ft/` so the "unsure" threshold matches the
release (see the quick start in the README). Because CAFD is CC BY-NC, the models are for
non-commercial use only.

Results on the 152 hand-checked Telegram test photos: 75.7 % top-1, 92.1 % top-5. CAFD test: 92.3 %.
