# Uzbek Dish Recognizer: project report

Semester project for the Deep Learning and Computer Vision courses.

## 1. Summary

The system takes a photo of a dish and returns its name in Uzbek, Russian and English, an
approximate calorie value, the main ingredients and a one-line description of how it is made.

Headline results of the first, CPU-only phase (frozen backbone, sections 2 to 5):

| What | Result |
|---|---|
| 42 trained dishes, CAFD test set (2,698 photos), choosing among all 73 dishes | **87.8% top-1, 98.2% top-5**, macro-F1 87.3 |
| Same, choosing among the 42 trained dishes only | 89.0% top-1, 99.3% top-5 |
| 18 dishes with **no training photos**, 97 hand-checked web photos | **68.0% top-1, 99.0% top-5** |
| Best fine-tuned CNN reported by the dataset authors (ResNet152) | 88.7% top-1, 98.6% top-5 |
| Training time of the classifier | about 1 minute on a laptop CPU, after a one-off 30-minute embedding pass |

The second phase (section 11) added hand-checked Telegram photos, photos for ten rare dishes and
end-to-end fine-tuning on a free Colab GPU. The released model reaches **92.3% top-1 on the CAFD test
set** and **75.7% top-1 / 92.1% top-5 on 152 hand-checked Telegram photos**, and answers "unsure"
instead of guessing when its calibrated confidence is below 0.8.

The project was built under two constraints that shaped every design decision:

| Constraint | Consequence |
|---|---|
| No GPU (4-core laptop CPU, 16 GB RAM) | The image encoder is a frozen pretrained model. Images are embedded once and cached; only a small classifier is trained, which takes about a minute on CPU. |
| No public dataset of Uzbek dishes | Training uses the closest open dataset (Central Asian Food Dataset). Dishes it does not cover are recognised from text descriptions (zero-shot) and can be upgraded to trained classes with photos collected from Telegram catering channels. |

## 2. Data

### 2.1 Central Asian Food Dataset (CAFD)

Published by ISSAI, Nazarbayev University (Karabay et al., *Nutrients* 2023), licence CC BY-NC 4.0,
hosted at `huggingface.co/datasets/issai/Central_Asian_Food_Dataset`.

| Split | Images |
|---|---|
| train | 10,969 |
| val | 2,735 |
| test | 2,698 |
| total | 16,402 in 42 classes |

These are the counts in the dataset's published split, which this project uses unchanged. (The
dataset card states 16,499 images; the downloadable export contains 16,402.)

Properties that matter for modelling:

- **Relevant classes.** Most classes are eaten in Uzbekistan under the same or a similar name: plov
  (osh), samsa (somsa), manty, three kinds of lagman, shashlik variants, shorpa (sho'rva), tushpara
  (chuchvara), naryn (norin), kazy (qazi), asip (hasip), orama (xonim), achichuk, non, katlama,
  chak-chak. A few are specifically Kazakh (beshbarmak, nauryz-kozhe, zhent, irimshik).
- **Fine-grained classes.** Several classes differ only in serving style: lagman with soup /
  without soup / fried, tushpara with soup / without soup / fried, shashlik with or without
  vegetables, beshbarmak with or without kazy. These pairs dominate the errors (section 5.3).
- **Class imbalance.** Training images per class range from 60 (sheep-head) to 681 (taba-nan).
  Macro-F1 is therefore reported next to accuracy.
- **Object crops.** File names such as `asip10_1295.xml_asip_68.jpg` show that images were cut out
  of annotated scenes, so most show one dish filling the frame, at widths from 45 px to 3,850 px.

### 2.2 Dish catalogue (`udr/dishes.json`)

One entry per dish, 73 in total: 42 CAFD classes plus 31 dishes that CAFD does not cover and that had
no training images in the first phase (the released model is trained on 29 of them, section 11).
The second group covers Uzbek dishes missing from CAFD (dimlama, mastava, moshxo'rda, moshkichiri,
qozon kabob, tandir kabob, do'lma, tuxum barak, shivit oshi, sumalak, halim) and everyday
catering-menu dishes (gulyash, kotlet, ganfan, grechka, makaron, borsh, olivye, pizza, burger
and others).

Each entry holds:

| Field | Use |
|---|---|
| `uz`, `ru`, `en` | Names shown to the user |
| `prompt` | English description fed to the text encoder (zero-shot prototype and head initialisation) |
| `kcal`, `serving_g` | Approximate energy per 100 g and a typical portion size |
| `ingredients`, `how` | Main ingredients and a one-line preparation summary |
| `keywords` | Spellings in Uzbek Latin, Uzbek Cyrillic and Russian, used to read Telegram captions |

The calorie figures are typical reference values for a standard recipe, entered by hand. They are
not measured for the photographed plate and have not been checked against a nutrition database;
that check is listed as future work.

### 2.3 Extra test set for untrained dishes

To check the zero-shot dishes with real photos, a small set was downloaded from Wikimedia Commons
search and cleaned by hand (wrong or non-dish photos removed): **97 photos of 18 dishes**, stored in
`data/extra_eval/`. It is small and unevenly distributed (1 to 9 photos per dish), so its numbers
are an indication, not a benchmark.

### 2.4 Telegram catering channels

Catering ("keytering") channels in Uzbekistan post daily photos of their dishes with the dish name
in the caption. This is exactly the missing data: local dishes, local presentation, phone-camera
quality. Two collectors are implemented in `udr/telegram_collect.py`:

| Mode | Needs | Gets |
|---|---|---|
| `public` | Nothing. Reads the public web preview `t.me/s/<channel>` | Photos, video thumbnails, captions, dates of any public channel |
| `account` | Your own Telegram account and an `api_id` from my.telegram.org (Telethon library) | Same, plus private channels you are a member of and original-resolution photos |

Both write `data/telegram/raw/<channel>/posts.jsonl` plus the image files, and both resume where
they stopped. The public mode was tested on a live public channel. The account mode was not run,
because it needs an interactive login with your phone number.

Captions are noisy labels: a post may list a whole menu, show a price list, or show people instead
of food. `udr/telegram_label.py` turns posts into a weakly-labelled dataset in four steps:

1. **Food gate.** A zero-shot comparison of the image against "a photo of food" style prompts and
   "a screenshot of text", "a photo of people" style prompts drops non-food images.
2. **Caption matching.** The caption is normalised (lower case, unified apostrophes) and matched
   against each dish's keywords as whole words with common Uzbek and Russian suffixes, so
   "somsalar" matches *somsa* but "oshpaz" does not match *osh*.
3. **Decision.**
   - One dish named: accepted if the current model ranks that dish in its top 10 for the image.
   - Several dishes named: the model chooses among the named dishes only; accepted at confidence ≥ 0.6.
   - No dish named: left unlabelled, with the model's guess recorded for manual review.
4. **De-duplication.** A photo whose embedding has cosine similarity above 0.97 with an already
   accepted photo of the same dish is dropped, because channels repost the same pictures.

Every image gets a row in `data/telegram/review.csv` with its caption, decision and model guess.
The pipeline was verified on a synthetic channel of eight constructed cases (single dish, menu
caption with three photos, repost, no dish, caption contradicting the photo, text poster); all
eight were handled as designed. It was then run on real lunch-delivery channels (public collector and
Telegram Desktop exports), and a hand check showed that most of its labels were wrong (section 11.1).

Using the model to filter its own future training data can reinforce its mistakes (confirmation
bias). The mitigations are that the caption, not the model, proposes the label; the model only
vetoes or chooses among caption candidates; and the review sheet makes spot-checking quick.

## 3. Model

### 3.1 Backbone: CLIP ViT-B/32

CLIP (Radford et al., 2021) trains an image encoder and a text encoder together on image-caption
pairs with a contrastive loss: in a batch of N pairs, each image embedding should be most similar
to its own caption's embedding among the N captions, and vice versa. The result is a shared
embedding space in which a photo of plov lies close to the sentence "a photo of plov".

The checkpoint used is the OpenCLIP `ViT-B-32 / laion2b_s34b_b79k` model, trained on the LAION-2B
web dataset.

| Component | Detail |
|---|---|
| Input | 224 × 224 RGB, resized on the short side and centre-cropped |
| Patch embedding | 32 × 32 patches, giving 7 × 7 = 49 tokens plus one class token |
| Encoder | Vision Transformer, 12 layers, width 768, 12 attention heads |
| Output | Class token projected to a 512-dimensional vector, L2-normalised |

Why this model:

- The text encoder makes **zero-shot** recognition possible, which is the only way to handle dishes
  with no photos.
- Web-scale pretraining already covers food from many cuisines, so frozen features are strong.
- ViT-B/32 is the cheapest CLIP variant: about 9 images per second on the project laptop.

### 3.2 Frozen features

`udr/features.py` runs every image once through the frozen image encoder and stores the 512-d
vectors (float16) in `data/features/<backbone>/<split>.npz`. The whole dataset becomes a
16,402 × 512 matrix of 17 MB, and every later experiment runs on that matrix in seconds. The price
is that image-space augmentation cannot be used when training the classifier; a small Gaussian
noise on the embeddings is used instead.

### 3.3 Four classifiers on the same features

Let `x` be the normalised image embedding and `t_c` the normalised text embedding of dish `c`,
averaged over three prompt templates ("a photo of {prompt}, a type of food." and two variants).

| Method | Definition | Trained parameters |
|---|---|---|
| Zero-shot | `argmax_c  x · t_c` | none |
| k-NN | Similarity-weighted vote of the k nearest training embeddings (cosine), k chosen on val | none (stores the training set) |
| Logistic regression | scikit-learn multinomial LR on `x`, random init, L2 strength chosen on val | 42 × 513 |
| **Text-initialised head** | `logits = s · x Wᵀ + b`, with `W` initialised to the text prototypes `t_c`, `b = 0`, `s` = CLIP's logit scale | 73 × 513 + 1 |

The text-initialised head is the model that ships. Its training (`udr/train.py`):

- **Loss:** cross-entropy with label smoothing 0.1 over **all 73 dishes**, plus an optional penalty
  `λ · mean_c ‖W_c − t_c‖²` that keeps the weights near the text prototypes. `λ` is chosen on the
  validation split from {0, 0.3, 1, 3}; with the full training set the best value was `λ = 0`.
- **Frozen rows:** dishes with no training images receive no gradient, so their rows stay equal to
  their text prototypes. They still take part in the softmax, so the trained classes learn to be
  separable from them, and the model can still answer "dimlama" for a dimlama photo.
- **Optimiser:** AdamW, one-cycle learning-rate schedule peaking at 2e-3, 60 epochs, batch 256.
- **Augmentation:** Gaussian noise (σ = 0.03) added to the embedding, then re-normalised.

Before training, this head is exactly the zero-shot classifier; training moves it towards the
image data. With the full training set it performs the same as logistic regression (89.0% versus
88.9%). Its advantages are that it helps when a class has only one or two photos (section 5.2) and,
more importantly, that it keeps a row for every dish, including those without photos.

### 3.4 Calibrating trained against untrained dishes

Training makes the trained classes' logits large, so a photo of an untrained dish is usually
captured by a visually similar trained class (dimlama becomes kuyrdak). Measured on the extra test
set, top-1 accuracy on untrained dishes fell from 74.2% for the pure zero-shot classifier to 35.1%
after training. This is the known bias of generalised zero-shot learning, and the standard remedy
is *calibrated stacking* (Chao et al., 2016): subtract a constant `γ` from the logits of the
trained classes.

`γ` cannot be chosen on ordinary validation data, which contains trained classes only. It is
chosen by simulation instead: 8 of the 42 CAFD classes are hidden from training, so that they
behave exactly like the real untrained dishes, and validation accuracy is measured separately on
the 34 trained and the 8 hidden classes for each `γ` (average of 3 random class splits):

| γ | trained classes, val top-1 | hidden classes, val top-1 |
|---|---|---|
| 0.0 | 90.8 | 10.9 |
| 1.0 | 90.6 | 18.1 |
| 1.5 | 90.1 | 25.4 |
| **2.0** | **89.7** | **33.4** |
| 2.5 | 88.2 | 42.0 |
| 3.0 | 85.3 | 51.3 |
| 4.0 | 73.6 | 66.1 |

The rule used is: take the largest `γ` that costs the trained classes at most 1.5 accuracy points,
which gives `γ = 2`. The 1.5-point budget is a design choice (`--max-seen-drop`), made because the
trained dishes (plov, somsa, lagman, manti) are the ones users will photograph most. Maximising the
harmonic mean instead would select `γ = 4`, which was tried: it raised the untrained dishes to
84.5% on the extra set but dropped the trained dishes to 73.5% on the CAFD test set. The extra test
set was not used to choose `γ`. The offset is stored in the head's bias, so inference code does
not change.

The hidden classes score lower than the real untrained dishes because they are harder: a hidden
"lagman without soup" has to beat a trained "lagman with soup".

### 3.5 Inference

`udr/predict.py`: embed the photo, apply the head, softmax, return the top 5 dishes with catalogue
information. The same zero-shot food gate used for Telegram filtering produces a warning when the
photo does not look like food, and a low top probability produces a "low confidence" note. The
web app (`udr/app.py`, page in `udr/web/`) wraps this in a web page. Since the second phase, a temperature and a
confidence threshold fitted on held-out photos decide when the answer is "unsure" (section 11.4), and
a Telegram bot (`udr/bot.py`) is a second front end (section 11.5).

### 3.6 End-to-end fine-tuning (GPU)

`udr/finetune.py` unfreezes the image encoder and trains it with image augmentation
(random-resized crop, flip, colour jitter, random erasing), AdamW, layer-wise learning-rate decay
(0.75 per block, so early layers change least) and mixed precision. The classifier again starts
from the text prototypes. In the first phase the script was only smoke-tested on CPU, because the
project machine has no GPU. It was later run on a free Colab T4 GPU through
`notebooks/udr_train.ipynb` (8 epochs, about 30 minutes); the results are in section 11.3.

## 4. Evaluation protocol

- Hyper-parameters (k, the LR regularisation strength, λ, γ) are chosen on the validation split.
  The test split is used once, for the numbers below.
- **Closed** means the prediction is restricted to the 42 classes that have training images, which
  is the setting of the dataset paper. **Open** means the model chooses among all 73 dishes, which
  is how the application runs.
- Metrics: top-1 and top-5 accuracy, and macro-averaged F1 because the classes are imbalanced.
- The few-shot experiment reports mean ± standard deviation over 3 random subsamples. The main
  table comes from a single training run with a fixed seed.

## 5. Results

### 5.1 Classifier comparison (CAFD test, 2,698 images, CLIP ViT-B/32 frozen)

| Method | Closed top-1 | Closed top-5 | Closed macro-F1 | Open top-1 | Open top-5 |
|---|---|---|---|---|---|
| Zero-shot (no training) | 50.7 | 89.9 | 51.2 | 47.4 | 86.4 |
| k-NN, k = 20 | 85.4 | 98.4 | 82.8 | n/a | n/a |
| Logistic regression, C = 10 | 88.9 | 99.2 | 87.5 | n/a | n/a |
| Text-initialised head | 89.0 | 99.3 | 87.6 | 89.0 | 99.1 |
| **Text-initialised head + calibration (shipped)** | 89.0 | 99.3 | 87.6 | **87.8** | **98.2** |

k-NN and logistic regression only know the 42 trained classes, so they have no open-setting score.

Reading the table:

- Zero-shot reaches 51% top-1 but 90% top-5. The right dish is nearly always among the candidates;
  what the text encoder lacks is the fine distinctions between Central Asian dishes.
- A linear classifier on frozen features adds 38 points. The features already separate the
  classes; only the decision boundaries had to be learned.
- Calibration costs 1.3 points in the open setting: 61 of the 2,698 test photos are now assigned
  to an untrained dish, mostly *blinchik* (21), *tort* (11) and *perashki* (10), which resemble the
  flatbread and fried-dough classes.

For reference, the dataset card reports these fine-tuned CNN baselines on CAFD: ResNet152 88.70 /
98.59 (top-1 / top-5), ResNet50 88.03 / 98.44, VGG-16 86.03 / 98.33, EfficientNet-b4 81.28 / 97.37.
The frozen-backbone model here is on par with the best of them in the closed setting (89.0 / 99.3).
This comparison assumes the paper used the same split that is published on Hugging Face, which was
not verified.

### 5.2 How many photos does a new dish need?

Test accuracy when only k training photos per class are used (closed setting, mean ± std over 3
random subsamples; the text-initialised head uses λ = 1 here):

| Photos per class | Logistic regression | Text-initialised head |
|---|---|---|
| 0 (zero-shot) | n/a | 50.7 |
| 1 | 49.0 ± 2.1 | **58.6 ± 0.9** |
| 2 | 61.6 ± 0.9 | **65.7 ± 0.7** |
| 4 | 69.8 ± 1.8 | 68.4 ± 2.7 |
| 8 | **76.0 ± 0.4** | 74.1 ± 1.0 |
| 16 | **80.6 ± 0.7** | 79.4 ± 1.1 |
| 32 | **84.6 ± 0.2** | 83.5 ± 0.5 |
| 64 | 87.0 ± 0.5 | 86.3 ± 0.7 |
| all (60 to 681) | 88.9 | 89.0 |

![few-shot curve](../reports/clip-b32/few_shot.png)

- Text initialisation helps with 1 or 2 photos per class (+9.6 and +4.1 points). From 4 photos on,
  plain logistic regression is equal or about 1 point better. The fixed λ = 1 was not tuned per
  setting, so part of that gap may be the regularisation strength.
- Practical target for Telegram collection: **about 30 photos per dish reaches 84%, about 60
  reaches 87%**, close to the full-data result. Returns diminish after that.

### 5.3 Error analysis (shipped model, open setting)

![confusion matrix](../reports/clip-b32/confusion_matrix.png)

![per-class accuracy](../reports/clip-b32/per_class_accuracy.png)

Largest confusions:

| True class | Predicted as | Count | Share of the true class |
|---|---|---|---|
| shashlyk-kuskovoi (meat chunks) | shashlyk-chicken | 19 | 27% |
| shashlyk-chicken | shashlyk-kuskovoi | 12 | 19% |
| irimshik | talkan-zhent | 12 | 7% |
| beshbarmak-wo-kazy | beshbarmak-w-kazy | 9 | 15% |
| shashlyk-minced-meat | shashlyk-chicken | 8 | 19% |
| shashlyk-minced-meat | shashlyk-kuskovoi | 7 | 17% |
| beshbarmak-w-kazy | beshbarmak-wo-kazy | 7 | 16% |
| talkan-zhent | irimshik | 7 | 8% |

Lowest per-class accuracy: shashlyk-minced-meat 52.4%, asip 54.1%, shashlyk-kuskovoi 62.0%,
shashlyk-kuskovoi-v 65.5%, shashlyk-chicken 69.4%, shashlyk-chicken-v 72.7%, lagman-wo-soup 77.3%.
Highest: achichuk and sheep-head 100%, plov 97.0%, kuyrdak 96.6%, naryn 96.4%.

Almost all errors stay inside a family of the same dish: the five shashlik classes, the two
beshbarmak classes, the lagman styles. Telling lamb from chicken on a grilled skewer is hard for a
person too. If the five shashlik classes were merged into one "shashlik" answer, most of these
errors would disappear, which is the motivation for hierarchical labels in section 8. Asip has
only 64 training photos and is confused with kazy, another sliced sausage.

### 5.4 Embedding space

![t-SNE](../reports/clip-b32/tsne.png)

A t-SNE projection of the frozen test embeddings shows the same structure without any training:
plov, achichuk, samsa and naryn form isolated clusters, while the shashlik classes form one mixed
cloud and the lagman classes overlap. The classifier's errors are therefore a property of the
frozen features. Improving them needs fine-tuning (section 3.6) or a higher-resolution backbone,
not a better classifier.

### 5.5 Dishes without training photos (extra test set, 97 photos, 18 dishes)

| Classifier | Top-1 | Top-5 |
|---|---|---|
| Pure zero-shot (text prototypes only) | 74.2 | not measured |
| Text-initialised head before calibration | 35.1 | 83.5 |
| **Shipped head (calibrated, γ = 2)** | **68.0** | **99.0** |

Per dish (correct / photos): kartoshka-fri 8/8, makaron 7/7, olivye 7/7, pizza 7/7, tort 7/7,
dolma 7/9, burger 6/9, hot-dog 5/6, borsh 4/8, blinchik 2/4, sumalak 2/6, dimlama 1/5,
qovurma-baliq 1/4, grechka 1/3, shivit-oshi 1/1, mastava 0/1, qozon-kabob 0/3, tandir-kabob 0/2.

- International dishes that CLIP saw often during pretraining work well without any photos.
- The Uzbek-specific dishes are the weak ones: dimlama and qozon kabob are still pulled into the
  trained class kuyrdak (fried meat with potatoes), and sumalak into plain soup. The correct dish
  is in the top 5 for 96 of 97 photos, so a handful of real photos per dish should fix this. These
  are exactly the dishes to prioritise when collecting from Telegram.
- With 1 to 9 photos per dish, individual per-dish figures are anecdotal; only the overall trend
  is reliable.

### 5.6 Speed

Measured on an Intel i5-8365U (4 cores, no GPU): embedding runs at about 9 to 10 images per second,
so the one-off pass over 16,402 images takes about 30 minutes. Training all four classifiers,
including calibration, takes about a minute. One prediction in the app takes a second or two, most
of it image encoding.

## 6. Product questions

**Should it show calories?** Yes, and it does: energy per 100 g and per typical portion, from the
catalogue. This is a lookup keyed on the recognised dish, so it costs nothing in model complexity.
What it cannot do is measure the actual plate: portion size, oil and meat content vary a lot
(a plate of to'y oshi can differ by a factor of two). The app says so under every result.
Estimating portion size from the image is a separate research problem (it needs a reference object
or depth) and is left as future work.

**Should it tell how the dish is made?** Yes, in short form: ingredients and one sentence. A full
recipe per dish is a content task, not a modelling one; the catalogue format can hold longer text
when it is written.

## 7. Limitations

- The trained classes come from a Kazakhstan-collected dataset. Uzbek presentation (lagan plates,
  to'y oshi with qazi and quail eggs, tandir somsa) may differ from what the model saw.
- Two of the 73 dishes are still zero-shot only. Outside CAFD, the hand-checked test photos per dish
  are few (0 to 34 Telegram and web photos), so per-dish accuracy for the newer dishes is anecdotal.
- One label per photo. A lagan with plov, salad and bread gets a single answer. CAFD's sister
  dataset (Central Asian Food Scenes, 21k images with bounding boxes) would support a detector.
- There is no true "unknown dish" class. Temperature scaling and the 0.8 threshold (section 11.4)
  turn part of the unfamiliar dishes into "unsure" answers, but 30% of 402 Food-101 photos of dishes
  outside the catalogue still get a confident wrong name.
- Calorie values are hand-entered typical figures.
- CAFD's licence is non-commercial, and Telegram photos belong to the channels. The project is fine
  as coursework but could not be released commercially with this data.

## 8. Next steps, in order of expected benefit

Done in the second phase (section 11): Telegram data with a hand check, GPU fine-tuning, and the
Telegram bot.

1. **Larger backbone.** `--backbone clip-b16` (16 × 16 patches, 196 tokens) is supported by every
   script and costs roughly four times the embedding time.
2. **Hierarchical labels.** Predict the dish first (lagman), then the serving style (soup, dry,
   fried), since most errors are between styles of the same dish.
3. **Multi-dish photos** with a detector trained on Central Asian Food Scenes.
4. **Verified nutrition data** and portion estimation.

## 9. Reproducing the results

```powershell
python -m udr.download_data            # 1 GB, about 3 min
python -m udr.features                 # about 35 min on 4 CPU cores, once
python -m udr.train                    # about 1 min: metrics.json, confusion matrix, per-class plot
python -m udr.experiments              # few-shot curve and t-SNE map
python -m udr.eval_folder data/extra_eval
python -m udr.app                      # demo
```

The released fine-tuned model comes from `notebooks/udr_train.ipynb` on a Colab or Kaggle GPU (README,
"Training on a GPU"), followed by `python -m udr.calibrate`. To run the demo without training, use the
quick start in the README.

Software: Python 3.11, PyTorch 2.15 (CPU), open_clip 4.2, scikit-learn 1.9, FastAPI 0.168.

## 10. Which parts fit which course

| Deep Learning course | Computer Vision course |
|---|---|
| Transfer learning: frozen features versus fine-tuning (3.2, 3.6) | Vision Transformer and patch embedding (3.1) |
| Contrastive pretraining and zero-shot classification (3.1, 3.3) | Fine-grained recognition and confusion analysis (5.3) |
| Weight initialisation from text, regularisation towards the prior (3.3) | Embedding-space visualisation with t-SNE (5.4) |
| Data efficiency / few-shot learning curve (5.2) | Dataset construction from weak labels, near-duplicate removal (2.4) |
| Optimisation details: AdamW, one-cycle schedule, label smoothing, layer-wise LR decay (3.3, 3.6) | Generalised zero-shot learning and calibration (3.4, 5.5), domain shift (7) |

## 11. Second phase: real photos, fine-tuning, "unsure" answers, bot

Work done after sections 2 to 5, between 2026-11-15 and 2026-12-08. Commands are in the README, data
sources and licences in [DATA.md](DATA.md).

### 11.1 Hand-checked Telegram labels

The caption labeller (section 2.4) was run on photos from six lunch-delivery channels. These channels
name the whole day's menu in every caption and often post set lunches, so a hand check on numbered
contact sheets (`udr/telegram_review.py`) found **61% of the training photos and 52% of the test
photos wrong or showing no single dish**. 529 photos were kept (377 train, 152 test). The test set is
split by post and by near-duplicate group, so reposts cannot leak between train and test.

### 11.2 Photos for dishes that CAFD does not cover

- **CAFSD crops and TurkishFoods-25 dolma** (`udr/extra_data.py`): about 19,100 photos cut from the
  boxes of the Central Asian Food Scenes Dataset, plus the stuffed-pepper and vine-leaf classes as
  dolma.
- **Ten rare dishes** (dimlama, mastava, moshxorda, moshkichiri, tandir kabob, tuxum barak, shivit
  oshi, ganfan, halim, sumalak): 609 photos, 48 to 84 per dish, from 576 YouTube cooking-video frames
  (150 videos), 19 open-licence web photos and 14 Telegram poster crops, all checked by eye.
- 1,332 of the 18,506 extra photos were near-copies of CAFD val/test or Telegram test photos and were
  dropped before splitting.

### 11.3 Fine-tuning results

`udr/finetune.py` on a free Colab T4: CLIP ViT-B/32, 8 epochs, 25,910 training photos, 71 trained
dishes. The other two, tuxum barak (48 photos, under the 50-photo minimum of `--min-class-images`) and
perashki, are scored by their text description.

| | Frozen backbone | Fine-tuned, caption labels | Fine-tuned, hand-checked labels + new photos (released) |
|---|---|---|---|
| Telegram checked test (152 photos), top-1 / top-5 | 60.5 / 89.5 | 57.9 / 87.5 | **75.7 / 92.1** |
| CAFD test top-1 | 87.4 | 92.1 | **92.3** |
| 97 web photos, top-1 | 80.4 | | 79.4 |
| Extra-data hold-out (3,150 photos), top-1 | | | 90.5 |

- Fine-tuning on the raw caption labels did not help on real Telegram photos (57.9% against 60.5% for
  the frozen backbone). The hand-checked labels together with the new photos raised it to 75.7%.
- Fine-tuning adds 5 points on CAFD, where the frozen features were the limit (section 5.4).
- Fine-tuning pushed the classifier rows of dishes without photos below every trained dish, so at
  inference those dishes are scored by their text prototypes instead (`udr/predict.py`).
- The fine-tuned image tower also drifted away from generic prompts such as "a photo of food": 55% of
  CAFD val food photos scored below 0.5 on the food check, against 3.5% with the pretrained tower. The
  food check therefore keeps its own copy of the pretrained tower.

### 11.4 Calibrated "unsure" answers

`udr/calibrate.py` fits a temperature on CAFD val (2,735 photos the model was not trained on) and
picks the lowest confidence threshold at which accepted answers are at least 95% correct, but not
below 0.8. For the released model the temperature is 0.71, the expected calibration error falls from
9.9% to 1.8%, and the threshold is 0.80. Answers below it become "unsure", and photos that fail the
food check become "not food".

Dishes outside the catalogue, measured on 402 Food-101 photos from 67 classes (known dishes: CAFD
val, food check included):

| Threshold | Unknown dishes wrongly answered | Known dishes answered | Accuracy when answered |
|---|---|---|---|
| 0.62 (95% accuracy on known dishes) | 47% | 92% | 95.2% |
| **0.80 (default)** | 30% | 87% | 96.8% |
| 0.90 | 21% | 82% | 97.8% |
| 0.95 | 13% | 76% | 98.7% |

The 0.80 was chosen on these same photos, and Food-101 is mostly Western and East Asian food, so
real traffic will give other numbers.

### 11.5 Telegram bot

`udr/bot.py` (aiogram): a user sends a photo and gets the dish card with the Uzbek, Russian and
English name, calories, ingredients and the Uzbek recipe line. "Unsure" answers offer the top 5 to
pick from. ✅ / ❌ buttons collect feedback: confirmed or corrected photos are saved by dish
(`_unknown/` for dishes outside the catalogue, `_not_food/` for photos without food) as candidates for
the next retrain. User ids are stored only as a salted hash, and photos without feedback are not kept.

### 11.6 Larger backbone (released 2026-12-19)

The same data and recipe with CLIP ViT-B/16 (16 x 16 patches) instead of B/32, 10 epochs on a Kaggle
T4 x2 (87 minutes). Same test photos for both:

| | B/32 | **B/16** |
|---|---|---|
| Telegram checked test (152), top-1 / top-5 | 75.7 / 92.1 | **82.9 / 98.0** |
| CAFD test (2,698), top-1 | 92.3 | **93.2** |
| 97 web photos, top-1 / top-5 | 79.4 / 95.9 | **85.6 / 100** |

Test-time tricks on B/32 (mirror averaging, blending with the frozen head) were measured first and
rejected: +0.4 on CAFD and +5 on web photos, but -2.7 on the Telegram photos. For the in-browser demo
the model is exported to ONNX; dynamic int8 quantization cost B/16 25 points (85.6 -> 57.7 on the web
photos) while 8-bit weight-only MatMul quantization keeps PyTorch's accuracy at 190 MB.

## References

- Karabay, Bolatov, Varol, Chan. A Central Asian Food Dataset for Personalized Dietary Interventions. *Nutrients* 15(7), 1728, 2023.
- Radford et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML 2021.
- Dosovitskiy et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021.
- Schuhmann et al. LAION-5B: An open large-scale dataset for training next generation image-text models. NeurIPS 2022.
- Ilharco et al. OpenCLIP. https://github.com/mlfoundations/open_clip
- Chao, Changpinyo, Gong, Sha. An Empirical Study and Analysis of Generalized Zero-Shot Learning for Object Recognition in the Wild. ECCV 2016.
- Loshchilov, Hutter. Decoupled Weight Decay Regularization (AdamW). ICLR 2019.
- van der Maaten, Hinton. Visualizing Data using t-SNE. JMLR 2008.
