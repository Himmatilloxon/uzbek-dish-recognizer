# Experimental results

The full write-up is the four-page report, [docs/paper/paper.pdf](docs/paper/paper.pdf) (Section 5).
This page lists the main numbers and the file each one comes from, so every figure can be checked.

- **Live demo:** https://uzbek-dish-recognizer-uzbek-dish-recognizer.static.hf.space
- **Dataset:** https://huggingface.co/datasets/uzbek-dish-recognizer/uzbek-dish-data
- **Trained model:** https://huggingface.co/uzbek-dish-recognizer/uzbek-dish-clip

## Test sets

| Test set | Photos | What it is |
|---|---|---|
| Telegram test (ours) | 152 | Photos from Uzbek food-delivery Telegram channels, labelled by hand, never used in training |
| Web test (ours) | 97 | Web photos of 18 dishes that CAFD does not have |
| CAFD test | 2,698 | The public Central Asian Food Dataset test split |

## Main result: final model (CLIP ViT-B/16, fine-tuned)

| Test set | Top-1 | Top-5 |
|---|---|---|
| Telegram test, 152 | **82.9 %** | 98.0 % |
| Web test, 97 | **85.6 %** | 100 % |
| CAFD test, 2,698 | **93.2 %** | – |

Source: [reports/clip-b16-ft/test_summary.json](reports/clip-b16-ft/test_summary.json),
[reports/clip-b16-ft/metrics.json](reports/clip-b16-ft/metrics.json); prediction for every test photo in
[reports/clip-b16-ft/test_predictions.csv](reports/clip-b16-ft/test_predictions.csv).

## How we got there (top-1 / top-5, %)

| Model | Telegram | Web | CAFD |
|---|---|---|---|
| Zero-shot CLIP B/32, dish names only | – | – | 50.7 / 89.9 |
| Frozen B/32 + trained head | 60.5 / 89.5 | 80.4 | 87.4 |
| Fine-tuned B/32, automatic caption labels | 57.9 / 87.5 | – | 92.1 |
| + hand-checked labels and video frames | 75.7 / 92.1 | 79.4 / 95.9 | 92.3 |
| + ViT-B/16 backbone, 10 epochs (final) | **82.9 / 98.0** | **85.6 / 100** | **93.2** |

Sources: [reports/clip-b32/before_telegram/metrics.json](reports/clip-b32/before_telegram/metrics.json),
[reports/clip-b32-ft/eval_test.json](reports/clip-b32-ft/eval_test.json),
[reports/clip-b16-ft/compare_b32_b16.json](reports/clip-b16-ft/compare_b32_b16.json),
[docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) (section 11). Paper Table 2.

Lesson: fine-tuning on noisy automatic labels was *worse* on real photos than not fine-tuning at all
(57.9 vs 60.5). Checking the labels by hand gave the biggest single gain (+17.8).

## Frozen-encoder classifiers (CLIP B/32, CAFD test, 42 dishes)

| Classifier | Top-1 | Top-5 | Macro-F1 |
|---|---|---|---|
| Zero-shot (text only) | 50.7 | 89.9 | 51.2 |
| k-NN | 85.4 | 98.4 | 82.8 |
| Logistic regression | 89.0 | 99.2 | 87.5 |
| Text-initialised head + calibration | 89.0 | 99.3 | 87.6 |
| Fine-tuned B/16 (final, for comparison) | 93.2 | – | – |

Source: [reports/clip-b32/before_telegram/metrics.json](reports/clip-b32/before_telegram/metrics.json);
confusion matrix, per-dish accuracy and t-SNE plots are the PNG files in the same folder. Paper Table 3.

## Photos needed per dish (frozen B/32, logistic regression, CAFD test)

| Photos per dish | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Top-1 % | 49.0 | 61.6 | 69.8 | 76.0 | 80.6 | 84.6 | 87.0 |

Source: [reports/clip-b32/few_shot.json](reports/clip-b32/few_shot.json) (mean of 3 subsamples).
This is why we collected at least 50 photos for each rare dish.

## Confidence and "unsure" answers

The model's probabilities are calibrated (temperature 0.72): calibration error drops from 9.5 % to
1.6 % on CAFD val. Below 0.80 confidence the app says "unsure" and shows its top guesses.

| Test set | Answered | Accuracy when it answers |
|---|---|---|
| CAFD val, 2,735 | 91.1 % | 97.0 % |
| Telegram test, 152 | 67.1 % | 96.1 % |
| Web test, 97 | 81.4 % | 92.4 % |

Source: [reports/clip-b16-ft/calibration.json](reports/clip-b16-ft/calibration.json),
[reports/clip-b16-ft/test_summary.json](reports/clip-b16-ft/test_summary.json). Paper Table 4.

## Browser model (the online demo)

| Version of the model | Web test top-1 |
|---|---|
| Full precision (658 MB) | 85.6 % |
| Standard int8 compression | 57.7 % |
| 8-bit weight-only compression, used online (190 MB) | 85.6 % |

Source: [reports/clip-b16-ft/compare_b32_b16.json](reports/clip-b16-ft/compare_b32_b16.json).

## What did not help

Test-time flipping and mixing in the frozen model raised CAFD and web accuracy slightly but lowered
Telegram accuracy (75.7 → 73.0), so we did not use them.
Source: [reports/clip-b32-ft/ensemble_eval.json](reports/clip-b32-ft/ensemble_eval.json).

## Reproduce

Follow the quick start in [README.md](README.md) to download the model and the test photos from
Hugging Face, then:

```
pip install -r requirements.txt
python scripts/eval_testsets.py      # Telegram and web test sets
```

Training ran on a Kaggle T4 GPU with [notebooks/udr_train.ipynb](notebooks/udr_train.ipynb)
(about 40 minutes of training).
