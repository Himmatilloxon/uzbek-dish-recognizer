"""Write notebooks/udr_train.ipynb: a self-contained Kaggle / Colab training notebook.

    python scripts/make_notebook.py

The udr/ package is embedded in the notebook (base64 tar.gz), so the private GitHub repository
does not have to be reachable from Kaggle or Colab. Re-run this script after changing udr/.
"""
import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for p in sorted((ROOT / "udr").glob("*")):
        if p.suffix in {".py", ".json"}:
            tar.add(p, arcname=f"udr/{p.name}")
    tar.add(ROOT / "requirements.txt", arcname="requirements.txt")
code_b64 = base64.b64encode(buf.getvalue()).decode()

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md("""
# Uzbek Dish Recognizer: GPU fine-tuning

Runs on **Kaggle** (GPU T4, Internet on, notebook kept *private*) or **Google Colab** (Runtime -> T4 GPU).

Data, all fetched inside this session, nothing needs to sit on the laptop:
- CAFD (Hugging Face, 1 GB), CAFSD crops and TurkishFoods-25 dolma (Hugging Face)
- optional Kaggle datasets attached as inputs: `sarmuh/uzbek-foods-7-classes`, `utkarshsaxenadn/fast-food-classification-dataset`
- the Telegram photos and the hand-checked rare-dish photos: downloaded from our Hugging Face dataset
  `uzbek-dish-recognizer/uzbek-dish-data` (no upload needed). A `telegram_labeled.zip` / `extra_local.zip`
  attached on Kaggle or dragged into the Colab Files panel is used instead when present.

Only the model and the metrics are written to the output (`out/`); the Telegram photos never are.
Keep this notebook private: it reads the Telegram photos.
""")

code("""
BACKBONE = "clip-b16"   # "clip-b32" is the released model (8 epochs, about 30 min on a T4); b16 is about 3x slower
EPOCHS = 10
USE_EXTRA = True        # CAFSD + TurkishFoods + attached Kaggle sets
""")

code("""
import os, subprocess, sys
from pathlib import Path
KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ  # Colab also has an empty /kaggle/input
WORK = Path("/kaggle/temp/udr") if KAGGLE else Path("/content/udr")
OUT = Path("/kaggle/working/out") if KAGGLE else Path("/content/out")
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
print("platform:", "kaggle" if KAGGLE else "colab/other")
for cmd in ("nvidia-smi --query-gpu=name,memory.total --format=csv", "nproc", "free -g", f"df -h {WORK} {OUT}"):
    print("$", cmd); print(subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout)
""")

code(f"""
# project code, embedded by scripts/make_notebook.py
import base64, io, tarfile
CODE = "{code_b64}"
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:gz").extractall(WORK)
os.chdir(WORK)
print(sorted(p.name for p in (WORK / "udr").iterdir()))
""")

code("""
!pip install -q open_clip_torch
""")

code("""
# Telegram photos: find telegram_labeled.zip (Kaggle input or Colab upload) and unpack it
import zipfile, shutil
roots = [Path("/kaggle/input")] if KAGGLE else [Path("/content")]  # Colab: drag the zip into /content
zips = [p for r in roots for p in r.rglob("telegram_labeled.zip")]
# Kaggle unpacks an uploaded zip: look for its review.csv next to the labeled/ folder
dirs = [p.parent / "labeled" for r in roots for p in r.rglob("review.csv") if (p.parent / "labeled").is_dir()] if not zips else []
tg = WORK / "data" / "telegram"
if zips:
    zipfile.ZipFile(zips[0]).extractall(tg)
elif dirs:
    shutil.copytree(dirs[0], tg / "labeled", dirs_exist_ok=True)
if not zips and not dirs:  # nothing attached: fetch photos + checked label CSVs from the Hugging Face dataset
    from huggingface_hub import hf_hub_download
    HF = "uzbek-dish-recognizer/uzbek-dish-data"
    get = lambda f: hf_hub_download(HF, f, repo_type="dataset")
    zipfile.ZipFile(get("telegram_collected_2026-11/labeled.zip")).extractall(tg)
    for f in ("train_checked.csv", "holdout.csv", "review.csv"):
        shutil.copy(get(f"telegram_collected_2026-11/{f}"), tg / f)
USE_TELEGRAM = (tg / "labeled").exists()
print("telegram photos:", sum(1 for _ in (tg / "labeled").rglob("*.jpg")) if USE_TELEGRAM else "NOT FOUND, training without them")
""")

code("""
!python -m udr.download_data
# 2-core VMs decode multi-megapixel JPEGs at ~10 images/s; shrink once to 512 px
!python -m udr.shrink_images data/raw/cafd data/telegram/labeled
""")

code("""
if USE_EXTRA:
    folders = "--folders /kaggle/input" if KAGGLE else ""
    !python -m udr.extra_data {folders}
# hand-checked photos collected locally (web, video frames, poster crops): extra_local.zip holds <dish id>/*.jpg
local = [p for r in roots for p in r.rglob("extra_local.zip")]
if local:
    zipfile.ZipFile(local[0]).extractall(WORK / "data" / "extra")
    print("extra_local.zip:", sum(1 for _ in zipfile.ZipFile(local[0]).namelist() if _.endswith(".jpg")), "photos")
else:  # from the Hugging Face dataset; the zip holds extra/<dish id>/*.jpg
    from huggingface_hub import hf_hub_download
    z = zipfile.ZipFile(hf_hub_download("uzbek-dish-recognizer/uzbek-dish-data", "hand_checked/extra_rare_dishes.zip", repo_type="dataset"))
    names = [n for n in z.namelist() if n.endswith(".jpg") and "/_web_raw/" not in n]
    z.extractall(WORK / "data", members=names)
    print("hand-checked rare-dish photos:", len(names))
USE_EXTRA = True
""")

code("""
# frozen-backbone baseline (also caches Telegram embeddings, used to group near-duplicates in the split)
tgflag = "--telegram" if USE_TELEGRAM else ""
!python -m udr.features --backbone {BACKBONE} --workers 4
if USE_TELEGRAM:
    !python -m udr.features --backbone {BACKBONE} --telegram --workers 4
!python -m udr.train --backbone {BACKBONE}
""")

code("""
flags = " ".join(f for f, on in (("--telegram", USE_TELEGRAM), ("--extra", USE_EXTRA)) if on)
!python -m udr.finetune --backbone {BACKBONE} --smoke {flags}
""")

code("""
!python -m udr.finetune --backbone {BACKBONE} --epochs {EPOCHS} {flags} --workers 4
""")

code("""
# keep only the model and the reports
shutil.copytree(WORK / "models", OUT / "models", dirs_exist_ok=True)
shutil.copytree(WORK / "reports", OUT / "reports", dirs_exist_ok=True)
if (WORK / "data" / "extra" / "sources.json").exists():
    shutil.copy(WORK / "data" / "extra" / "sources.json", OUT / "extra_sources.json")
print(subprocess.run(f"du -ah {OUT} | sort -h | tail -15", shell=True, capture_output=True, text=True).stdout)
if not KAGGLE:
    shutil.make_archive("/content/udr_out", "zip", OUT)
    # start the browser download at once: a free Colab VM is deleted soon after the last cell ends
    from google.colab import files
    files.download("/content/udr_out.zip")
    print("Colab: udr_out.zip is downloading; if not, use the Files panel")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "udr_train.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size // 1024} KB)")
