"""Build the static, in-browser version of the web app (no Python server needed).

    python scripts/export_onnx.py                      # once: models/onnx/udr.onnx + catalog.json
    python scripts/build_static.py                     # -> build/static/, model loaded from the Hub
    python scripts/build_static.py --local-model       # copies udr.onnx next to the page (local test)
    python -m http.server 8000 -d build/static          # open http://localhost:8000

`--deploy` uploads the page to the free static Hugging Face Space and the ONNX model to the model repo.
"""
import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "static"
ONNX = ROOT / "models" / "onnx"
MODEL_REPO = "uzbek-dish-recognizer/uzbek-dish-clip"
SPACE = "uzbek-dish-recognizer/uzbek-dish-recognizer"
HUB_MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/main/onnx/udr.onnx"

ap = argparse.ArgumentParser()
ap.add_argument("--local-model", action="store_true")
ap.add_argument("--deploy", action="store_true")
args = ap.parse_args()

if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(ROOT / "udr" / "web", OUT)
shutil.copy2(ONNX / "catalog.json", OUT / "catalog.json")
import hashlib
digest = hashlib.sha256((ONNX / "udr.onnx").read_bytes()).hexdigest()[:12]
# the fingerprint makes browsers that cached an older model (Cache API, keyed by URL) fetch the new one
model_url = f"udr.onnx?v={digest}" if args.local_model else f"{HUB_MODEL_URL}?v={digest}"
if args.local_model:
    shutil.copy2(ONNX / "udr.onnx", OUT / "udr.onnx")
html = (OUT / "index.html").read_text(encoding="utf-8")
html = re.sub(r"<html([^>]*)>", lambda m: f'<html{m.group(1)} data-mode="browser" data-model="{model_url}">', html, count=1)
(OUT / "index.html").write_text(html, encoding="utf-8")
(OUT / "README.md").write_text((ROOT / "space" / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
print("built", OUT, "model:", model_url)

if args.deploy:
    from huggingface_hub import HfApi
    api = HfApi()
    api.upload_file(path_or_fileobj=ONNX / "udr.onnx", path_in_repo="onnx/udr.onnx", repo_id=MODEL_REPO,
                    commit_message="ONNX model for in-browser inference")
    api.create_repo(SPACE, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(folder_path=OUT, repo_id=SPACE, repo_type="space", ignore_patterns=["udr.onnx"],
                      delete_patterns=["*"], commit_message="Static in-browser web app")
    print("https://huggingface.co/spaces/" + SPACE)
