"""Download the Central Asian Food Dataset (CAFD, CC BY-NC 4.0) from Hugging Face.

    python -m udr.download_data
    python -m udr.download_data --splits val      # only what udr.calibrate needs (about 100 MB)

Uses the dataset's parquet export (4 files, about 1 GB) instead of 16,499 single-file requests,
then unpacks it to data/raw/cafd/<split>/<class>/<image>.jpg. A broken download resumes where it stopped.
"""
import argparse
import json
import time

import pyarrow.parquet as pq
import requests
from tqdm import tqdm

from .common import CAFD_DIR, list_images

API = "https://huggingface.co/api/datasets/issai/Central_Asian_Food_Dataset/parquet"
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def download(url: str, part, tries: int = 20):
    """Stream url to part, resuming a partial <part>.part file with an HTTP Range request after a drop."""
    tmp = part.with_suffix(".part")
    for attempt in range(tries):
        have = tmp.stat().st_size if tmp.exists() else 0
        try:
            with requests.get(url, stream=True, timeout=120, headers={"Range": f"bytes={have}-"} if have else {}) as r:
                if r.status_code == 416:  # nothing left to fetch
                    break
                r.raise_for_status()
                if have and r.status_code != 206:  # server ignored the range: start over
                    have = 0
                total = have + int(r.headers.get("content-length", 0))
                with tmp.open("ab" if have else "wb") as f,                         tqdm(total=total, initial=have, unit="B", unit_scale=True, desc=part.name) as bar:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            break
        except requests.RequestException as e:
            print(f"{part.name}: {e.__class__.__name__}, resuming (attempt {attempt + 2}/{tries})")
            time.sleep(min(30, 2 ** attempt))
    else:
        raise SystemExit(f"{part.name}: download failed {tries} times, run the command again to resume")
    tmp.rename(part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", choices=list(SPLITS.values()), default=list(SPLITS.values()))
    args = ap.parse_args()
    cache = CAFD_DIR.parent / "cafd_parquet"
    cache.mkdir(parents=True, exist_ok=True)
    urls = requests.get(API, timeout=60).json()["default"]
    for hf_split, split in SPLITS.items():
        if split not in args.splits:
            continue
        for n, url in enumerate(urls[hf_split]):
            part = cache / f"{split}-{n}.parquet"
            if not part.exists():
                download(url, part)
            pf = pq.ParquetFile(part)
            names = json.loads(pf.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
            for g in range(pf.num_row_groups):
                for i, row in enumerate(pf.read_row_group(g).to_pylist()):
                    out = CAFD_DIR / split / names[row["label"]]
                    out.mkdir(parents=True, exist_ok=True)
                    name = row["image"]["path"] or f"{n}_{g}_{i}.jpg"
                    (out / name).write_bytes(row["image"]["bytes"])
        print(split, len(list_images(CAFD_DIR / split)), "images")


if __name__ == "__main__":
    main()
