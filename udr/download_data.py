"""Download the Central Asian Food Dataset (CAFD, CC BY-NC 4.0) from Hugging Face.

    python -m udr.download_data

Uses the dataset's parquet export (4 files, about 1 GB) instead of 16,499 single-file requests,
then unpacks it to data/raw/cafd/<split>/<class>/<image>.jpg.
"""
import json

import pyarrow.parquet as pq
import requests
from tqdm import tqdm

from .common import CAFD_DIR, list_images

API = "https://huggingface.co/api/datasets/issai/Central_Asian_Food_Dataset/parquet"
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def main():
    cache = CAFD_DIR.parent / "cafd_parquet"
    cache.mkdir(parents=True, exist_ok=True)
    urls = requests.get(API, timeout=60).json()["default"]
    for hf_split, split in SPLITS.items():
        for n, url in enumerate(urls[hf_split]):
            part = cache / f"{split}-{n}.parquet"
            if not part.exists():
                tmp = part.with_suffix(".part")
                with requests.get(url, stream=True, timeout=120) as r, tmp.open("wb") as f:
                    r.raise_for_status()
                    bar = tqdm(total=int(r.headers.get("content-length", 0)), unit="B", unit_scale=True, desc=part.name)
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
                    bar.close()
                tmp.rename(part)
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
