"""Sample Food-101 photos of dishes outside the catalogue through the Hugging Face rows API (no 5 GB download).

    python scripts/fetch_unknown_food.py data/unknown_food                                    # test photos for udr.calibrate --unknown, 17 MB
    python scripts/fetch_unknown_food.py data/other_food --split train --per-class 100        # training photos, about 0.3 GB

The two splits do not share photos. Run it again to resume.
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# photos per class in each split; rows are sorted by class
SPLITS = {"validation": 250, "train": 750}
# classes that match (or could fairly be called) a dish in the catalogue
SKIP = set("""apple_pie beet_salad caesar_salad caprese_salad greek_salad seaweed_salad carrot_cake cheesecake chocolate_cake
red_velvet_cake strawberry_shortcake tiramisu cup_cakes chicken_wings dumplings gyoza ravioli samosa beignets french_fries
poutine fish_and_chips hamburger hot_dog pizza pancakes macaroni_and_cheese spaghetti_bolognese spaghetti_carbonara
clam_chowder french_onion_soup hot_and_sour_soup lobster_bisque miso_soup""".split())


def get(u):
    for wait in (5, 15, 30, 60, 120, 0):  # the API answers 429 when called too often
        try:
            return urllib.request.urlopen(u, timeout=60).read()
        except OSError as e:
            err = e
            time.sleep(wait)
    raise err


def fetch(job):
    path, url = job
    data = get(url)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", choices=list(SPLITS), default="validation")
    ap.add_argument("--per-class", type=int, default=6, help="at most 100, the API's page size")
    args = ap.parse_args()
    api = f"https://datasets-server.huggingface.co/rows?dataset=ethz%2Ffood101&config=default&split={args.split}"
    n = size = 0
    with ThreadPoolExecutor(8) as pool:
        for k in range(101):
            r = json.loads(get(f"{api}&offset={k * SPLITS[args.split] + 100}&length={args.per_class}"))
            names = r["features"][1]["type"]["names"]
            jobs = []
            for row in r["rows"]:
                c = names[row["row"]["label"]]
                if c in SKIP:
                    continue
                path = args.out / c / f"{row['row_idx']}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                n += 1
                if not path.exists():
                    jobs.append((path, row["row"]["image"]["src"]))
            size += sum(pool.map(fetch, jobs))
            print(f"{k + 1}/101 classes, {n} photos, {size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
