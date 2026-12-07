"""Sample Food-101 photos of dishes outside the catalogue, for udr.calibrate --unknown (about 17 MB).

    python scripts/fetch_unknown_food.py data/unknown_food

Takes 6 validation photos per class through the Hugging Face rows API, so the 5 GB dataset is not needed.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

out = Path(sys.argv[1])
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


B = "https://datasets-server.huggingface.co/rows?dataset=ethz%2Ffood101&config=default&split=validation&offset={}&length=6"
n = size = 0
for k in range(101):
    r = json.loads(get(B.format(k * 250 + 100)))
    names = r["features"][1]["type"]["names"]
    for row in r["rows"]:
        c = names[row["row"]["label"]]
        if c in SKIP:
            continue
        p = out / c / f"{row['row_idx']}.jpg"
        if not p.exists():
            b = get(row["row"]["image"]["src"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
            size += len(b)
        n += 1
print(n, "photos", len(list(out.iterdir())), "classes", round(size / 1e6, 1), "MB")
