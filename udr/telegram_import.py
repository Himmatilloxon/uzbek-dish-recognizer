"""Import a Telegram Desktop chat export (HTML) into the same layout udr.telegram_collect writes.

Use this for private channels: in Telegram Desktop open the channel, "..." -> "Export chat
history", tick Photos, format HTML, and put the exported folder into data/telegram/.

    python -m udr.telegram_import                      # every data/telegram/<folder>/messages.html
    python -m udr.telegram_import path/to/ChatExport   # specific export folders

Output:  data/telegram/raw/<export folder name>/<message id>_0.jpg   (hard link, no extra disk space)
         data/telegram/raw/<export folder name>/posts.jsonl

Photos of one album are separate messages in the export and only one of them carries the caption,
so messages sent within a few seconds of each other share the caption.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

from bs4 import BeautifulSoup

from .common import TELEGRAM_DIR
from .telegram_collect import RAW, PostLog

ALBUM_GAP_S = 3
SKIP_DIRS = {"raw", "labeled"}


def page_number(path: Path) -> int:
    hit = re.search(r"(\d+)$", path.stem)
    return int(hit.group(1)) if hit else 1


def parse_export(folder: Path) -> list[dict]:
    """One record per message that has a downloaded photo: {post, date, text, src}."""
    out = []
    for page in sorted(folder.glob("messages*.html"), key=page_number):
        soup = BeautifulSoup(page.read_text(encoding="utf-8"), "html.parser")
        for m in soup.select("div.message.default"):
            link = m.select_one("a.photo_wrap[href]")
            date_el = m.select_one("div.date[title]")
            if not link or not date_el:
                continue
            src = folder / link["href"]
            if not src.is_file():  # photo was not included in the export
                continue
            text_el = m.select_one("div.text")
            when = datetime.strptime(date_el["title"][:19], "%d.%m.%Y %H:%M:%S")
            out.append({"post": int(m["id"].removeprefix("message")), "when": when, "src": src,
                        "text": text_el.get_text("\n").strip() if text_el else ""})
    return out


def share_album_captions(msgs: list[dict]):
    group: list[dict] = []
    for m in msgs + [None]:
        if m is not None and group and (m["when"] - group[-1]["when"]).total_seconds() <= ALBUM_GAP_S:
            group.append(m)
            continue
        caption = next((g["text"] for g in group if g["text"]), "")
        for g in group:
            g["text"] = g["text"] or caption
        group = [m]


def import_export(folder: Path):
    msgs = parse_export(folder)
    share_album_captions(msgs)
    log = PostLog(folder.name)
    new = 0
    for m in msgs:
        if m["post"] in log.posts:
            continue
        name = f"{m['post']}_0.jpg"
        dest = log.dir / name
        if not dest.exists():
            try:
                os.link(m["src"], dest)
            except OSError:  # different drive or filesystem without hard links
                shutil.copy2(m["src"], dest)
        log.add(m["post"], m["when"].isoformat(), m["text"], [name])
        new += 1
    captioned = sum(bool(m["text"]) for m in msgs)
    print(f"  {folder.name}: {len(msgs)} photos ({captioned} with a caption), {new} new -> {log.dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", type=Path, help="export folders (default: all under data/telegram)")
    args = ap.parse_args()
    folders = args.folders or sorted(p for p in TELEGRAM_DIR.iterdir()
                                     if p.is_dir() and p.name not in SKIP_DIRS and (p / "messages.html").exists())
    if not folders:
        raise SystemExit(f"No export folders with messages.html found in {TELEGRAM_DIR}")
    print(f"{len(folders)} exports -> {RAW}")
    for folder in folders:
        import_export(folder)


if __name__ == "__main__":
    main()
