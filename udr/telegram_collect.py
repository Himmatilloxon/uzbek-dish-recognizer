"""Collect food photos and captions from Telegram channels.

Two modes, same output format:

  public   No login. Reads the public web preview https://t.me/s/<channel>. Works for any public
           channel; gives photos and video thumbnails (not full videos).

               python -m udr.telegram_collect public --max-posts 2000

  account  Uses your own Telegram account through the official API (Telethon). Needed only for
           private channels you are a member of, or for full-resolution originals.
           Get api_id / api_hash at https://my.telegram.org -> "API development tools", then:

               $env:TG_API_ID = "123456"; $env:TG_API_HASH = "abcdef..."
               python -m udr.telegram_collect account --max-posts 2000

           The first run asks for your phone number and the login code Telegram sends you. The
           session is stored in data/telegram/udr.session; keep that file private.

Channels are read from channels.txt (one @username or t.me link per line, # for comments).

Output:  data/telegram/raw/<channel>/<post id>_<n>.jpg
         data/telegram/raw/<channel>/posts.jsonl   {"post": id, "date": ..., "text": caption, "files": [...]}
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from .common import ROOT, TELEGRAM_DIR

RAW = TELEGRAM_DIR / "raw"
UA = {"User-Agent": "Mozilla/5.0 (compatible; dish-dataset-collector)"}


def read_channels(path: Path) -> list[str]:
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            names.append(re.sub(r"^(https?://)?(t\.me/)?(s/)?@?", "", line).strip("/"))
    return names


class PostLog:
    """Append-only posts.jsonl with resume support."""

    def __init__(self, channel: str):
        self.dir = RAW / channel
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "posts.jsonl"
        self.posts = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.posts[rec["post"]] = rec

    def add(self, post: int, date: str, text: str, files: list[str]):
        rec = {"post": post, "date": date, "text": text, "files": files}
        self.posts[post] = rec
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- public preview

def collect_public(channel: str, max_posts: int, delay: float):
    import requests
    from bs4 import BeautifulSoup

    log = PostLog(channel)
    session = requests.Session()
    session.headers.update(UA)
    before, seen, new = None, 0, 0
    while seen < max_posts:
        r = session.get(f"https://t.me/s/{channel}", params={"before": before} if before else None, timeout=30)
        r.raise_for_status()
        messages = BeautifulSoup(r.text, "html.parser").select("div.tgme_widget_message[data-post]")
        if not messages:
            if before is None:
                print(f"  {channel}: no posts visible (private channel, wrong name, or preview disabled)")
            break
        ids = []
        for m in messages:
            post = int(m["data-post"].split("/")[-1])
            ids.append(post)
            seen += 1
            if post in log.posts:
                continue
            urls = []
            for el in m.select("a.tgme_widget_message_photo_wrap, i.tgme_widget_message_video_thumb"):
                hit = re.search(r"background-image:url\('([^']+)'\)", el.get("style", ""))
                if hit:
                    urls.append(hit.group(1))
            text_el = m.select_one("div.tgme_widget_message_text")
            time_el = m.select_one("time[datetime]")
            files = []
            for n, url in enumerate(dict.fromkeys(urls)):
                name = f"{post}_{n}.jpg"
                try:
                    img = session.get(url, timeout=60)
                    img.raise_for_status()
                    (log.dir / name).write_bytes(img.content)
                    files.append(name)
                except requests.RequestException as e:
                    print(f"  {channel}/{post}: image download failed: {e}")
            log.add(post, time_el["datetime"] if time_el else "", text_el.get_text("\n") if text_el else "", files)
            new += len(files)
        if min(ids) <= 1 or min(ids) == before:
            break
        before = min(ids)
        time.sleep(delay)
    print(f"  {channel}: {seen} posts scanned, {new} new images")


# ----------------------------------------------------------------------------- own account

async def collect_account(channels: list[str], max_posts: int):
    from telethon import TelegramClient
    from telethon.tl.types import MessageMediaDocument, MessageMediaPhoto

    client = TelegramClient(str(TELEGRAM_DIR / "udr"), int(os.environ["TG_API_ID"]), os.environ["TG_API_HASH"])
    await client.start()  # prompts for phone + code on first run
    for channel in channels:
        log = PostLog(channel)
        captions: dict[int, str] = {}  # album id -> caption (only one message of an album carries it)
        pending = []
        new = 0
        async for msg in client.iter_messages(channel, limit=max_posts):
            if msg.grouped_id and msg.message:
                captions[msg.grouped_id] = msg.message
            if msg.id in log.posts or not isinstance(msg.media, (MessageMediaPhoto, MessageMediaDocument)):
                continue
            name = f"{msg.id}_0.jpg"
            if isinstance(msg.media, MessageMediaPhoto):
                await client.download_media(msg, file=str(log.dir / name))
            elif msg.video and msg.video.thumbs:
                await client.download_media(msg, file=str(log.dir / name), thumb=-1)  # largest thumbnail
            else:
                continue
            pending.append((msg.id, msg.date.isoformat(), msg.message or "", msg.grouped_id, name))
            new += 1
        for post, date, text, group, name in pending:
            log.add(post, date, text or captions.get(group, ""), [name])
        print(f"  {channel}: {new} new images")
    await client.disconnect()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["public", "account"])
    ap.add_argument("--channels", type=Path, default=ROOT / "channels.txt")
    ap.add_argument("--max-posts", type=int, default=1000, help="newest N posts per channel")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between page requests (public mode)")
    args = ap.parse_args()

    channels = read_channels(args.channels)
    if not channels:
        raise SystemExit(f"No channels listed in {args.channels}")
    print(f"{len(channels)} channels -> {RAW}")
    if args.mode == "public":
        for ch in channels:
            collect_public(ch, args.max_posts, args.delay)
    else:
        if not (os.environ.get("TG_API_ID") and os.environ.get("TG_API_HASH")):
            raise SystemExit("Set TG_API_ID and TG_API_HASH first (see the module docstring).")
        import asyncio
        asyncio.run(collect_account(channels, args.max_posts))


if __name__ == "__main__":
    main()
