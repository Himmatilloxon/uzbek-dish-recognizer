"""Rebuild the YouTube frames listed in shared_data/youtube_frames.csv.

    pip install yt-dlp opencv-python-headless
    python scripts/rebuild_youtube_frames.py                  # -> data/extra/<dish>/yt_<id>_<s>.jpg
    python scripts/rebuild_youtube_frames.py --out my_frames

The frames themselves are not shared (the videos belong to their authors). Each video is
downloaded once at <= 480p (video only), the listed seconds are saved as JPEG (longest side
640 px) and the video is deleted. Videos that were removed or need sign-in are skipped.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "shared_data" / "youtube_frames.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "extra")
    args = ap.parse_args()

    videos = defaultdict(list)  # video url -> [(dish, second)]
    with args.csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            videos[r["video_url"]].append((r["dish"], int(r["timestamp_s"])))

    saved = failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for k, (url, frames) in enumerate(videos.items(), 1):
            vid = url.split("v=")[-1]
            todo = [(d, s) for d, s in frames if not (args.out / d / f"yt_{vid}_{s}.jpg").exists()]
            if not todo:
                continue
            path = Path(tmp) / f"{vid}.mp4"
            cmd = [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f",
                   "134/135/133/18/best[height<=480][ext=mp4]", "-o", str(path), url]
            if subprocess.run(cmd).returncode != 0 or not path.exists():
                print(f"[{k}/{len(videos)}] skipped {url}")
                failed += 1
                continue
            cap = cv2.VideoCapture(str(path))
            for dish, s in todo:
                cap.set(cv2.CAP_PROP_POS_MSEC, s * 1000)
                ok, frame = cap.read()
                if not ok:
                    continue
                h, w = frame.shape[:2]
                scale = 640 / max(h, w)
                if scale < 1:
                    frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
                dst = args.out / dish / f"yt_{vid}_{s}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                saved += 1
            cap.release()
            path.unlink(missing_ok=True)
            print(f"[{k}/{len(videos)}] {url}: {len(todo)} frames")
    print(f"saved {saved} frames to {args.out}; {failed} videos unavailable")


if __name__ == "__main__":
    main()
