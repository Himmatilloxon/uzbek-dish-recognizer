"""Rebuild the YouTube frames listed in shared_data/youtube_frames.csv.

    pip install yt-dlp opencv-python-headless
    python scripts/rebuild_youtube_frames.py                  # -> data/extra/<dish>/yt_<id>_<s>.jpg
    python scripts/rebuild_youtube_frames.py --out my_frames

The frames themselves are not shared (the videos belong to their authors). Each video is
downloaded whole at 360p, video only (about 1.6 GB for the whole list, so use Wi-Fi or run it
on Kaggle), its frames are saved as JPEG (longest side 640 px) and the video is deleted at once.
Downloading only the needed seconds looks cheaper but YouTube throttles those requests to about
2 minutes a frame. YouTube sometimes refuses a video for a while (HTTP Error 403, common from
cloud machines), so failed videos are retried in later passes (--passes, 2 minutes apart). Videos
that were removed or need sign-in are skipped. Run it again to resume.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "134/18/243/best[height<=480]"  # h264 360p first: every listed video has it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "shared_data" / "youtube_frames.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "extra")
    ap.add_argument("--passes", type=int, default=3, help="tries per failed video")
    ap.add_argument("--wait", type=int, default=120, help="seconds between passes")
    args = ap.parse_args()

    videos = defaultdict(list)  # video url -> [(dish, second)]
    with args.csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            videos[r["video_url"]].append((r["dish"], int(r["timestamp_s"])))

    saved = failed = 0
    for p in range(1, args.passes + 1):
        if p > 1:
            if not failed:
                break
            print(f"pass {p}/{args.passes}: retrying {failed} videos in {args.wait} s", flush=True)
            time.sleep(args.wait)
        saved_now, failed = run_pass(videos, args.out)
        saved += saved_now
    print(f"saved {saved} frames to {args.out}; {failed} videos unavailable")


def run_pass(videos: dict, out: Path) -> tuple[int, int]:
    """Fetch every listed frame that is not saved yet; return (frames saved, videos that failed)."""
    saved = failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for k, (url, frames) in enumerate(videos.items(), 1):
            vid = url.split("v=")[-1]
            todo = [(d, s) for d, s in frames if not (out / d / f"yt_{vid}_{s}.jpg").exists()]
            if not todo:
                continue
            subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f", FORMAT,
                            "-o", str(Path(tmp) / f"{vid}.%(ext)s"), url])
            files = list(Path(tmp).glob(f"{vid}.*"))
            if not files:
                print(f"[{k}/{len(videos)}] skipped {url}", flush=True)
                failed += 1
                continue
            n = 0
            cap = cv2.VideoCapture(str(files[0]))
            for dish, s in todo:
                cap.set(cv2.CAP_PROP_POS_MSEC, s * 1000)
                ok, frame = cap.read()
                if not ok:
                    continue
                h, w = frame.shape[:2]
                scale = 640 / max(h, w)
                if scale < 1:
                    frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
                dst = out / dish / f"yt_{vid}_{s}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                saved += 1
                n += 1
            cap.release()
            for f in files:
                f.unlink(missing_ok=True)
            print(f"[{k}/{len(videos)}] {url}: {n}/{len(todo)} frames", flush=True)
    return saved, failed


if __name__ == "__main__":
    main()
