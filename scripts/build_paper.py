"""Print docs/paper/paper.html to docs/paper/paper.pdf with headless Chrome (A4).

    python scripts/build_paper.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
html = ROOT / "docs" / "paper" / "paper.html"
pdf = html.with_suffix(".pdf")
candidates = [shutil.which("chrome"), shutil.which("google-chrome"), shutil.which("msedge"),
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
browser = next((c for c in candidates if c and Path(c).exists()), None)
if not browser:
    sys.exit("Chrome or Edge not found")
subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)
print("wrote", pdf)
