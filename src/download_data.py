"""Download the reference snapshot of the 911 data set and verify its hash.

Usage: python src/download_data.py --out data/911.csv
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/911.csv")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        print("downloading", C.RAW_URL)
        urllib.request.urlretrieve(C.RAW_URL, out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    if digest != C.RAW_SHA256:
        sys.exit(f"hash mismatch: {digest} (expected {C.RAW_SHA256})")
    print("ok:", out, digest)


if __name__ == "__main__":
    main()
