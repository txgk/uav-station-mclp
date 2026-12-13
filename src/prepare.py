"""Clean the raw 911 file and write the incident table used by all experiments.

Usage: python src/prepare.py --raw data/911.csv --out data/processed/incidents.csv
"""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config as C


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def project(lat, lng):
    """Local equirectangular projection to kilometres."""
    x = np.radians(np.asarray(lng) - C.LNG0) * np.cos(np.radians(C.LAT0)) * C.EARTH_R_KM
    y = np.radians(np.asarray(lat) - C.LAT0) * C.EARTH_R_KM
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default=None)
    a = ap.parse_args()

    raw = Path(a.raw)
    digest = sha256(raw)
    if digest != C.RAW_SHA256:
        print(f"WARNING: raw file hash {digest} differs from the reference "
              f"{C.RAW_SHA256}; numbers may differ from the paper.")

    df = pd.read_csv(raw, usecols=["lat", "lng", "title", "timeStamp"])
    n_raw = len(df)
    df = df[df.lat.between(C.LAT_MIN, C.LAT_MAX) & df.lng.between(C.LNG_MIN, C.LNG_MAX)]
    n_box = len(df)
    df["cat"] = df.title.str.split(":").str[0].str.strip()
    df["ts"] = pd.to_datetime(df.timeStamp)

    # One incident = one (timestamp, location). The file holds one row per
    # dispatched service, so a crash may appear as EMS + Fire + Traffic rows.
    g = df.groupby(["ts", "lat", "lng"], sort=True)
    inc = g.agg(
        fire=("cat", lambda s: int((s == "Fire").any())),
        traffic=("cat", lambda s: int((s == "Traffic").any())),
        ems=("cat", lambda s: int((s == "EMS").any())),
        rows=("cat", "size"),
    ).reset_index()
    inc["x_km"], inc["y_km"] = project(inc.lat, inc.lng)
    inc["demand"] = ((inc.fire + inc.traffic) > 0).astype(int)
    inc["split"] = np.where(inc.ts < pd.Timestamp(C.SPLIT_DATE), "train", "test")
    inc = inc.sort_values("ts").reset_index(drop=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inc[["ts", "x_km", "y_km", "fire", "traffic", "ems", "demand", "split"]].to_csv(
        out, index=False, float_format="%.4f")

    d = inc[inc.demand == 1]
    days = lambda s: (s.ts.max() - s.ts.min()).total_seconds() / 86400.0
    summ = {
        "raw_rows": n_raw,
        "rows_in_box": n_box,
        "incidents_all": len(inc),
        "incidents_demand": len(d),
        "demand_train": int((d.split == "train").sum()),
        "demand_test": int((d.split == "test").sum()),
        "first_ts": str(inc.ts.min()),
        "last_ts": str(inc.ts.max()),
        "train_days": round(days(d[d.split == "train"]), 2),
        "test_days": round(days(d[d.split == "test"]), 2),
        "demand_fire": int(d.fire.sum()),
        "demand_traffic": int(d.traffic.sum()),
        "unique_locations_train": int(d[d.split == "train"][["x_km", "y_km"]].drop_duplicates().shape[0]),
        "unique_locations_test": int(d[d.split == "test"][["x_km", "y_km"]].drop_duplicates().shape[0]),
        "extent_x_km": [round(float(inc.x_km.min()), 2), round(float(inc.x_km.max()), 2)],
        "extent_y_km": [round(float(inc.y_km.min()), 2), round(float(inc.y_km.max()), 2)],
        "raw_sha256": digest,
    }
    for k, v in summ.items():
        print(f"{k}: {v}")
    if a.summary:
        import json
        Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(a.summary).write_text(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
