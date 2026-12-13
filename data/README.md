# Data

The study uses the open data set "Emergency – 911 Calls: Montgomery County, PA"
(M. Chirico, Kaggle, https://www.kaggle.com/datasets/mchirico/montcoalert).

The raw file is **not** stored in this repository. The paper was computed on an
early snapshot of the data set:

| Property | Value |
|---|---|
| Rows | 99,492 |
| Period | 2015-12-10 17:40:00 to 2016-08-24 11:17:02 |
| Columns | `lat, lng, desc, zip, title, timeStamp, twp, addr, e` |
| SHA-256 | `865b9d887a3b68f3c6bdff018dd30b37e78d961be84edd4aedf711e45823c9a5` |

`src/download_data.py` fetches a public copy of exactly this snapshot and checks
the hash. If the copy disappears, download `911.csv` from Kaggle and keep the
rows up to 2016-08-24 11:17:02; `src/prepare.py` prints a warning when the hash
differs.

`data/processed/incidents.csv` is produced by `src/prepare.py`.
