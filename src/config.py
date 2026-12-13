"""Shared parameters of the study. Every number used in the paper is defined here."""

# --- data cleaning -----------------------------------------------------------
# Bounding box of Montgomery County, PA with a small margin. Rows outside it are
# geocoding errors (19 of 99,492 in the reference file).
LAT_MIN, LAT_MAX = 39.95, 40.52
LNG_MIN, LNG_MAX = -75.78, -74.98

# Origin of the local equirectangular projection (km).
LAT0, LNG0 = 40.16, -75.32
EARTH_R_KM = 6371.0088

# Incident categories that a camera drone can verify from the air.
DEMAND_CATS = ("Fire", "Traffic")

# Chronological split: placement is fitted before this date, tested after it.
SPLIT_DATE = "2016-06-01"

# SHA-256 of the reference raw file (99,492 rows, 2015-12-10 .. 2016-08-24).
RAW_SHA256 = "865b9d887a3b68f3c6bdff018dd30b37e78d961be84edd4aedf711e45823c9a5"
RAW_URL = ("https://raw.githubusercontent.com/roheetnarayanan/911-Analysis/"
           "master/911.csv")

# --- drone and station model -------------------------------------------------
SPEED_MS = 15.0        # cruise speed, m/s
LAUNCH_S = 60.0        # dock opening, take-off and climb, s
T_LIMITS_MIN = (3, 5, 8)   # arrival-time limits T, min
T_MAIN_MIN = 5

LATTICE_KM = 1.0       # step of the candidate-site lattice, km

# --- replay of the call stream ----------------------------------------------
T_SCENE_S = 600.0      # hover over the incident, s
T_TURN_S = 1200.0      # battery recharge after return, s
SAME_EVENT_KM = 0.3    # a report this close to a drone's current target is the same event

# --- solver ------------------------------------------------------------------
CP_SAT_WORKERS = 2
CP_SAT_TIME_LIMIT_S = 120.0
CP_SAT_SUBSOLVERS = ("reduced_costs", "quick_restart")
SEED = 20261213


def radius_km(t_limit_min: float) -> float:
    """Coverage radius R = v (T - t0), km."""
    return SPEED_MS * (t_limit_min * 60.0 - LAUNCH_S) / 1000.0
