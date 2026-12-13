"""Event-by-event replay of the report stream against a set of stations.

A drone is sent from the nearest station within the coverage radius that has a
free drone. After dispatch the drone is busy for

    t_busy = t_launch + 2 d / v + t_scene + t_turn,

where d is the distance to the incident. A report that arrives within
SAME_EVENT_KM of a point where a drone is en route or hovering describes the
same event: the drone on the scene verifies it and no new flight starts. If
every drone in range is busy, the report is lost for aerial verification
(ground units still respond).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.spatial import cKDTree

import config as C


def replay(ts_s, xy, station_xy, station_n, radius_km,
           speed_ms=C.SPEED_MS, launch_s=C.LAUNCH_S,
           scene_s=C.T_SCENE_S, turn_s=C.T_TURN_S, same_km=C.SAME_EVENT_KM):
    """ts_s: report times in seconds (sorted); xy: report coordinates (km);
    station_xy: (m, 2) coordinates; station_n: drones per station."""
    m = len(station_xy)
    free = [np.zeros(int(k)) for k in station_n]      # time when each drone is free
    tree = cKDTree(station_xy)
    served = same = busy = out = 0
    flights = np.zeros(m, dtype=np.int64)
    lost_at = np.zeros(m, dtype=np.int64)
    busy_time = np.zeros(m)
    arrive = []
    active = []                                       # (x, y, time the drone leaves the scene)
    near = tree.query_ball_point(xy, r=radius_km + 1e-9)
    for t, p, cand in zip(ts_s, xy, near):
        active = [a for a in active if a[2] >= t]
        if any(np.hypot(a[0] - p[0], a[1] - p[1]) <= same_km for a in active):
            same += 1
            continue
        if not cand:
            out += 1
            continue
        d = np.hypot(station_xy[cand, 0] - p[0], station_xy[cand, 1] - p[1])
        order = np.argsort(d, kind="stable")
        done = False
        for o in order:
            j = cand[o]
            f = free[j]
            k = int(np.argmin(f))
            if f[k] <= t:
                fly = d[o] * 1000.0 / speed_ms
                dur = launch_s + 2.0 * fly + scene_s + turn_s
                f[k] = t + dur
                flights[j] += 1
                busy_time[j] += dur
                arrive.append(launch_s + fly)
                active.append((p[0], p[1], t + launch_s + fly + scene_s))
                served += 1
                done = True
                break
        if not done:
            busy += 1
            lost_at[cand[order[0]]] += 1
    n = len(ts_s)
    span = float(ts_s[-1] - ts_s[0]) if n > 1 else 1.0
    n_drones = int(np.sum(station_n))
    return {
        "n": n,
        "served": served,
        "same_event": same,
        "lost_busy": busy,
        "out_of_range": out,
        "effective": (served + same) / n,
        "nominal": (n - out) / n,
        "mean_busy_fraction": float(busy_time.sum() / (span * n_drones)),
        "max_station_busy_fraction": float(np.max(busy_time / (span * np.maximum(station_n, 1)))),
        "mean_arrival_s": float(np.mean(arrive)) if arrive else float("nan"),
        "flights": flights.tolist(),
        "lost_at": lost_at.tolist(),
    }
