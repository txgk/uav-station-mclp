"""Run all computational experiments and store raw results in results/.

Usage: python src/experiments.py --incidents data/processed/incidents.csv [--stage all]

Every solver call is cached in results/runs.json, so an interrupted run resumes.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import config as C
import core
from replay import replay

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RUNS = RES / "runs.json"

P_MAIN = (5, 10, 15, 20, 25, 30, 35, 40)
P_SIDE = (5, 10, 20, 30, 40)
P_HIND = (10, 20, 30)
N_DRONES = (20, 30, 40)


def load_runs():
    return json.loads(RUNS.read_text()) if RUNS.exists() else {}


def save_runs(runs):
    RES.mkdir(exist_ok=True)
    RUNS.write_text(json.dumps(runs, indent=1))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Data:
    def __init__(self, path):
        df = core.load_incidents(path)
        self.df = df
        tr, te = df[df.split == "train"], df[df.split == "test"]
        self.train_all = tr
        self.dtr = tr[tr.demand == 1]
        self.dte = te[te.demand == 1].sort_values("ts")
        self.P_tr, self.W_tr = core.demand_points(self.dtr)
        self.P_te, self.W_te = core.demand_points(self.dte)
        self.sites = core.candidate_sites(tr)
        self.n = len(self.sites)
        self._inst = {}

    def inst(self, t_min, which="train"):
        key = (t_min, which)
        if key not in self._inst:
            r = C.radius_km(t_min)
            pts, w = (self.P_tr, self.W_tr) if which == "train" else (self.P_te, self.W_te)
            cov = core.cover_sets(pts, self.sites, r)
            covm, wm = core.merge_identical(cov, w)
            self._inst[key] = (covm, wm, int(w.sum()))
        return self._inst[key]

    def coverage(self, site_idx, t_min, which):
        pts, w = (self.P_tr, self.W_tr) if which == "train" else (self.P_te, self.W_te)
        return core.covered_weight(pts, w, self.sites[site_idx], C.radius_km(t_min)) / float(w.sum())


def stage_sweep(d, runs):
    """Heuristics and CP-SAT for every (T, p)."""
    plan = [(C.T_MAIN_MIN, p, C.CP_SAT_TIME_LIMIT_S) for p in P_MAIN]
    plan += [(t, p, 60.0) for t in C.T_LIMITS_MIN if t != C.T_MAIN_MIN for p in P_SIDE]
    for t_min, p, tl in plan:
        key = f"mclp_T{t_min}_p{p}"
        if key in runs:
            continue
        cov, w, tot = d.inst(t_min)
        t0 = time.perf_counter(); g = core.greedy(cov, w, d.n, p); tg = time.perf_counter() - t0
        t0 = time.perf_counter(); ls = core.interchange(cov, w, d.n, g["sites"]); tls = time.perf_counter() - t0
        t0 = time.perf_counter(); km = core.kmeans_sites(d.P_tr, d.W_tr, d.sites, p); tkm = time.perf_counter() - t0
        km_obj = core.objective_of(cov, w, km["sites"])
        cp = core.solve_mclp_cpsat(cov, w, d.n, p, time_limit=tl, hint=ls["sites"])
        assert core.objective_of(cov, w, cp["sites"]) == cp["objective"]
        rec = {
            "T_min": t_min, "R_km": C.radius_km(t_min), "p": p, "total_weight": tot,
            "n_points": len(cov), "n_sites": d.n, "time_limit_s": tl,
            "greedy": {"objective": g["objective"], "time_s": tg, "sites": g["sites"]},
            "interchange": {"objective": ls["objective"], "time_s": tg + tls, "sites": ls["sites"]},
            "kmeans": {"objective": km_obj, "time_s": tkm, "sites": km["sites"]},
            "cpsat": cp,
        }
        for name in ("greedy", "interchange", "kmeans", "cpsat"):
            s = rec[name]["sites"]
            rec[name]["train_cov"] = d.coverage(s, t_min, "train")
            rec[name]["test_cov"] = d.coverage(s, t_min, "test")
        runs[key] = rec
        save_runs(runs)
        log(key, "greedy", g["objective"], "interch", ls["objective"], "kmeans", km_obj,
            "cpsat", cp["objective"], "bound", cp["bound"], cp["status"], f'{cp["time_s"]:.1f}s',
            "train", f'{rec["cpsat"]["train_cov"]:.4f}', "test", f'{rec["cpsat"]["test_cov"]:.4f}')


def stage_checks(d, runs):
    """Independent optimum check with HiGHS and the default CP-SAT portfolio."""
    cov, w, tot = d.inst(C.T_MAIN_MIN)
    for p, tl in ((5, 120.0), (10, 120.0), (30, 120.0)):
        key = f"highs_T{C.T_MAIN_MIN}_p{p}"
        if key in runs:
            continue
        h = core.solve_mclp_highs(cov, w, d.n, p, time_limit=tl)
        runs[key] = {"p": p, "time_limit_s": tl, **h}
        save_runs(runs)
        log(key, h["status"], h["objective"], f'{h["time_s"]:.1f}s')
    key = f"default_portfolio_T{C.T_MAIN_MIN}_p10"
    if key not in runs:
        ls = runs[f"mclp_T{C.T_MAIN_MIN}_p10"]["interchange"]["sites"]
        r = core.solve_mclp_cpsat(cov, w, d.n, 10, time_limit=120.0, hint=ls, default_portfolio=True)
        runs[key] = r
        save_runs(runs)
        log(key, r["status"], r["objective"], "bound", r["bound"], f'{r["time_s"]:.1f}s')


def stage_lp(d, runs):
    """Upper bound from the linear relaxation for the main arrival-time limit."""
    cov, w, tot = d.inst(C.T_MAIN_MIN)
    for p in P_MAIN:
        key = f"lp_T{C.T_MAIN_MIN}_p{p}"
        if key in runs:
            continue
        runs[key] = {"p": p, **core.lp_bound(cov, w, d.n, p)}
        save_runs(runs)
        log(key, runs[key])


def stage_hindsight(d, runs):
    """Placement fitted on the test period itself: the upper reference for the hold-out."""
    cov, w, tot = d.inst(C.T_MAIN_MIN, "test")
    for p in P_HIND:
        key = f"hindsight_T{C.T_MAIN_MIN}_p{p}"
        if key in runs:
            continue
        g = core.greedy(cov, w, d.n, p)
        ls = core.interchange(cov, w, d.n, g["sites"])
        cp = core.solve_mclp_cpsat(cov, w, d.n, p, hint=ls["sites"])
        cp["test_cov"] = d.coverage(cp["sites"], C.T_MAIN_MIN, "test")
        cp["bound_cov"] = cp["bound"] / tot
        runs[key] = cp
        save_runs(runs)
        log(key, cp["status"], cp["objective"], "bound", cp["bound"], "test", f'{cp["test_cov"]:.4f}')


def repeat_share(d, window_s):
    """Share of training reports that repeat an earlier report within
    SAME_EVENT_KM during the preceding window: they start no new flight."""
    from scipy.spatial import cKDTree
    dd = d.dtr.sort_values("ts")
    t = (dd.ts - dd.ts.min()).dt.total_seconds().to_numpy()
    xy = dd[["x_km", "y_km"]].to_numpy(float)
    rep = 0
    for i, nb in enumerate(cKDTree(xy).query_ball_point(xy, r=C.SAME_EVENT_KM)):
        if any(j < i and t[i] - t[j] <= window_s for j in nb):
            rep += 1
    return rep / len(dd)


def busy_probability(d, sites_idx, n_drones, t_min):
    """Mean share of time a drone is busy, estimated on the training period."""
    from scipy.spatial import cKDTree
    r = C.radius_km(t_min)
    dist, _ = cKDTree(d.sites[sites_idx]).query(d.P_tr, k=1)
    ok = dist <= r + 1e-9
    w = d.W_tr
    share = w[ok].sum() / w.sum()
    d_mean = float((dist[ok] * w[ok]).sum() / w[ok].sum())
    span = (d.dtr.ts.max() - d.dtr.ts.min()).total_seconds()
    lam = len(d.dtr) / span
    fly = d_mean * 1000.0 / C.SPEED_MS
    busy = C.LAUNCH_S + 2.0 * fly + C.T_SCENE_S + C.T_TURN_S
    rho = repeat_share(d, C.LAUNCH_S + fly + C.T_SCENE_S)
    load = lam * (1.0 - rho) * share * busy
    return {"lambda_per_h": lam * 3600.0, "share_covered": float(share), "mean_dist_km": d_mean,
            "mean_busy_s": busy, "repeat_share": rho, "offered_load": load,
            "q": float(load / n_drones)}


def stage_mexclp(d, runs):
    cov, w, tot = d.inst(C.T_MAIN_MIN)
    for n in N_DRONES:
        key = f"mexclp_T{C.T_MAIN_MIN}_n{n}"
        if key in runs:
            continue
        base = runs[f"mclp_T{C.T_MAIN_MIN}_p{n}"]["cpsat"]["sites"]
        bp = busy_probability(d, base, n, C.T_MAIN_MIN)
        q = round(bp["q"], 3)
        hint = core.greedy_expected(cov, w, d.n, n, q)
        r = core.solve_mexclp_cpsat(cov, w, d.n, n, q, hint=hint)
        alloc = {int(k): int(v) for k, v in r["alloc"].items()}
        sites = sorted(alloc)
        rec = {
            "n_drones": n, "q": q, "busy_model": bp, **r,
            "alloc": {str(k): v for k, v in alloc.items()},
            "n_sites_used": len(sites),
            "greedy_expected": core.expected_objective(cov, w, hint, q) / tot,
            "expected_cov_model": core.expected_objective(cov, w, alloc, q) / tot,
            "expected_cov_of_mclp": core.expected_objective(cov, w, {j: 1 for j in base}, q) / tot,
            "train_cov": d.coverage(sites, C.T_MAIN_MIN, "train"),
            "test_cov": d.coverage(sites, C.T_MAIN_MIN, "test"),
        }
        runs[key] = rec
        save_runs(runs)
        log(key, r["status"], "q", q, "sites", len(sites), "expected", f'{rec["expected_cov_model"]:.4f}',
            "mclp expected", f'{rec["expected_cov_of_mclp"]:.4f}', "nominal test", f'{rec["test_cov"]:.4f}')


def stage_replay(d, runs):
    ts = (d.dte.ts - d.dte.ts.min()).dt.total_seconds().to_numpy()
    xy = d.dte[["x_km", "y_km"]].to_numpy(float)
    r = C.radius_km(C.T_MAIN_MIN)
    out = {}
    for n in N_DRONES:
        base = runs[f"mclp_T{C.T_MAIN_MIN}_p{n}"]["cpsat"]["sites"]
        mex = {int(k): v for k, v in runs[f"mexclp_T{C.T_MAIN_MIN}_n{n}"]["alloc"].items()}
        plans = {
            "mclp": (base, [1] * len(base)),
            "mexclp": (sorted(mex), [mex[j] for j in sorted(mex)]),
        }
        for turn in (300.0, C.T_TURN_S, 2400.0):
            for name, (idx, cnt) in plans.items():
                res = replay(ts, xy, d.sites[idx], np.array(cnt), r, turn_s=turn)
                res.pop("flights"); res.pop("lost_at")
                out[f"{name}_n{n}_turn{int(turn)}"] = {"plan": name, "n_drones": n, "turn_s": turn,
                                                       "n_sites": len(idx), **res}
                log("replay", name, n, int(turn), "nominal", f'{res["nominal"]:.4f}',
                    "effective", f'{res["effective"]:.4f}', "busy", f'{res["mean_busy_fraction"]:.3f}')
    runs["replay"] = out
    save_runs(runs)


def stage_diagnostics(d, runs):
    """Why the loss exceeds the average busy fraction (maximal covering plan, 30 drones)."""
    from scipy.spatial import cKDTree
    n = 30
    ts = (d.dte.ts - d.dte.ts.min()).dt.total_seconds().to_numpy()
    xy = d.dte[["x_km", "y_km"]].to_numpy(float)
    hours = d.dte.ts.dt.hour.to_numpy()
    r = C.radius_km(C.T_MAIN_MIN)
    idx = runs[f"mclp_T{C.T_MAIN_MIN}_p{n}"]["cpsat"]["sites"]
    st = d.sites[idx]
    res = replay(ts, xy, st, np.ones(len(idx), dtype=int), r)
    flights = np.array(res["flights"]); lost = np.array(res["lost_at"])
    span = ts[-1] - ts[0]
    dist, near = cKDTree(st).query(xy, k=1)
    inr = dist <= r + 1e-9
    per_station_reports = np.bincount(near[inr], minlength=len(idx))
    busy_frac = flights * runs[f"mexclp_T{C.T_MAIN_MIN}_n{n}"]["busy_model"]["mean_busy_s"] / span
    order = np.argsort(-per_station_reports)
    top = order[: n // 3]
    in_range_new = res["served"] + res["lost_busy"]
    # hourly counts of test reports: dispersion
    hcount = np.bincount((ts // 3600).astype(int))
    day = (hours >= 8) & (hours < 20)
    # replay again to split losses by hour band
    def loss_share(mask):
        r2 = replay(ts[mask], xy[mask], st, np.ones(len(idx), dtype=int), r)
        return r2["lost_busy"] / max(1, r2["served"] + r2["lost_busy"])
    out = {
        "n_drones": n,
        "loss_share_in_range": res["lost_busy"] / in_range_new,
        "mean_busy_fraction": res["mean_busy_fraction"],
        "report_weighted_busy_fraction": float((per_station_reports * busy_frac).sum() / per_station_reports.sum()),
        "top_third_share_of_reports": float(per_station_reports[top].sum() / per_station_reports.sum()),
        "top_third_share_of_losses": float(lost[top].sum() / max(1, lost.sum())),
        "flights_per_station_min": int(flights.min()), "flights_per_station_max": int(flights.max()),
        "flights_per_station_median": float(np.median(flights)),
        "hourly_mean": float(hcount.mean()), "hourly_dispersion_index": float(hcount.var() / hcount.mean()),
        "share_reports_8_to_20h": float(day.mean()),
        "loss_share_day_only": loss_share(day), "loss_share_night_only": loss_share(~day),
    }
    runs["diagnostics"] = out
    save_runs(runs)
    for k, v in out.items():
        log("diag", k, round(v, 4) if isinstance(v, float) else v)


def stage_lattice(d, runs):
    """Sensitivity of coverage to the lattice step (interchange heuristic)."""
    if "lattice" in runs:
        return
    out = {}
    r = C.radius_km(C.T_MAIN_MIN)
    for step in (0.5, 1.0, 2.0):
        sites = core.candidate_sites(d.train_all, step)
        cov = core.cover_sets(d.P_tr, sites, r)
        covm, wm = core.merge_identical(cov, d.W_tr)
        for p in (10, 20, 30):
            g = core.greedy(covm, wm, len(sites), p)
            ls = core.interchange(covm, wm, len(sites), g["sites"])
            out[f"step{step}_p{p}"] = {"step_km": step, "p": p, "n_sites": len(sites),
                                       "train_cov": ls["objective"] / float(d.W_tr.sum())}
            log("lattice", step, p, len(sites), f'{out[f"step{step}_p{p}"]["train_cov"]:.4f}')
    runs["lattice"] = out
    save_runs(runs)


STAGES = {"sweep": stage_sweep, "checks": stage_checks, "hindsight": stage_hindsight,
          "mexclp": stage_mexclp, "replay": stage_replay, "lattice": stage_lattice,
          "diagnostics": stage_diagnostics, "lp": stage_lp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--incidents", required=True)
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    d = Data(a.incidents)
    runs = load_runs()
    runs["instance"] = {
        "n_candidate_sites": d.n,
        "train_points": int(len(d.P_tr)), "train_weight": int(d.W_tr.sum()),
        "test_points": int(len(d.P_te)), "test_weight": int(d.W_te.sum()),
        "radius_km": {str(t): C.radius_km(t) for t in C.T_LIMITS_MIN},
        "merged_points": {str(t): len(d.inst(t)[0]) for t in C.T_LIMITS_MIN},
        "mean_sites_in_range": {str(t): float(np.mean([len(s) for s in d.inst(t)[0]]))
                                for t in C.T_LIMITS_MIN},
    }
    save_runs(runs)
    order = ["sweep", "lp", "lattice", "mexclp", "replay", "diagnostics", "checks", "hindsight"]
    todo = order if a.stage == "all" else a.stage.split(",")
    for s in todo:
        log("== stage", s)
        STAGES[s](d, runs)
    log("done")


if __name__ == "__main__":
    main()
