"""Instances, exact models and heuristics for station placement."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import config as C


# --------------------------------------------------------------------------- #
# data and instances
# --------------------------------------------------------------------------- #
def load_incidents(path):
    df = pd.read_csv(path, parse_dates=["ts"])
    return df


def demand_points(df):
    """Unique incident locations with integer weights (number of incidents)."""
    g = df.groupby(["x_km", "y_km"]).size().reset_index(name="w")
    return g[["x_km", "y_km"]].to_numpy(float), g["w"].to_numpy(np.int64)


def candidate_sites(df_train_all, step_km=C.LATTICE_KM):
    """Centres of lattice cells that received at least one call of any category
    during the training period. Such cells are built-up and reachable."""
    ix = np.floor(df_train_all.x_km.to_numpy() / step_km).astype(int)
    iy = np.floor(df_train_all.y_km.to_numpy() / step_km).astype(int)
    cells = np.unique(np.stack([ix, iy], axis=1), axis=0)
    return (cells + 0.5) * step_km


def cover_sets(points, sites, radius_km):
    """For every demand point, the sorted list of sites within the radius."""
    tree = cKDTree(sites)
    return [sorted(n) for n in tree.query_ball_point(points, r=radius_km)]


def merge_identical(cov, w):
    """Demand points with the same cover set are interchangeable: merge them."""
    acc = {}
    for s, wi in zip(cov, w):
        if s:
            k = tuple(s)
            acc[k] = acc.get(k, 0) + int(wi)
    keys = list(acc.keys())
    return [list(k) for k in keys], np.array([acc[k] for k in keys], dtype=np.int64)


def covered_weight(points, w, sites_xy, radius_km):
    """Weight of points within the radius of at least one open site."""
    if len(sites_xy) == 0:
        return 0
    d, _ = cKDTree(sites_xy).query(points, k=1)
    return int(w[d <= radius_km + 1e-9].sum())


# --------------------------------------------------------------------------- #
# exact models
# --------------------------------------------------------------------------- #
def _configure(solver, time_limit, workers, seed):
    """Two workers: an LP-driven one that tightens the bound by reduced-cost
    fixing and a restart-heavy one that improves the incumbent. Large
    neighbourhood search runs interleaved. The default two-worker portfolio
    leaves the bound at the trivial value on these instances."""
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.random_seed = int(seed)
    solver.parameters.subsolvers.extend(C.CP_SAT_SUBSOLVERS)


def solve_mclp_cpsat(cov, w, n_sites, p, time_limit=C.CP_SAT_TIME_LIMIT_S,
                     workers=C.CP_SAT_WORKERS, seed=C.SEED, hint=None, log=False,
                     default_portfolio=False):
    """Maximal covering location problem (Church and ReVelle, 1974) in CP-SAT.

    max sum_i w_i y_i   s.t.  y_i -> OR_{j in N_i} x_j,   sum_j x_j = p.
    """
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{j}") for j in range(n_sites)]
    y = [m.NewBoolVar(f"y{i}") for i in range(len(cov))]
    for i, s in enumerate(cov):
        m.AddBoolOr([x[j] for j in s] + [y[i].Not()])
    m.Add(sum(x) == p)
    m.Maximize(sum(int(wi) * yi for wi, yi in zip(w, y)))
    if hint is not None:
        hs = set(hint)
        for j in range(n_sites):
            m.AddHint(x[j], 1 if j in hs else 0)
        for i, s in enumerate(cov):
            m.AddHint(y[i], 1 if hs.intersection(s) else 0)
    s = cp_model.CpSolver()
    if default_portfolio:
        s.parameters.max_time_in_seconds = float(time_limit)
        s.parameters.num_workers = int(workers)
        s.parameters.random_seed = int(seed)
    else:
        _configure(s, time_limit, workers, seed)
    s.parameters.log_search_progress = bool(log)
    t = time.perf_counter()
    st = s.Solve(m)
    dt = time.perf_counter() - t
    chosen = [j for j in range(n_sites) if s.Value(x[j])]
    return {
        "status": s.StatusName(st),
        "objective": int(round(s.ObjectiveValue())),
        "bound": int(np.floor(s.BestObjectiveBound() + 1e-6)),
        "time_s": dt,
        "sites": chosen,
    }


def solve_mexclp_cpsat(cov, w, n_sites, n_drones, q, k_max=3, per_site_max=3,
                       time_limit=C.CP_SAT_TIME_LIMIT_S, workers=C.CP_SAT_WORKERS,
                       seed=C.SEED, hint=None, scale=1000):
    """Maximum expected covering location problem (Daskin, 1983) in CP-SAT.

    x_j in {0..per_site_max} drones at site j, y_ik = 1 if point i has at
    least k drones in range. The k-th drone adds w_i (1-q) q^(k-1), where q is
    the probability that a drone is busy.
    """
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    x = [m.NewIntVar(0, per_site_max, f"x{j}") for j in range(n_sites)]
    coef = [int(round(scale * (1.0 - q) * q ** k)) for k in range(k_max)]
    terms = []
    for i, s in enumerate(cov):
        ys = [m.NewBoolVar(f"y{i}_{k}") for k in range(k_max)]
        m.Add(sum(ys) <= sum(x[j] for j in s))
        for k in range(k_max - 1):
            m.AddImplication(ys[k + 1], ys[k])
        for k in range(k_max):
            terms.append(int(w[i]) * coef[k] * ys[k])
    m.Add(sum(x) == n_drones)
    m.Maximize(sum(terms))
    if hint is not None:
        for j in range(n_sites):
            m.AddHint(x[j], int(hint.get(j, 0)))
    s = cp_model.CpSolver()
    _configure(s, time_limit, workers, seed)
    t = time.perf_counter()
    st = s.Solve(m)
    dt = time.perf_counter() - t
    alloc = {j: int(s.Value(x[j])) for j in range(n_sites) if s.Value(x[j]) > 0}
    return {
        "status": s.StatusName(st),
        "objective": int(round(s.ObjectiveValue())),
        "bound": int(np.floor(s.BestObjectiveBound() + 1e-6)),
        "time_s": dt,
        "alloc": alloc,
        "coef": coef,
    }


def solve_mclp_highs(cov, w, n_sites, p, time_limit=C.CP_SAT_TIME_LIMIT_S):
    """Same MCLP solved by the HiGHS branch-and-cut code through SciPy.
    Used only as an independent check of the CP-SAT optimum."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix
    n_i = len(cov)
    rows, cols, vals = [], [], []
    for i, s in enumerate(cov):
        rows += [i] * (len(s) + 1)
        cols += list(s) + [n_sites + i]
        vals += [-1.0] * len(s) + [1.0]
    a_cov = csr_matrix((vals, (rows, cols)), shape=(n_i, n_sites + n_i))
    a_p = csr_matrix((np.ones(n_sites), (np.zeros(n_sites, int), np.arange(n_sites))),
                     shape=(1, n_sites + n_i))
    c = np.concatenate([np.zeros(n_sites), -np.asarray(w, float)])
    t = time.perf_counter()
    r = milp(c, constraints=[LinearConstraint(a_cov, -np.inf, 0.0),
                             LinearConstraint(a_p, p, p)],
             integrality=np.ones(n_sites + n_i), bounds=Bounds(0, 1),
             options={"time_limit": float(time_limit), "mip_rel_gap": 0.0})
    dt = time.perf_counter() - t
    return {
        "status": "OPTIMAL" if r.status == 0 else f"STATUS_{r.status}",
        "objective": int(round(-r.fun)) if r.x is not None else None,
        "time_s": dt,
        "sites": [j for j in range(n_sites) if r.x is not None and r.x[j] > 0.5],
    }


def lp_bound(cov, w, n_sites, p):
    """Linear relaxation of the MCLP solved by HiGHS: an upper bound that does
    not depend on the CP-SAT search."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    n_i = len(cov)
    rows, cols, vals = [], [], []
    for i, s in enumerate(cov):
        rows += [i] * (len(s) + 1)
        cols += list(s) + [n_sites + i]
        vals += [-1.0] * len(s) + [1.0]
    a_ub = csr_matrix((vals, (rows, cols)), shape=(n_i, n_sites + n_i))
    a_eq = csr_matrix((np.ones(n_sites), (np.zeros(n_sites, int), np.arange(n_sites))),
                      shape=(1, n_sites + n_i))
    c = np.concatenate([np.zeros(n_sites), -np.asarray(w, float)])
    t = time.perf_counter()
    r = linprog(c, A_ub=a_ub, b_ub=np.zeros(n_i), A_eq=a_eq, b_eq=[p], bounds=(0, 1), method="highs")
    x = r.x[:n_sites]
    return {"value": float(-r.fun), "bound": int(np.floor(-r.fun + 1e-6)),
            "fractional_sites": int(((x > 1e-6) & (x < 1 - 1e-6)).sum()),
            "time_s": time.perf_counter() - t}


# --------------------------------------------------------------------------- #
# heuristics
# --------------------------------------------------------------------------- #
def greedy(cov, w, n_sites, p):
    """Add the site with the largest newly covered weight, p times."""
    site_pts = [[] for _ in range(n_sites)]
    for i, s in enumerate(cov):
        for j in s:
            site_pts[j].append(i)
    site_pts = [np.array(a, dtype=np.int64) for a in site_pts]
    alive = np.ones(len(cov), dtype=bool)
    w = np.asarray(w)
    chosen, total = [], 0
    for _ in range(p):
        best_j, best_g = -1, -1
        for j in range(n_sites):
            if j in chosen or len(site_pts[j]) == 0:
                continue
            g = int(w[site_pts[j]][alive[site_pts[j]]].sum())
            if g > best_g:
                best_g, best_j = g, j
        if best_j < 0:
            break
        chosen.append(best_j)
        alive[site_pts[best_j]] = False
        total += best_g
    return {"objective": total, "sites": chosen}


def kmeans_sites(points, w, sites, p, seed=C.SEED):
    """Weighted k-means centroids snapped to the nearest free candidate site."""
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=p, n_init=10, random_state=seed)
    km.fit(points, sample_weight=w)
    tree = cKDTree(sites)
    chosen = []
    for c in km.cluster_centers_:
        _, idx = tree.query(c, k=min(len(sites), p + 1))
        for j in np.atleast_1d(idx):
            if int(j) not in chosen:
                chosen.append(int(j))
                break
    return {"sites": chosen}


def objective_of(cov, w, sites):
    ss = set(sites)
    return int(sum(int(wi) for s, wi in zip(cov, w) if ss.intersection(s)))


def _site_matrix(cov, n_sites):
    from scipy.sparse import csr_matrix
    rows, cols = [], []
    for i, s in enumerate(cov):
        rows += list(s)
        cols += [i] * len(s)
    return csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                      shape=(n_sites, len(cov)))


def interchange(cov, w, n_sites, start, max_pass=50):
    """Vertex substitution (Teitz and Bart): swap one open site for one closed
    site while the covered weight grows."""
    a = _site_matrix(cov, n_sites)
    w = np.asarray(w, dtype=np.float64)
    sol = list(start)
    c = np.asarray(a[sol].sum(axis=0)).ravel()
    for _ in range(max_pass):
        improved = False
        for pos in range(len(sol)):
            k = sol[pos]
            row_k = a[k].toarray().ravel()
            c2 = c - row_k
            open_pts = (c2 == 0)
            gain = a @ (w * open_pts)
            keep = gain[k]
            gain[sol] = -1.0
            j = int(np.argmax(gain))
            if gain[j] > keep + 1e-9:
                sol[pos] = j
                c = c2 + a[j].toarray().ravel()
                improved = True
        if not improved:
            break
    return {"objective": int(round(float(w[c > 0].sum()))), "sites": sol}


def greedy_expected(cov, w, n_sites, n_drones, q, per_site_max=3):
    """Greedy for the expected-coverage objective: each new drone goes where
    it adds the most expected covered weight, sum_i w_i (1-q) q^{c_i}."""
    a = _site_matrix(cov, n_sites)
    w = np.asarray(w, dtype=np.float64)
    c = np.zeros(len(cov))
    alloc = {}
    for _ in range(n_drones):
        gain = a @ (w * (1.0 - q) * np.power(q, c))
        for j, k in alloc.items():
            if k >= per_site_max:
                gain[j] = -1.0
        j = int(np.argmax(gain))
        alloc[j] = alloc.get(j, 0) + 1
        c += a[j].toarray().ravel()
    return alloc


def expected_objective(cov, w, alloc, q, k_max=3):
    """Expected covered weight with at most k_max drones counted per point."""
    tot = 0.0
    for s, wi in zip(cov, w):
        k = min(k_max, sum(alloc.get(j, 0) for j in s))
        tot += wi * (1.0 - q ** k)
    return tot
