"""Turn results/runs.json into the tables of the paper and a flat summary.

Usage: python src/tables.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def pct(x, nd=2):
    return f"{100.0 * x:.{nd}f}"


def main():
    runs = json.loads((RES / "runs.json").read_text())
    t = C.T_MAIN_MIN
    ps = sorted(v["p"] for k, v in runs.items() if k.startswith(f"mclp_T{t}_p"))

    # Table 1: heuristics against CP-SAT on the training period.
    rows1 = []
    for p in ps:
        r = runs[f"mclp_T{t}_p{p}"]
        tot = r["total_weight"]
        cp = r["cpsat"]
        lp = runs.get(f"lp_T{t}_p{p}")
        # best upper bound: CP-SAT's own bound or the LP relaxation solved by HiGHS
        bound = min(cp["bound"], lp["bound"]) if lp else cp["bound"]
        gap = (bound - cp["objective"]) / bound
        rows1.append({
            "p": p,
            "greedy_pct": pct(r["greedy"]["objective"] / tot),
            "interchange_pct": pct(r["interchange"]["objective"] / tot),
            "kmeans_pct": pct(r["kmeans"]["objective"] / tot),
            "cpsat_pct": pct(cp["objective"] / tot),
            "bound_pct": pct(bound / tot),
            "gap_pct": pct(gap),
            "bound_source": ("both" if lp and cp["bound"] == lp["bound"] else
                             "lp" if lp and lp["bound"] < cp["bound"] else "cpsat"),
            "lp_fractional_sites": lp["fractional_sites"] if lp else "",
            "cpsat_bound": cp["bound"], "lp_bound": lp["bound"] if lp else "",
            "status": cp["status"],
            "time_s": f'{cp["time_s"]:.1f}',
            "test_pct": pct(cp["test_cov"]),
            "greedy": r["greedy"]["objective"], "interchange": r["interchange"]["objective"],
            "kmeans": r["kmeans"]["objective"], "cpsat": cp["objective"], "bound": bound,
        })
    with open(RES / "table1_exact_vs_heuristics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows1[0].keys()))
        w.writeheader(); w.writerows(rows1)

    # Table 2: nominal against effective coverage in the replay of the test period.
    rows2 = []
    rep = runs.get("replay", {})
    for n in sorted({v["n_drones"] for v in rep.values()}):
        for plan in ("mclp", "mexclp"):
            base = rep[f"{plan}_n{n}_turn{int(C.T_TURN_S)}"]
            static = (runs[f"mclp_T{t}_p{n}"]["cpsat"]["test_cov"] if plan == "mclp"
                      else runs[f"mexclp_T{t}_n{n}"]["test_cov"])
            row = {"n_drones": n, "plan": plan, "n_sites": base["n_sites"],
                   "nominal_pct": pct(static, 1)}
            for turn in (300, int(C.T_TURN_S), 2400):
                rr = rep[f"{plan}_n{n}_turn{turn}"]
                row[f"effective_turn{turn}_pct"] = pct(rr["effective"], 1)
                row[f"busy_turn{turn}_pct"] = pct(rr["mean_busy_fraction"], 1)
            row["served"] = base["served"]
            row["same_event"] = base["same_event"]
            row["lost_busy"] = base["lost_busy"]
            row["out_of_range"] = base["out_of_range"]
            row["mean_arrival_s"] = f'{base["mean_arrival_s"]:.0f}'
            if plan == "mexclp":
                m = runs[f"mexclp_T{t}_n{n}"]
                row["q"] = m["q"]
                row["status"] = m["status"]
                row["gap_pct"] = pct((m["bound"] - m["objective"]) / m["bound"])
            rows2.append(row)
    if rows2:
        keys = []
        for r in rows2:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(RES / "table2_replay.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(rows2)

    # Coverage curves for all arrival-time limits.
    rows3 = []
    for k, v in sorted(runs.items()):
        if k.startswith("mclp_T"):
            cp = v["cpsat"]
            rows3.append({"T_min": v["T_min"], "R_km": v["R_km"], "p": v["p"],
                          "train_pct": pct(cp["train_cov"]), "test_pct": pct(cp["test_cov"]),
                          "bound_pct": pct(cp["bound"] / v["total_weight"]), "status": cp["status"],
                          "time_s": f'{cp["time_s"]:.1f}', "n_points": v["n_points"]})
    rows3.sort(key=lambda r: (r["T_min"], r["p"]))
    with open(RES / "coverage_curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows3[0].keys()))
        w.writeheader(); w.writerows(rows3)

    (RES / "tables.json").write_text(json.dumps({"table1": rows1, "table2": rows2, "curves": rows3}, indent=1))
    print("tables written:", len(rows1), len(rows2), len(rows3))


if __name__ == "__main__":
    main()
