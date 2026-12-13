# Maximal covering placement of drone docking stations (OR-Tools CP-SAT)

Code and results for the paper

> Kirillov G.E. *Maximal Covering Placement of Drone Docking Stations for
> Situational Monitoring of Territories: An OR-Tools CP-SAT Model on Real
> Emergency Call Data.* International Scientific Conference "Applied Research.
> Global Solutions", Istanbul, 2026.

The study places docking stations for camera drones that verify incident
reports. Demand is 49,359 fire and traffic reports from the open data set
"Emergency – 911 Calls: Montgomery County, PA" (10 Dec 2015 – 24 Aug 2016).

## What is computed

| Step | Script | Output |
|---|---|---|
| Clean the calls, merge duplicate rows, split into training (173 days) and test (84 days) | `src/prepare.py` | `data/processed/incidents.csv`, `results/data_summary.json` |
| Maximal covering location problem in CP-SAT against greedy, interchange and k-means; LP bound; HiGHS check; hindsight placement; lattice sensitivity | `src/experiments.py` | `results/runs.json` |
| Maximum expected covering model in CP-SAT | `src/experiments.py --stage mexclp` | `results/runs.json` |
| Replay of the test period with busy drones | `src/experiments.py --stage replay,diagnostics` | `results/runs.json` |
| Tables of the paper | `src/tables.py` | `results/table1_exact_vs_heuristics.csv`, `results/table2_replay.csv`, `results/coverage_curves.csv`, `results/tables.json` |
| Figures | `src/figures.py` | `figures/fig1_coverage_and_maps.png` (used in the paper), `figures/extra_coverage.png` and `figures/extra_map.png` (larger separate versions) |

All parameters (drone speed, launch time, arrival limits, lattice step, solver
settings) are in `src/config.py`.

## Main results (arrival limit 5 min, radius 3.6 km, 1,437 candidate sites)

| Stations | Greedy, % | Interchange, % | CP-SAT, % | Upper bound, % | Test period, % | Replay with busy drones, % |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 60.48 | 61.34 | 62.24 (optimal) | 62.24 | 64.23 | – |
| 20 | 82.69 | 84.29 | 86.57 | 86.76 | 87.09 | 65.5 |
| 30 | 92.46 | 94.39 | 95.24 | 96.89 | 95.65 | 75.8 |
| 40 | 97.41 | 98.56 | 98.85 | 99.85 | 99.02 | 81.5 |

The maximum expected covering model raises the replay coverage to 67.0, 78.2
and 86.7 % for 20, 30 and 40 drones.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

Python 3.13 was used. The full run takes about 45 minutes on two CPU cores;
most of it is the 120 s time limit of CP-SAT on the larger instances.

`src/experiments.py` caches every solver call in `results/runs.json`. Delete a
key (or the file) to recompute it. Stages can be run one by one:
`--stage sweep,lp,lattice,mexclp,replay,diagnostics,checks,hindsight`.

## Notes on reproducibility

* The raw data file is not stored here, see `data/README.md`.
* Instances that CP-SAT proves optimal (`status: OPTIMAL`) give the same
  objective on every run. Runs stopped by the time limit depend on the machine:
  another CPU may return a slightly different placement and bound. The numbers
  of the paper are the ones stored in `results/runs.json`, including the chosen
  sites of every placement.
* With two workers CP-SAT starts one full-problem strategy. The default
  (`default_lp`) keeps the trivial bound on these instances, therefore
  `config.CP_SAT_SUBSOLVERS` selects `reduced_costs`.
* Distances are straight lines on a local equirectangular projection.

## Layout

```
src/        code
results/    raw results (runs.json) and tables
figures/    figures of the paper
data/       instructions for the raw data (file itself is not included)
```
