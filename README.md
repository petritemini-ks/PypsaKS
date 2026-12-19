# PypsaKS

Hourly dispatch and unit-commitment model of the Kosovo power system, built with
PyPSA. It is the code behind the paper *Techno-economic optimization of enhanced
flexibility with increasing share of variable renewables in a coal-based power
system: the case of Kosovo*.

This is the code of 17 December 2026 that produced the results in the paper
(run `run_20261212_234418_9a380d`, 2,044 cases). On 18 December 2026 the main
file was renamed to `pypsaks.py` and every file the study does not use was
removed (an earlier engine, tests, helper scripts, duplicate and unused input
files). The model, the inputs it reads and the settings are unchanged: 30
seasonal cases solved with the code before and after the clean-up give
identical results.

## What the model does

- One national node, hourly resolution, portfolios for 2025, 2030 and 2035.
- Five lignite units committed one by one (minimum output, start-up cost, ramp
  limits, minimum up and down times).
- Wind, solar PV, hydropower, battery storage, pumped hydro storage, imports and
  exports, and electric vehicles with uncontrolled, smart and vehicle-to-grid
  charging.
- Two objectives in strict order: least unserved demand, then least net
  variable cost.
- A full year is solved as weekly windows with one look-ahead day.
- 2,044 cases: 44 fixed cases and 1,000 Monte Carlo years for each of 2030 and
  2035 (seed 42).

## Install

Python 3.11 or newer (the code checks this) with the packages in `requirements.txt`:

    pip install -r requirements.txt

The versions used for the paper are pypsa 1.0.2, linopy 0.9.1 and highspy
1.15.1. `requirements-lock.txt` lists the full environment.

## Run

    python pypsaks.py --check     show the plan, solve nothing
    python pypsaks.py             run the whole study

In Spyder, open `pypsaks.py` and run it. Running it again continues an
unfinished run of the same code and keeps every finished case.

On a Linux server the run can be left in the background:

    bash start_main_run.sh        start or continue
    bash run_status.sh            progress

The number of Monte Carlo years per portfolio is 1,000. For a short trial set
`KOSOVO_DRAWS`, for example `KOSOVO_DRAWS=5 python pypsaks.py`.

On a server with 64 threads and 125 GB of memory the study solves about 55 to
60 cases per hour. Results are written to `outputs/run_<date>_<time>_<id>/`.

## Folders

| Path | Content |
|---|---|
| `pypsaks.py` | Main file |
| `src/` | Model, optimization, Monte Carlo sampling, figures |
| `analysis/` | Sampling diagnostics and comparison plots |
| `data/raw/Kosovo_inputs_2025.xlsx` | Hourly inputs: demand, wind, solar, hydropower, lignite |
| `data/entsoe_2025/` | ENTSO-E files from which demand and lignite were taken |
| `data/` | Scenario, cost, vehicle and uncertainty settings |
| `data/sources/` | Source of every parameter and the reference list |
| `data/validation/` | Reported 2025 operation used to check the model |
| `CHANGES.txt` | History of corrections |

## Data sources

Demand and lignite generation: ENTSO-E Transparency Platform. Energy balances,
trade and prices: Energy Regulatory Office of Kosovo, Annual Report 2025.
Capacities: KOSTT Transmission Development Plan 2026-2030 and Generation
Adequacy Plan 2023-2032. Costs: PyPSA technology-data. The full list is in
`data/sources/references.csv`.

## Citation

Emini, P., Berisha, N., Meha, D. & Dimitrov, D. Techno-economic optimization of
enhanced flexibility with increasing share of variable renewables in a
coal-based power system: the case of Kosovo (submitted).
