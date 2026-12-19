"""Matched deterministic annual charging comparisons with identical objectives."""
from pathlib import Path
import json
import pandas as pd
from .research_cli import parser, load_settings, write_json
from .data_io import read_all
from .profiles import build_scenario_profiles
from .additions import solve_saved_case


def run(out, workers=0):
    out = Path(out); base = out/'charging_strategies'; base.mkdir(parents=True, exist_ok=True)
    args = parser().parse_args([]); _, a, ev, mc = load_settings(args)
    source = read_all()
    context = dict(assumptions=a, ev=ev, mc=mc, cost_gap=args.cost_gap,
        profiles={y: build_scenario_profiles(source, y) for y in (2030, 2035)})
    jobs = []
    for year in (2030, 2035):
        for mode in ('uncontrolled', 'smart', 'v2g'):
            # The identical V2G main case is reused through its content-checked marker.
            folder = (out/'scenarios_with_vehicles'/str(year)/mode/'annual'
                      if mode == 'v2g' else base/str(year)/mode)
            job = dict(year=year, season='annual', mode=mode, draw=None, folder=str(folder))
            print(f'[STRATEGIES] {year} {mode}; fixed capacities, common objective.', flush=True)
            job['index'] = len(jobs); jobs.append(job)
    from parallel_runtime import worker_plan
    from .parallel_mc import completed_jobs
    from contextlib import closing
    plan = worker_plan(workers, annual=True)
    plan['workers'] = min(plan['workers'], len(jobs))
    write_json(base/'parallel_execution.json', plan)
    rows = {}
    with closing(completed_jobs(jobs, context, plan['workers'])) as completions:
        for job, row, action, pid in completions:
            rows[job['index']] = row
            print(f'[STRATEGIES] {len(rows)}/{len(jobs)} {action}; worker {pid}', flush=True)
    export_results(base, pd.DataFrame([rows[i] for i in range(len(jobs))]))


def export_results(base, data):
    base = Path(base)
    data.to_csv(base/'results.csv', index=False)
    changes = []
    for year, group in data.groupby('Scenario'):
        ref = group[group.Mode.eq('uncontrolled')].iloc[0]
        for _, row in group.iterrows():
            changes.append(dict(Scenario=int(year), Mode=row.Mode,
                Cost_Change_MEUR=float(row.Net_Variable_Cost_MEUR-ref.Net_Variable_Cost_MEUR),
                Import_Change_GWh=float(row.Import_GWh-ref.Import_GWh),
                Unserved_Change_MWh=float(row.Unserved_Energy_MWh-ref.Unserved_Energy_MWh),
                Same_Served_Energy=bool(abs(row.Unserved_Energy_MWh-ref.Unserved_Energy_MWh)<=.001)))
    pd.DataFrame(changes).to_csv(base/'matched_changes.csv', index=False)
    write_json(base/'completion.json', dict(status='completed', cases=6, new_solves=4,
        interpretation='Matched operational comparisons, not investment benefits. Cost savings must be read with served energy.'))
