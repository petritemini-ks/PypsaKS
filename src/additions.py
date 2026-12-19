"""Additional cases only; original model and plotting files remain archived intact."""
import copy
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .research_cli import (parser, load_settings, solve_case, write_json, export_tables,
                           export_statistics)
from .data_io import read_all
from .profiles import build_scenario_profiles

MODES = ('v2g',)
SEASONS = ('winter', 'summer')


def add_metrics(folder, row):
    """Save technology-specific curtailment amounts and percentages from solved dispatch."""
    d = pd.read_csv(folder/'hourly.csv.gz', index_col=0, parse_dates=True)
    values = {}
    for tech in ('Wind', 'Solar', 'Hydro'):
        potential = d[tech+'_Potential_MW'].sum()
        energy = d[tech+'_Curtailment_MW'].sum()
        values[tech+'_Curtailment_MWh'] = float(energy)
        values[tech+'_Curtailment_pct'] = float(100*energy/potential) if potential > 0 else None
    values['Renewable_Curtailment_MWh'] = sum(values[t+'_Curtailment_MWh'] for t in ('Wind','Solar','Hydro'))
    row.update(values)
    write_json(folder/'result.json', row)
    return row


def solve_saved_case(job, context):
    """One independent case. Shared result/progress files belong to the parent."""
    folder = Path(job['folder']); marker = folder/'result.json'
    from .case_cache import identity, reusable, complete
    key = identity(job, context)
    from .case_cache import code_change_permit, earlier_identities
    permit = code_change_permit(folder)
    earlier, unchanged = earlier_identities(folder, lambda engine: identity(job, context, engine))
    if reusable(folder, key, earlier, unchanged):
        for file in ('hourly.csv.gz', 'validation.json', 'solver_audit.json', 'parameters_used.json'):
            if not (folder/file).exists(): raise RuntimeError(f'Incomplete saved case: {folder}')
        row = json.loads(marker.read_text())
        if job.get('season') == 'annual' and job.get('draw') is not None:
            from .annual_sampling import validate_annual_index, INPUT_KEYS
            hourly = pd.read_csv(folder/'hourly.csv.gz', index_col=0, parse_dates=True)
            validate_annual_index(hourly.index, job['year'])
            if row.get('Hours') != 8760 or any(k not in row for k in INPUT_KEYS):
                raise RuntimeError(f'Invalid annual saved case: {folder}')
            from .results import thermal_limit_compliance
            thermal = thermal_limit_compliance(job['year'], hourly, serialized_decimal_places=9)
            if not thermal.Compliant.all():
                raise RuntimeError(f'Saved case failed thermal validation: {folder}; '
                                   + thermal.loc[~thermal.Compliant].to_json(orient='records'))
            from .reporting_precision import reconcile_saved_unserved
            row, correction = reconcile_saved_unserved(row, hourly.Unserved_Demand_MW,
                                                       case=str(folder))
            if correction:
                write_json(folder/'unserved_reporting_reconciliation.json', correction)
                write_json(marker, row)
                complete(folder, key)
                print(f'[REPORTING FIX] {folder.name}: unserved hours '
                      f'{correction["previous_unserved_hours"]} -> {row["Unserved_Hours"]}; '
                      'saved dispatch retained.', flush=True)
        if 'Renewable_Curtailment_MWh' not in row:
            row = add_metrics(folder, row)
            complete(folder, key)
        return row, 'RESUMED'
    if permit and (folder/'result.json').is_file() and not (folder/'result_before_correction.json').exists():
        # Solved again after a recorded correction: keep the earlier summary so
        # the effect of the correction can be reported case by case.
        (folder/'result_before_correction.json').write_bytes((folder/'result.json').read_bytes())
    settings = dict(context['ev'], mode=job['mode'])
    from .economics import renewable_priority
    assumptions = copy.deepcopy(context['assumptions'])
    assumptions.update(job.get('assumption_overrides') or {})
    case = dict(year=job['year'], period=job['season'], mode=job['mode'],
                participation=settings['participation'], variant='coordinated',
                assumptions=assumptions, ev=settings, priority=renewable_priority(assumptions),
                availability_calendar=bool(job.get('availability_calendar')))
    started = time.monotonic()
    row = solve_case((case, context['profiles'][job['year']], context['mc'],
                      job['draw'], folder, context['cost_gap']))
    row['Wall_Seconds'] = time.monotonic() - started
    row = add_metrics(folder, row)
    complete(folder, key)
    return row, 'DONE'


def run(stage, out, n, verification=False, workers=0, seed=42, all_years=False):
    args = parser().parse_args(['--n', str(n), '--seed', str(seed)])
    config, assumptions, ev, mc = load_settings(args)
    base = Path(out)/('scenarios_with_vehicles' if stage == 'ev_v2g' else stage)
    base.mkdir(parents=True, exist_ok=True)
    export_tables(base, config, assumptions, ev, mc)
    source = read_all()
    is_mc = stage in ('monte_carlo', 'independent_validation')
    annual_mc = is_mc and not verification
    from .study_scope import MONTE_CARLO_YEARS
    years = MONTE_CARLO_YEARS if is_mc else (2025, 2030, 2035) if all_years else (2030, 2035)
    profiles = {y: build_scenario_profiles(source, y) for y in years}
    periods = ('annual',) if annual_mc else SEASONS if is_mc or verification else ('annual', *SEASONS)
    draws = range(n) if is_mc else [None]
    jobs = []
    for year in years:
        for season in periods:
            for mode in (('off',) if year == 2025 else MODES):
                for draw in draws:
                    folder = (base/'samples'/str(year)/season/mode/f'draw_{draw+1:04d}' if draw is not None
                              else base/str(year)/mode/season)
                    jobs.append(dict(index=len(jobs), year=year, season=season, mode=mode, draw=draw, folder=str(folder)))
    if annual_mc:
        # Mix years so long future-scenario cases are not all left until the end.
        jobs.sort(key=lambda job: (job['draw'], job['year']))
        for index, job in enumerate(jobs): job['index'] = index
    total = len(jobs)
    context = dict(assumptions=assumptions, ev=ev, mc=mc, profiles=profiles, cost_gap=args.cost_gap)
    if annual_mc or all_years:
        context['_execution'] = dict(adaptive=True,
            history_file=str(Path(out)/'runtime_history.json'),
            queue_file=str(base/'queue_resources.json'))
    write_json(base/'experiment.json', dict(horizon='annual' if annual_mc else 'weekly',
        years=list(years), n=n, random_seed=seed, hours_per_realization=8760 if annual_mc else 168,
        cases=total, source_chronology='one source year with illustrative perturbations'))
    rows = {}
    started = time.monotonic()
    def record(job, row, action, pid=None):
        rows[job['index']] = row; index = len(rows)
        label = 'MONTE CARLO' if job['draw'] is not None else 'EV/V2G'
        detail = f'{job["year"]} | {job["season"]} | {job["mode"]}'
        if job['draw'] is not None: detail += f' | sample {job["draw"]+1}/{n}'
        if pid is not None: detail += f' | worker PID {pid}'
        pd.DataFrame([row]).to_csv(base/'partial_results.csv', index=False,
                                  mode='w' if index==1 else 'a', header=index==1)
        write_json(base/'progress.json', dict(completed=index, total=total, year=job['year'],
                   season=job['season'], mode=job['mode'], sample=None if job['draw'] is None else job['draw']+1))
        print(f'[{label} {index}/{total}] {action} | {detail} | {100*index/total:.1f}% | {total-index} cases remaining | elapsed {(time.monotonic()-started)/60:.1f} min', flush=True)
    if is_mc or all_years:
        from parallel_runtime import worker_plan
        plan = worker_plan(workers, annual=True, adaptive=True) if annual_mc or all_years else worker_plan(workers)
        if annual_mc or all_years:
            context['_execution']['performance'] = plan.get('performance_profile','balanced')
            context['_execution']['solver_threads_per_worker'] = plan['solver_threads_per_worker']
        plan['workers'] = min(plan['workers'], len(jobs))
        plan['solver_thread_ceiling'] = plan['workers']*plan['solver_threads_per_worker']
        write_json(base/'parallel_execution.json', plan)
        print(f'[CASE POOL] N={n}; {total} cases; {plan["workers"]} worker processes; '
              f'{plan["solver_threads_per_worker"]} solver threads each', flush=True)
        pending = []
        for job in jobs:
            if (Path(job['folder'])/'result.json').exists():
                row, action = solve_saved_case(job, context); record(job, row, action)
            else: pending.append(job)
        if pending:
            from contextlib import closing
            from .parallel_mc import completed_jobs
            with closing(completed_jobs(pending, context, plan['workers'])) as completions:
                for job, row, action, pid in completions: record(job, row, action, pid)
        else:
            for job in pending:
                row, action = solve_saved_case(job, context); record(job, row, action)
    else:
        for job in jobs:
            print(f'[EV/V2G {len(rows)+1}/{total}] START | {job["year"]} | {job["season"]} | {job["mode"]}', flush=True)
            row, action = solve_saved_case(job, context); record(job, row, action)
    # Stable original case order, regardless of completion order or resumed cases.
    result = pd.DataFrame([rows[i] for i in range(total)])
    result.to_csv(base/'results.csv', index=False)
    if is_mc:
        export_statistics(result, base)
        if annual_mc:
            from .annual_outputs import export_annual_tables
            export_annual_tables(base, result, n)
    write_json(base/'completion.json', dict(status='completed', cases=len(rows), n=n if is_mc else None))
    print(f'[{stage}] All {total} cases validated and saved.', flush=True)
