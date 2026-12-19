"""One bounded queue for independent full-study solves; reductions follow completion.

Scientific case construction and output locations match the N5 study. Main annual
V2G cases are referenced by charging comparisons, never submitted a second time.
Participation cases retain their distinct reliability-then-cost objective.
"""
from contextlib import closing
import copy
import json
from pathlib import Path
import time

import pandas as pd
from parallel_runtime import worker_plan
from .research_cli import parser, load_settings, write_json, export_tables, export_statistics, solve_case
from .data_io import read_all
from .profiles import build_scenario_profiles
from . import paper_study
from .additions import solve_saved_case, add_metrics
from .case_cache import digest, engine_digest, complete, reusable
from .ev import fleet_parameters
from .study_scope import MONTE_CARLO_YEARS


def plan(out, n, assumptions, ev, study):
    """Return unique jobs plus ordered group references, independent of scheduling."""
    out = Path(out)
    jobs, groups = [], {k: [] for k in ('main', 'strategies', 'participation', 'carbon', 'validation', 'monte_carlo')}
    def add(group, year, season, mode, draw, folder, **extra):
        job = dict(index=len(jobs), group=group, year=year, season=season,
                   mode=mode, draw=draw, folder=str(folder), **extra)
        jobs.append(job); groups[group].append(job['index'])
        return job['index']
    annual_v2g = {}
    for year in (2025, 2030, 2035):
        mode = 'off' if year == 2025 else 'v2g'
        for season in ('annual', 'winter', 'summer'):
            idx = add('main', year, season, mode, None,
                      out/'scenarios_with_vehicles'/str(year)/mode/season)
            if year > 2025 and season == 'annual': annual_v2g[year] = idx
            # The main annual case is the first carbon-price scenario; it is not solved twice.
            if season == 'annual': groups['carbon'].append(idx)
    # 2025 with units available as the regulator reported them: the validation case.
    add('validation', 2025, 'annual', 'off', None, out/'validation_2025'/'annual', availability_calendar=True)
    # Carbon price as deterministic annual scenarios (not a random draw).
    for price in carbon_scenarios(assumptions):
        for year in (2025, 2030, 2035):
            add('carbon', year, 'annual', 'off' if year == 2025 else 'v2g', None,
                out/'carbon_scenarios'/f'{price:g}_eur_per_t'/str(year),
                assumption_overrides=dict(carbon_price_eur_per_t=float(price)))
    for year in (2030, 2035):
        for mode in ('uncontrolled', 'smart'):
            add('strategies', year, 'annual', mode, None, out/'charging_strategies'/str(year)/mode)
        groups['strategies'].append(annual_v2g[year])
    cases, members = paper_study.plan(assumptions, ev, study, participation_only=True)
    for key, case in cases.items():
        add('participation', case['year'], case['period'], case['mode'], None,
            out/'paper_studies/cases'/key, case=case, case_id=key,
            cost_gap=study['cost_mip_gap'])
    # Preserve the previous draw/year result ordering, independent of completion.
    for draw in range(n):
        for year in MONTE_CARLO_YEARS:
            mode = 'v2g'
            add('monte_carlo', year, 'annual', mode, draw,
                out/'monte_carlo/samples'/str(year)/'annual'/mode/f'draw_{draw+1:04d}')
    assert len(jobs) == deterministic_cases(assumptions)+len(MONTE_CARLO_YEARS)*n
    assert len({j['folder'] for j in jobs}) == len(jobs)
    return jobs, groups, cases, members


def carbon_scenarios(assumptions):
    """Extra carbon prices [EUR/t]; the main-case price is already solved in the main group."""
    base = float(assumptions['carbon_price_eur_per_t'])
    return sorted({float(p) for p in assumptions.get('carbon_price_scenarios_eur_per_t', [])} - {base})


def deterministic_cases(assumptions):
    """9 main + 4 charging + 24 participation + 1 validation + 3 per extra carbon price."""
    return 38 + 3*len(carbon_scenarios(assumptions))


def schedule(jobs):
    """Start the expensive future-year annual cases early; no family barriers."""
    return sorted(jobs, key=lambda j: (j['season'] != 'annual',
        j['year'] == 2025, j['group'] == 'monte_carlo', -j['year'], j['index']))


def participation_identity(job, context, engine=None):
    from .case_cache import identity
    # Base identity covers input chronology, engine, seed and shared assumptions;
    # the exact participation case adds its objective, EV settings and cost gap.
    return digest(dict(base=identity(job, context, engine), case=job['case'],
                       cost_gap=job['cost_gap'], kind='participation'))


def solve_participation(job, context):
    folder = Path(job['folder']); folder.mkdir(parents=True, exist_ok=True)
    key = participation_identity(job, context)
    from .case_cache import earlier_identities
    earlier, unchanged = earlier_identities(folder, lambda engine: participation_identity(job, context, engine))
    if reusable(folder, key, earlier, unchanged):
        row = json.loads((folder/'result.json').read_text())
        if not (folder/'study_result.json').is_file() or json.loads((folder/'study_result.json').read_text()) != row:
            raise ValueError(f'Participation study artifact changed or missing: {folder}')
        return row, 'RESUMED'
    case = job['case']; started = time.monotonic()
    row = solve_case((case, context['profiles'][case['year']], context['mc'],
                      None, folder, job['cost_gap']))
    row = add_metrics(folder, row)
    d = pd.read_csv(folder/'hourly.csv.gz', index_col=0, parse_dates=True)
    row.update(Case_ID=job['case_id'], Cost_Components_EUR=paper_study.cost_components(d),
        Net_Grid_Load_Peak_MW=float((d.Load_MW+d.EV_Charge_MW-d.EV_Discharge_MW).max()),
        Managed_EV_Count=fleet_parameters(case['year'], case['ev'])['EV_Count']*case['participation'],
        Wall_Seconds=time.monotonic()-started)
    write_json(folder/'result.json', row)
    write_json(folder/'study_result.json', row)
    complete(folder, key)  # Commit only after every solver and physical audit passed.
    return row, 'DONE'


def solve_shared_job(job, context):
    return (solve_participation(job, context) if job.get('group') == 'participation'
            else solve_saved_case(job, context))


def same_study(out, saved, current):
    """Saved study record matches the code now running, or an earlier engine
    named in this run's recorded correction (reviewed_code_change.json)."""
    if saved == current: return True
    from .case_cache import code_change_permit
    permit = code_change_permit(out)
    return bool(permit and saved == dict(current, engine=saved.get('engine'))
                and saved.get('engine') in permit.get('previous_engines', []))


def solve_again_after_correction(job, context):
    """True for a finished case that this run's recorded correction can have
    changed. Such a case goes back to the worker queue instead of being read."""
    from .case_cache import code_change_permit, affected_by_correction, earlier_identities, identity
    folder = Path(job['folder'])
    if not code_change_permit(folder): return False
    ident = participation_identity if job.get('group') == 'participation' else identity
    saved = json.loads((folder/'case_complete.json').read_text())['identity']
    if saved == ident(job, context): return False
    earlier, _ = earlier_identities(folder, lambda engine: ident(job, context, engine))
    return saved in earlier and affected_by_correction(folder)


def prepare_outputs(out, n, config, context, study, cases, members, execution):
    out = Path(out)
    for name in ('scenarios_with_vehicles', 'charging_strategies', 'monte_carlo', 'paper_studies', 'carbon_scenarios', 'validation_2025'):
        base = out/name; base.mkdir(parents=True, exist_ok=True)
        a = copy.deepcopy(context['assumptions'])
        if name == 'paper_studies': a['operation']['storage_mode'] = 'optimized'
        export_tables(base, config, a, context['ev'], context['mc'])
        write_json(base/'parallel_execution.json', dict(execution, shared_pool=True))
    for name, count, horizon in [('scenarios_with_vehicles', 9, 'mixed'), ('monte_carlo', len(MONTE_CARLO_YEARS)*n, 'annual')]:
        years = MONTE_CARLO_YEARS if name == 'monte_carlo' else (2025,2030,2035)
        write_json(out/name/'experiment.json', dict(horizon=horizon, years=list(years),
            n=n, random_seed=context['mc']['random_seed'], cases=count,
            hours_per_realization=8760 if horizon == 'annual' else None,
            source_chronology='one source year with illustrative perturbations'))
    base = out/'paper_studies'
    signature = dict(engine=engine_digest(), participation_only=True)
    marker = base/'study_manifest.json'
    if marker.exists() and not same_study(out, json.loads(marker.read_text())['signature'], signature):
        raise ValueError('Participation inputs/code changed; use a new output folder')
    write_json(marker, dict(signature=signature, status='running', cases=len(cases)))
    write_json(base/'study_settings.json', study)
    write_json(base/'case_plan.json', cases)
    members.to_csv(base/'study_membership.csv', index=False)


def finalize(out, n, groups, rows, members, ev, context_assumptions=None):
    """Only aggregate once every unique solve has a valid completion marker."""
    out = Path(out)
    if context_assumptions is None:
        from .economics import read_assumptions
        context_assumptions = read_assumptions()
    if set(rows) != set().union(*(set(ids) for ids in groups.values())):
        raise RuntimeError('Incomplete shared queue; final results withheld')
    frames = {name: pd.DataFrame([rows[idx] for idx in ids]) for name, ids in groups.items()}
    for group, folder in [('main', 'scenarios_with_vehicles'), ('monte_carlo', 'monte_carlo')]:
        base = out/folder; data = frames[group]
        data.to_csv(base/'results.csv', index=False)
        if group == 'monte_carlo':
            from .annual_outputs import export_annual_tables
            export_statistics(data, base)
            export_annual_tables(base, data, n)
        write_json(base/'completion.json', dict(status='completed', cases=len(data),
            n=n if group == 'monte_carlo' else None))
    from .strategy_comparison import export_results
    export_results(out/'charging_strategies', frames['strategies'])
    # Carbon-price scenarios with total system cost and cost of avoided CO2.
    from .system_cost import abatement_table, generation_fixed_costs
    base = out/'carbon_scenarios'; base.mkdir(parents=True, exist_ok=True)
    frames['carbon'].to_csv(base/'results.csv', index=False)
    abatement_table(frames['carbon']).to_csv(base/'system_cost_and_abatement.csv', index=False)
    pd.concat([generation_fixed_costs(y, context_assumptions) for y in (2025, 2030, 2035)]).to_csv(
        base/'generation_fixed_costs.csv', index=False)
    write_json(base/'completion.json', dict(status='completed', cases=len(frames['carbon'])))
    # 2025 validation: model with reported unit availability against regulator and measured data.
    from . import validation_2025
    base = out/'validation_2025'; base.mkdir(parents=True, exist_ok=True)
    frames['validation'].to_csv(base/'results.csv', index=False)
    if (base/'annual'/'hourly.csv.gz').is_file():
        hourly = pd.read_csv(base/'annual'/'hourly.csv.gz', index_col=0, parse_dates=True)
        measured = read_all()['Coal_Historical_MW'].to_numpy()
        validation_2025.comparison(hourly, measured).to_csv(base/'lignite_model_vs_reported.csv', index=False)
        validation_2025.unit_hours(hourly).to_csv(base/'unit_hours_model_vs_reported.csv', index=False)
        validation_2025.availability_calendar(hourly.index).to_csv(base/'availability_calendar.csv.gz')
    write_json(base/'completion.json', dict(status='completed', cases=1))
    base = out/'paper_studies'
    paper_study.summarize(base, members, [rows[i] for i in groups['participation']], ev)
    state = json.loads((base/'study_manifest.json').read_text())
    state['status'] = 'completed'; write_json(base/'study_manifest.json', state)
    write_json(out/'shared_completion.json', dict(status='completed', unique_cases=len(rows),
        group_cases={g:len(ids) for g,ids in groups.items()}, n=n))


def run(out, n=5, workers=0):
    out = Path(out)
    from .convergence import settings
    args = parser().parse_args(['--n', str(n), '--seed', str(settings()['development_seed'])])
    config, a, ev, mc = load_settings(args)
    source = read_all()
    context = dict(assumptions=a, ev=ev, mc=mc, cost_gap=args.cost_gap,
        profiles={y:build_scenario_profiles(source,y) for y in (2025,2030,2035)})
    context['_execution'] = dict(adaptive=True, history_file=str(out/'runtime_history.json'),
                                 queue_file=str(out/'queue_resources.json'))
    study = paper_study.read_config()
    jobs, groups, cases, members = plan(out, n, a, ev, study)
    execution = worker_plan(workers, annual=True, adaptive=True)
    context['_execution']['performance'] = execution.get('performance_profile', 'balanced')
    context['_execution']['solver_threads_per_worker'] = execution['solver_threads_per_worker']
    execution['workers'] = min(execution['workers'], len(jobs))
    execution['solver_thread_ceiling'] = execution['workers']*execution['solver_threads_per_worker']
    prepare_outputs(out, n, config, context, study, cases, members, execution)
    write_json(out/'shared_plan.json', dict(n=n, total=len(jobs), execution=execution,
        jobs=[{k:v for k,v in j.items() if k != 'case'} for j in schedule(jobs)],
        group_cases={g:len(ids) for g,ids in groups.items()}, strategy_v2g_reused=True))
    rows = {}; started = time.monotonic(); solved = [0]
    folders = dict(main='scenarios_with_vehicles', strategies='charging_strategies',
                   participation='paper_studies', monte_carlo='monte_carlo', carbon='carbon_scenarios',
                   validation='validation_2025')
    def snapshot(active=(), waiting=0):
        from .execution_metrics import active_status
        write_json(out/'shared_progress.json', dict(completed=len(rows), total=len(jobs),
            elapsed_seconds=time.monotonic()-started, workers=execution['workers'],
            in_flight=[dict(group=j['group'], year=j['year'], season=j['season'], mode=j['mode'],
                draw=j['draw'], participation=j.get('case',{}).get('participation'), folder=j['folder'],
                execution=active_status(j)) for j in active],
            waiting=waiting, groups={g:dict(completed=sum(i in rows for i in ids),total=len(ids)) for g,ids in groups.items()}))
    def record(job, row, action, pid=None):
        rows[job['index']] = row
        for group, ids in groups.items():
            available = [rows[i] for i in ids if i in rows]
            base = out/folders[group]; base.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(available).to_csv(base/'partial_results.csv', index=False)
            write_json(base/'progress.json', dict(completed=len(available), total=len(ids), shared_pool=True))
        solved[0] += action == 'DONE'
        left = len(jobs)-len(rows); elapsed = time.monotonic()-started
        eta = ''
        if solved[0] >= 8 and left:  # rate of this session; reused cases do not count
            hours = left*elapsed/solved[0]/3600
            finish = time.strftime('%a %H:%M', time.localtime(time.time()+hours*3600))
            eta = f' | {left} left, about {hours:.1f} h, finish near {finish}'
        print(f'[SHARED {len(rows)}/{len(jobs)}] {action} | {job["group"]} | '
              f'{job["year"]} {job["season"]} {job["mode"]} | worker {pid} | '
              f'elapsed {elapsed/60:.1f} min{eta}', flush=True)
    pending = []
    for job in schedule(jobs):
        if ((Path(job['folder'])/'case_complete.json').exists()
                and not solve_again_after_correction(job, context)):
            row, action = solve_shared_job(job, context)
            record(job, row, action)
        else: pending.append(job)
    snapshot(waiting=len(pending))
    print(f'[SHARED] {len(rows)} finished cases kept; {len(pending)} to solve.', flush=True)
    from .parallel_mc import completed_jobs
    with closing(completed_jobs(pending, context, execution['workers'], progress=snapshot)) as completions:
        for job, row, action, pid in completions: record(job, row, action, pid)
    snapshot()
    finalize(out, n, groups, rows, members, ev)
    print(f'[SHARED COMPLETE] {len(rows)} unique cases validated; all six case families completed.', flush=True)
