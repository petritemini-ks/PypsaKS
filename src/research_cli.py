"""Reproducible KRYESORI operational experiments with paired scenario draws."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import logging
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import pypsa
import highspy
from .config import ROOT
from .data_io import read_all
from .profiles import build_scenario_profiles, select_week
from .scenarios import SCENARIOS
from .ev import read_ev_config, fleet_parameters
from .operation import read_operation
from .economics import read_assumptions, build_economic_network, solve_with_priority, solve_annual_by_month, extract_economic_dispatch, summary_row
from .monte_carlo import read_config, draw_uncertainty, sampled_inputs, apply_availability, describe_sample, METRICS
from .pypsa_compat import release_solver_model


def write_json(path, data):
    # Atomic completion markers allow safe interruption/resume.
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False,
                              default=lambda x: x.item() if hasattr(x,'item') else str(x)), encoding='utf-8')
    import time
    for attempt in range(6):
        try:
            temp.replace(path)
            break
        except PermissionError:
            if attempt == 5: raise
            time.sleep(.1 * 2**attempt)


def monthly_summary(d):
    """Power sums are energy; stored energy is averaged, not summed."""
    flows=['Load','Lignite','Wind','Solar','Hydro','Import','Export','Unserved_Demand',
           'BESS_Charge','BESS_Discharge','PSH_Pump','PSH_Discharge','EV_Charge',
           'EV_Discharge','EV_Driving','EV_Loss','BESS_Loss','PSH_Loss']
    result=pd.DataFrame(index=d.resample('MS').size().index)
    for key in flows:result[key+'_MWh']=d[key+'_MW'].resample('MS').sum()
    for key in ('EV','BESS','PSH'):result[key+'_Mean_Stored_Energy_MWh']=d[key+'_SOC_MWh'].resample('MS').mean()
    for key in [col for col in d if col.endswith('_Cost_EUR')]+['Export_Revenue_EUR','CO2_t']:
        result[key]=d[key].resample('MS').sum()
    return result


def parser():
    p = argparse.ArgumentParser(description='KRYESORIVERSION1: optimized fixed portfolios, EV/V2G and paired Monte Carlo.')
    p.add_argument('--experiment', choices=['deterministic','monte-carlo','ablations','frontier','rolling'], default='deterministic')
    p.add_argument('--years', nargs='+', type=int, choices=[2025,2030,2035], default=[2025,2030,2035])
    p.add_argument('--periods', nargs='+', choices=['annual','winter','summer'], default=['winter','summer'])
    p.add_argument('--modes', nargs='+', choices=['off','uncontrolled','smart','v2g'], default=['uncontrolled','smart','v2g'])
    p.add_argument('--n', type=int, default=100, help='draws per year/period/strategy for Monte Carlo')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--config', type=Path, default=ROOT/'data/research.json')
    p.add_argument('--output', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='export exact parameters and planned solve count, without solving')
    p.add_argument('--no-plots', action='store_true')
    p.add_argument('--plots-only', action='store_true', help='redraw a completed --output using its saved assumptions/results')
    p.add_argument('--cost-gap', type=float, default=.001)
    p.add_argument('--participation', type=float)
    p.add_argument('--participation-sweep', action='store_true')
    p.add_argument('--storage-mode', choices=['optimized','scheduled','off'])
    p.add_argument('--priority', choices=['renewable','cost'], default='renewable')
    return p


def load_settings(args):
    config = json.loads(args.config.read_text(encoding='utf-8'))
    def locate(value):
        path = Path(value)
        return path if path.is_absolute() else ROOT/path
    a = read_assumptions(locate(config['economics']))
    a['operation'] = read_operation(locate(config['operation']))
    ev = read_ev_config(locate(config['ev']))
    mc = read_config(locate(config['uncertainty']))
    mc.update(n_simulations=args.n, random_seed=args.seed)
    if args.participation is not None:
        if not 0 <= args.participation <= 1: raise ValueError('Participation must lie in [0,1]')
        ev['participation'] = args.participation
    if args.storage_mode: a['operation']['storage_mode'] = args.storage_mode
    return config, a, ev, mc


def experiment_cases(args, config, a, ev):
    variants = [('coordinated', copy.deepcopy(a), args.priority == 'renewable')]
    if args.experiment == 'ablations':
        scheduled = copy.deepcopy(a); scheduled['operation']['storage_mode'] = 'scheduled'
        variants.append(('scheduled_storage', scheduled, True))
        for carrier in ['battery','psh']:
            other = copy.deepcopy(a); other['operation']['disabled_storage'] = [carrier]
            variants.append(('without_'+carrier, other, True))
        other = copy.deepcopy(a); other['operation']['storage_mode'] = 'off'
        variants.extend([('without_storage', other, True), ('cost_priority', copy.deepcopy(a), False)])
    if args.experiment == 'frontier':
        variants = []
        for cap in config['frontier']:
            other = copy.deepcopy(a)
            other['operation'].update({k:v for k,v in cap.items() if k != 'name'})
            variants.append((cap['name'], other, False))
        if not variants:
            raise ValueError('Specify absolute period import_energy_cap_mwh/emissions_cap_t cases in data/research.json frontier before running.')
    cases = []
    for year in args.years:
        for period in args.periods:
            modes = ['off'] if year == 2025 else args.modes
            for mode in modes:
                shares = ev['participation_sweep'] if args.participation_sweep and mode in ('smart','v2g') else [ev['participation']]
                for share in shares:
                    for variant, assumptions, priority in variants:
                        cfg = dict(ev, mode=mode, participation=share)
                        cases.append(dict(year=year, period=period, mode=mode, participation=share,
                                          variant=variant, assumptions=assumptions, ev=cfg, priority=priority))
    return cases


def sampled_ev(ev, uncertainty, mc, period, draw):
    """Illustrative daily mobility, shared across years and modes using a separate stream."""
    cfg = copy.deepcopy(ev)
    s = mc['ev_uncertainty']
    stream = 1001 if period == 'annual' else mc['seasons'][period]
    rng = np.random.default_rng(np.random.SeedSequence([mc['random_seed'],stream,draw,713]))
    days = 365 if period == 'annual' else mc['days']
    sigma = s['daily_driving_log_sigma']
    factors = np.clip(np.exp(sigma*rng.standard_normal(days)-.5*sigma*sigma), *s['driving_multiplier_bounds'])
    cfg['sampled_daily_driving_multipliers'] = factors.tolist()
    cfg['sampled_daily_clock_shifts'] = rng.integers(-s['max_clock_shift_hours'],s['max_clock_shift_hours']+1,days).tolist()
    for location in ('home','work'):
        cfg[location+'_access'] *= float(rng.uniform(*s['access_multiplier_range']))
    return cfg


def prepare_inputs(task):
    case, baseline, mc, draw_id, folder, gap = task
    year, period = case['year'], case['period']
    if draw_id is None:
        profile = baseline.copy() if period == 'annual' else select_week(baseline, 1 if period == 'winter' else 7)
        return profile, copy.deepcopy(case['assumptions']), copy.deepcopy(case['ev']), None
    draw = draw_uncertainty(mc, period, draw_id)
    stress = mc.get('regional_scarcity', {})
    if stress.get('enabled'):
        scarcity = ((draw['factors'][:,0] > stress['demand_multiplier_threshold']) &
                    (draw['factors'][:,1] < stress['wind_multiplier_threshold']))
        draw['interface'][scarcity] *= stress['interface_multiplier']
    profile, a = sampled_inputs(year, baseline, period, draw, case['assumptions'])
    if period == 'annual':
        from .annual_sampling import validate_annual_index
        validate_annual_index(profile.index, year)
    ev = sampled_ev(case['ev'], draw, mc, period, draw_id)
    return profile, a, ev, draw


def solve_case(task):
    logging.getLogger('pypsa').setLevel(logging.ERROR)
    logging.getLogger('linopy').setLevel(logging.ERROR)
    case, baseline, mc, draw_id, folder, gap = task
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    profile, a, ev, draw = prepare_inputs(task)
    n = build_economic_network(case['year'], profile, a,
                              force_thermal_online=case['period']=='summer', ev_config=ev)
    try:
        if draw is not None: apply_availability(n, case['year'], profile, draw, a)
        if case.get('availability_calendar'):
            from .validation_2025 import apply_calendar
            apply_calendar(n, case['year'])
        independent = n.stores.empty and not a['operation']['thermal_units'] and a['operation'].get('import_energy_cap_mwh') is None and a['operation'].get('emissions_cap_t') is None
        solver = solve_annual_by_month if case['period']=='annual' and independent else solve_with_priority
        from .rolling_horizon import applicable, solve_annual_rolling
        if case['period']=='annual' and not independent and applicable(n):
            solver = solve_annual_rolling  # full year as a chain of weekly windows
        audit = solver(n, folder, priority=case['priority'], cost_mip_gap=gap)
        d, checks, compliance = extract_economic_dispatch(n, case['year'], profile, a)
        if np.minimum(d.Unserved_Demand_MW,d.Export_MW).max() > 1e-4:
            raise RuntimeError('Domestic shedding and export overlap')
        row = summary_row(case['year'], d, case=case['variant'], period=case['period'], assumptions=a)
        row.update(Mode=case['mode'], Participation=case['participation'], Draw=-1 if draw_id is None else draw_id,
                   Season=case['period'], Variant=case['variant'], Maximum_Balance_Error_MW=checks['max_balance_error_MW'],
                   Objective_Reconciliation_EUR=checks['objective_reconciliation_EUR'],
                   Maximum_Import_MW=float(d.Import_MW.max()), Cost_MIP_Gap=audit['stages'][-1]['mip_gap'] or 0,
                   Information='perfect_foresight', Storage_Mode=a['operation']['storage_mode'])
        if draw is not None:
            from .annual_sampling import input_summary
            sampled = input_summary(case['year'], draw)
            row.update(sampled)
            write_json(folder/'sampled_inputs.json', sampled)
        battery = float(n.stores.loc[n.stores.carrier.eq('EV'),'e_nom'].sum())
        row['EV_Equivalent_Discharge_Cycles'] = float(d.EV_Discharge_MW.sum()/ev['discharge_efficiency']/battery) if battery else 0.
        from .reporting_precision import CSV_FLOAT_FORMAT
        d.to_csv(folder/'hourly.csv.gz', compression={'method':'gzip','mtime':0}, float_format=CSV_FLOAT_FORMAT)
        compliance.to_csv(folder/'thermal_compliance.csv',index=False)
        if case['period']=='annual':
            from .trade_benchmark import trade_comparison
            trade_comparison(case['year'],d,a).to_csv(folder/'historical_trade_comparison.csv')
            monthly_summary(d).to_csv(folder/'monthly_energy_and_cost.csv')
        write_json(folder/'validation.json', checks)
        write_json(folder/'parameters_used.json', dict(economics=a,ev=ev,case={k:v for k,v in case.items() if k not in ('assumptions','ev')}))
        # JSON summary uses null for undefined ratios, never NaN.
        row = {k:(None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v) for k,v in row.items()}
        write_json(folder/'result.json', row)
        return row
    finally:
        release_solver_model(n)


def export_statistics(results, out):
    keys = ['Scenario','Season','Mode','Participation','Variant']
    metrics = list(METRICS) + ['BESS_Loss_GWh','PSH_Loss_GWh','EV_Equivalent_Discharge_Cycles']
    summaries, convergence, paired = [], [], []
    for key,g in results.groupby(keys):
        g = g.sort_values('Draw')
        if len(g) < 2: continue
        for metric in metrics:
            if metric not in g or g[metric].notna().sum()<2: continue
            tags = dict(zip(keys,key), Metric=metric)
            summaries.append(dict(tags, **describe_sample(g[metric])))
            for count in sorted({2,5,10,20,50,100,200,500,1000,len(g)}):
                if count <= len(g): convergence.append(dict(tags, **describe_sample(g[metric].iloc[:count])))
    for key,g in results.groupby(['Scenario','Season','Participation','Variant']):
        for reference in ('uncontrolled','smart'):
            ref = g[g.Mode.eq(reference)].set_index('Draw')
            if ref.empty: continue
            for mode in ('smart','v2g'):
                if mode == reference or (reference=='smart' and mode!='v2g'): continue
                target = g[g.Mode.eq(mode)].set_index('Draw')
                if target.empty: continue
                if set(target.index) != set(ref.index): raise RuntimeError('Unpaired strategy samples')
                for metric in metrics:
                    if metric not in target or target[metric].isna().all() or ref[metric].isna().all(): continue
                    delta = target[metric]-ref[metric]
                    entry = dict(zip(['Scenario','Season','Participation','Variant'],key),Mode=mode,Reference=reference,Metric=metric)
                    if len(delta)>1: entry.update(describe_sample(delta))
                    else: entry.update(N=1,Mean=float(delta.iloc[0]))
                    paired.append(entry)
    events=[]
    for key,g in results.groupby(keys):
        if len(g)<2: continue
        count=len(g);k=int((g.Unserved_Energy_MWh>1e-4).sum());phat=k/count;z=1.95996398454
        center=(phat+z*z/(2*count))/(1+z*z/count)
        half=z*np.sqrt(phat*(1-phat)/count+z*z/(4*count*count))/(1+z*z/count)
        events.append(dict(zip(keys,key),N=count,Runs_with_unserved_demand=k,Sampled_event_frequency=phat,
                           Wilson95_lower=max(0,center-half),Wilson95_upper=min(1,center+half)))
    event_file='annual_event_frequency.csv' if results.Season.eq('annual').all() else 'weekly_event_frequency.csv'
    pd.DataFrame(events).to_csv(out/event_file,index=False)
    pd.DataFrame(summaries).to_csv(out/'sample_statistics.csv',index=False)
    pd.DataFrame(convergence).to_csv(out/'convergence.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'paired_strategy_changes.csv',index=False)


def export_tables(out, config, a, ev, mc):
    rows=[]
    for year,s in SCENARIOS.items():
        rows.append(dict(Scenario=year,Lignite_MW=s.coal_mw,Wind_MW=s.wind_mw,Solar_MW=s.solar_mw,
                         Hydro_MW=s.hydro_mw,BESS_MW=s.bess_mw,BESS_MWh=s.bess_mwh,PSHP_MW=s.psh_mw))
    pd.DataFrame(rows).to_csv(out/'scenario_capacities.csv',index=False)
    pd.DataFrame([fleet_parameters(y,ev) for y in SCENARIOS]).to_csv(out/'vehicle_assumptions.csv',index=False)
    write_json(out/'all_parameters.json',dict(research=config,economics=a,ev=ev,uncertainty=mc))
    parameters=[]
    def flatten(prefix,value):
        if isinstance(value,dict):
            for k,v in value.items(): flatten(prefix+'.'+k if prefix else k,v)
        else: parameters.append(dict(Parameter=prefix,Value=json.dumps(value)))
    flatten('',dict(research=config,economics=a,ev=ev,uncertainty=mc))
    pd.DataFrame(parameters).to_csv(out/'methodology_parameters.csv',index=False)


def main(argv=None):
    p=parser(); args=p.parse_args(argv)
    if args.plots_only:
        if args.output is None:p.error('--plots-only requires the completed run --output')
        out=args.output.resolve()
        if not out.is_relative_to(ROOT/'outputs') or out==ROOT/'outputs':p.error('Select a run folder inside outputs')
        mf=out/'run_manifest.json';saved=json.loads(mf.read_text())
        if saved['status']!='completed':raise ValueError('Only complete experiments can be replotted')
        results=pd.read_csv(out/'results.csv')
        if len(results)!=saved['expected_cases']:raise ValueError('Result table is incomplete')
        from .research_plots import make_figures
        make_figures(results,out,saved['signature']['assumptions'])
        write_json(out/'figure_manifest.json',dict(source_run_sha256=hashlib.sha256(mf.read_bytes()).hexdigest(),
            plotting_code_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'src').glob('*plots.py')}))
        print(f'Regenerated figures from saved results: {out}',flush=True)
        return 0
    if args.n < 2 or args.seed < 0 or args.workers < 1: p.error('Use n>=2, seed>=0, workers>=1')
    if not 0<=args.cost_gap<=.001: p.error('Cost gap must lie in [0,0.001]')
    for values in (args.years,args.periods,args.modes):
        if len(values)!=len(set(values)): p.error('Duplicate years, periods or modes are not allowed')
    if args.experiment=='monte-carlo' and 'annual' in args.periods:
        p.error('Use main.py --mc-only for annual Monte Carlo with annual audits and figures; this legacy experiment CLI renders seasonal studies.')
    config,a,ev,mc=load_settings(args)
    cases=experiment_cases(args,config,a,ev)
    out=(args.output or ROOT/'outputs'/args.experiment).resolve()
    if out==ROOT or out==ROOT/'outputs' or not out.is_relative_to(ROOT/'outputs'):
        p.error('Choose a dedicated folder inside this version\'s outputs directory')
    out.mkdir(parents=True,exist_ok=True)
    files=list((ROOT/'src').glob('*.py'))+list(ROOT.glob('*.py'))+list((ROOT/'data').rglob('*.csv'))
    signature=dict(config=config,assumptions=a,ev=ev,uncertainty=mc,years=args.years,periods=args.periods,
                   modes=args.modes,experiment=args.experiment,participation_sweep=args.participation_sweep,
                   priority=args.priority,cost_gap=args.cost_gap,
                   hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    manifest=out/'run_manifest.json'
    if manifest.exists():
        prior=json.loads(manifest.read_text())
        if not args.resume: raise FileExistsError('Choose another --output or use --resume')
        if prior['signature'] != signature: raise ValueError('Inputs, code or experiment changed; use a new output folder')
    count=len(cases)*(args.n if args.experiment=='monte-carlo' else 1)
    state=dict(signature=signature,expected_cases=count,status='planned',python=platform.python_version(),
               pypsa=pypsa.__version__,highs=highspy.Highs().version(),
               method='Fixed capacities; domestic adequacy first; optional net-renewable-use priority; then variable cost. Seasonal Monte Carlo is illustrative, not annual adequacy.')
    export_tables(out,config,a,ev,mc)
    print(f'{args.experiment}: {count} cases; n={args.n if args.experiment=="monte-carlo" else 1}; outputs={out}',flush=True)
    if args.dry_run:
        if not manifest.exists(): write_json(manifest,state)
        return 0
    state['status']='running'; write_json(manifest,state)
    source=read_all(); profiles={year:build_scenario_profiles(source,year) for year in args.years}
    tasks=[]; rows=[]
    for case in cases:
        draws=range(args.n) if args.experiment=='monte-carlo' else [None]
        for draw in draws:
            name=f'{case["year"]}_{case["period"]}_{case["mode"]}_{case["participation"]:g}_{case["variant"]}'
            folder=out/name/(f'draw_{draw:05d}' if draw is not None else 'deterministic')
            marker=folder/'result.json'
            if args.resume and marker.exists():
                for f in ('hourly.csv.gz','validation.json','solver_audit.json','parameters_used.json'):
                    if not (folder/f).exists(): raise FileNotFoundError(folder/f)
                rows.append(json.loads(marker.read_text()))
            else: tasks.append((case,profiles[case['year']],mc,draw,folder,args.cost_gap))
    failures=[]
    if args.experiment=='rolling':
        from .rolling import solve_rolling_case
        worker=solve_rolling_case
    else: worker=solve_case
    def record(task, row=None, error=None):
        if error is None: rows.append(row)
        else:
            failures.append(dict(case=str(task[4]),error=repr(error)))
            write_json(out/'failures.json',failures)
        print(f'{len(rows)+len(failures)}/{count} finished; {len(failures)} failed',flush=True)
        pd.DataFrame(rows).to_csv(out/'partial_results.csv',index=False)
    if args.workers==1:
        for task in tasks:
            try: record(task,worker(task))
            except Exception as error: record(task,error=error)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs={pool.submit(worker,t):t for t in tasks}
            for future in as_completed(jobs):
                try: record(jobs[future],future.result())
                except Exception as error: record(jobs[future],error=error)
    state.update(status='failed' if failures else 'completed',successful_cases=len(rows),failed_cases=len(failures))
    write_json(manifest,state)
    if failures: raise RuntimeError(f'{len(failures)} cases failed; inspect failures.json. Complete statistics withheld.')
    results=pd.DataFrame(rows).sort_values(['Scenario','Season','Mode','Participation','Variant','Draw'])
    results.to_csv(out/'results.csv',index=False)
    export_statistics(results,out)
    if not args.no_plots:
        from .research_plots import make_figures
        make_figures(results,out,a)
    (out/'partial_results.csv').unlink(missing_ok=True)
    (out/'failures.json').unlink(missing_ok=True)
    print(f'Completed and validated {len(results)} cases.',flush=True)
    return 0
