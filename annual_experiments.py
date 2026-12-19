"""Matched fixed-capacity annual experiments with explicit provenance and audits.

No old result is overwritten. No weekly result is scaled to an annual result.
All partial/non-optimal solutions are failures, never published as case results.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import multiprocessing
import os
import platform
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, data):
    from src.research_cli import write_json as write
    write(path, data)


def code_hash():
    files = [*ROOT.glob('*.py'), *ROOT.joinpath('src').glob('*.py'), *ROOT.joinpath('analysis').glob('*.py'),
             *[f for f in ROOT.joinpath('data').rglob('*') if f.is_file()], ROOT/'requirements.txt']
    return digest({f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                   for f in sorted(files)})


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['core', 'ablations', 'duration', 'priority', 'charging', 'all'], default='core')
    p.add_argument('--case-id', help='Run one exact case ID from --check; other cases remain untouched')
    p.add_argument('--workers', type=int, default=2, choices=[1, 2])
    p.add_argument('--draws', type=int, default=0, help='0: deterministic; positive: paired annual draws per case')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cost-gap', type=float, default=.002,
                   help='Predeclared relative cost MIP gap; default 0.002 (0.2%%). Bounds are retained.')
    p.add_argument('--output', type=Path)
    p.add_argument('--check', '--dry-run', dest='check', action='store_true')
    p.add_argument('--smoke', action='store_true', help='72-hour physics checks only; never annual evidence')
    p.add_argument('--solver-time-limit-seconds', type=float, default=1200,
                   help='Limit each optimization stage; a time-limit status fails, even with an incumbent')
    p.add_argument('--require-evidence', nargs='*', choices=['thermal', 'network', 'multiweather', 'foresight'], default=[])
    return p


def plan(args):
    from src.research_cli import load_settings, parser as engine_parser
    _, a, ev, mc = load_settings(engine_parser().parse_args(['--n', str(max(2, args.draws)), '--seed', str(args.seed)]))
    a['operation']['storage_mode'] = 'optimized'
    a['operation']['solver_time_limit_seconds'] = args.solver_time_limit_seconds
    a['operation']['evidence_status'] = 'Matched fixed-capacity experiment; no investment optimization.'
    rows = []
    def add(year, mode, variant='optimized', family='core', change=None, priority=False):
        assumptions = copy.deepcopy(a)
        if change: change(assumptions['operation'])
        settings = dict(copy.deepcopy(ev), mode=mode, participation=.5)
        case = dict(year=year, period='annual', mode=mode, participation=0. if mode=='uncontrolled' else .5,
                    variant=variant, assumptions=assumptions, ev=settings, priority=priority)
        draws = range(args.draws) if args.draws else [None]
        for draw in draws:
            label = f'{year}_{mode}_{variant}' + (f'_draw_{draw+1:04d}' if draw is not None else '')
            rows.append(dict(id=label, family=family, case=case, draw=draw))
    for year in (2030, 2035):
        for mode in ('uncontrolled', 'smart', 'v2g'):
            add(year, mode)
        for mode in ('smart', 'v2g'):
            add(year, mode, 'grid_charging', 'charging', lambda op: op['battery'].update(charging_source='grid'))
            add(year, mode, 'storage_off', 'ablations', lambda op: op.update(storage_mode='off'))
            if year == 2035:
                add(year, mode, 'battery_only', 'ablations', lambda op: op.update(disabled_storage=['psh']))
                add(year, mode, 'psh_only', 'ablations', lambda op: op.update(disabled_storage=['battery']))
            for multiplier in (2., 4.):
                add(year, mode, f'battery_{int(2*multiplier)}h', 'duration',
                    lambda op, scale=multiplier: op['battery'].update(energy_capacity_multiplier=scale))
            if year == 2035:
                for hours in (4., 8.):
                    add(year, mode, f'psh_{int(hours)}h', 'duration',
                        lambda op, h=hours: op['psh'].update(working_energy_mwh=250*h))
            add(year, mode, 'renewable_priority', 'priority', priority=True)
    if args.case_id:
        rows = [r for r in rows if r['id'] == args.case_id]
        if len(rows) != 1: raise ValueError('Unknown or ambiguous --case-id; inspect --stage all --check')
    elif args.stage != 'all':
        # Include matched optimized baselines for standalone extension stages.
        rows = [r for r in rows if r['family'] in {'core', args.stage}]
    return rows, mc


def evidence_gates():
    return {
        'thermal': 'No measured ramp/start-up/minimum-up/down parameters supplied; these constraints remain inactive.',
        'network': 'No validated bus/branch/NTC dataset; national copper-plate model only.',
        'multiweather': 'One source chronology only; no multiple observed weather-year dataset supplied.',
        'foresight': 'Full-year perfect foresight; no validated rolling/forecast-error implementation in source package.',
    }


def validate_result(folder, expected_hours, case_id, persist_reporting=False):
    import numpy as np
    import pandas as pd
    from src.reporting_precision import reconcile_saved_unserved
    from src.results import thermal_limit_compliance
    from src.annual_sampling import validate_annual_index
    row = json.loads((folder/'result.json').read_text())
    solver = json.loads((folder/'solver_audit.json').read_text())
    if not solver['stages'] or any((s['status'], s['termination']) != ('ok', 'optimal') for s in solver['stages']):
        raise ValueError(f'{case_id}: all solve stages must be optimal')
    hourly_file = folder/'hourly.csv.gz'
    d = pd.read_csv(hourly_file, index_col=0, parse_dates=True)
    if len(d) != expected_hours or row['Hours'] != expected_hours:
        raise ValueError(f'{case_id}: incorrect chronological horizon')
    if expected_hours == 8760: validate_annual_index(d.index, row['Scenario'])
    if not np.isfinite(d.select_dtypes(include='number').to_numpy()).all():
        raise ValueError(f'{case_id}: nonfinite hourly output')
    if d.Balance_Error_MW.abs().max() > 1e-4:
        raise ValueError(f'{case_id}: electricity balance failure')
    if np.minimum(d.Export_MW, d.Unserved_Demand_MW).max() > 1e-4:
        raise ValueError(f'{case_id}: export and domestic shedding overlap')
    thermal = thermal_limit_compliance(row['Scenario'], d, serialized_decimal_places=9)
    if not thermal.Compliant.all(): raise ValueError(f'{case_id}: serialized thermal bound failure')
    row, correction = reconcile_saved_unserved(row, d.Unserved_Demand_MW, case=case_id)
    for field, col, scale in [('Net_Variable_Cost_MEUR','Net_Variable_Cost_EUR',1e6),
                               ('EV_Charge_GWh','EV_Charge_MW',1000),('EV_Discharge_GWh','EV_Discharge_MW',1000),
                               ('EV_Driving_GWh','EV_Driving_MW',1000),('Import_GWh','Import_MW',1000)]:
        if not np.isclose(row[field], d[col].sum()/scale, atol=1e-6, rtol=1e-9):
            raise ValueError(f'{case_id}: incorrect {field} aggregation')
    if row['Mode'] != 'v2g' and d.EV_Discharge_MW.abs().max() > 1e-7:
        raise ValueError(f'{case_id}: V2G disabled but grid injection present')
    if correction and persist_reporting:
        write_json(folder/'reporting_reconciliation.json', correction)
        write_json(folder/'result.json', row)
    return row, dict(hours=expected_hours, maximum_balance_error_MW=float(d.Balance_Error_MW.abs().max()),
        hourly_sha256=hashlib.sha256(hourly_file.read_bytes()).hexdigest(), thermal_bounds=True,
        energy_aggregation=True, all_solver_stages_optimal=True, serialized_reporting_reconciliation=correction)


def verify_completed(folder, expected_hours, case_id, expected_signature=None, expected_code_hash=None):
    """Single read-only integrity gate for resume, aggregation and external analysis."""
    a=json.loads((folder/'case_audit.json').read_text())
    if a['status']!='completed':raise ValueError(f'{case_id}: case is not completed')
    spec=a['spec']
    if a['signature']!=digest(spec):raise ValueError(f'{case_id}: saved signature does not match its inputs')
    if expected_signature is not None and a['signature']!=expected_signature:
        raise ValueError('Saved case has different code or scientific inputs; use a new output folder')
    if expected_code_hash is not None and spec['code_hash']!=expected_code_hash:
        raise ValueError(f'{case_id}: source-code hash changed')
    if spec['hours']!=expected_hours:raise ValueError(f'{case_id}: saved horizon changed')
    row,verified=validate_result(folder,expected_hours,case_id)
    if verified['hourly_sha256']!=a['validation']['hourly_sha256']:
        raise ValueError(f'{case_id}: saved hourly data checksum changed')
    c=spec['case']
    identity=dict(Case_ID=case_id,Scenario=c['year'],Mode=c['mode'],Variant=c['variant'],
                  Draw=-1 if spec['draw'] is None else spec['draw'],Participation=c['participation'],
                  Hours=expected_hours,Period='annual' if expected_hours==8760 else 'smoke72')
    for field,value in identity.items():
        if row.get(field)!=value:raise ValueError(f'{case_id}: saved result identity changed: {field}')
    solver=json.loads((folder/'solver_audit.json').read_text())
    gap=spec.get('cost_gap',.0001)
    if abs(solver['cost_solver_relative_gap_target']-gap)>1e-12:
        raise ValueError(f'{case_id}: solver cost target does not match its declared protocol')
    return row,verified


def execute(job):
    import pandas as pd
    from src.data_io import read_all
    from src.profiles import build_scenario_profiles
    from src.research_cli import solve_case, prepare_inputs
    from src.scenarios import SCENARIOS
    folder = Path(job['folder']); folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    spec = dict(case=job['case'], draw=job['draw'], hours=job['hours'], seed=job['mc']['random_seed'],
                code_hash=job['code_hash'], cost_gap=job['cost_gap'])
    signature = digest(spec)
    prior_file = folder/'case_audit.json'
    if prior_file.exists():
        try:
            prior=json.loads(prior_file.read_text())
            if prior['signature']!=signature:
                raise ValueError('Saved case has different code or scientific inputs; use a new output folder')
            if prior['status']=='completed':
                row,verified=verify_completed(folder,job['hours'],job['id'],signature,job['code_hash'])
                write_json(folder/'progress.json',dict(status='resumed',pid=os.getpid(),case_id=job['id']))
                return row,'RESUMED'
        except BaseException as exc:
            # Rejection must not invalidate or append to a prior completed case.
            rejected=folder/'rejected_attempts';rejected.mkdir(exist_ok=True)
            write_json(rejected/f'{time.time_ns()}.json',dict(error=str(exc),requested_spec=spec,
                       prior_scientific_outputs_preserved=True))
            raise
    write_json(folder/'progress.json', dict(status='starting', pid=os.getpid(), case_id=job['id']))
    with (folder/'worker.log').open('a', encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
        try:
            write_json(folder/'case_audit.json', dict(signature=signature, status='running', spec=spec))
            profile = build_scenario_profiles(read_all(), job['case']['year'])
            if job['hours'] != 8760:
                profile = profile.iloc[:job['hours']].copy()
            task = (job['case'], profile, job['mc'], job['draw'], folder, job['cost_gap'])
            actual_profile, assumptions, vehicle, actual_draw = prepare_inputs(task)
            paired_columns = ['Load_MW', 'Wind_Potential_MW', 'Solar_Potential_MW', 'Hydro_Potential_MW']
            paired_ev = {k:v for k,v in vehicle.items() if k not in {'mode','participation','participation_sweep'}}
            invariant_operation=copy.deepcopy(assumptions['operation'])
            for field in ('storage_mode','disabled_storage','evidence_status'):
                invariant_operation.pop(field,None)
            invariant_operation['battery'].pop('energy_capacity_multiplier',None)
            invariant_operation['battery'].pop('charging_source',None)
            invariant_operation['psh'].pop('working_energy_mwh',None)
            availability=None if actual_draw is None else dict(
                thermal={k:v.tolist() for k,v in actual_draw['thermal'].items()},
                interface=actual_draw['interface'].tolist())
            paired_record=dict(profiles=hashlib.sha256(actual_profile[paired_columns].to_csv().encode()).hexdigest(),
                ev=paired_ev,prices={k:v for k,v in assumptions.items() if k!='operation'},
                invariant_operation=invariant_operation,realized_availability=availability)
            paired=digest(paired_record)
            write_json(folder/'paired_input_provenance.json',dict(sha256=paired,
                excluded_interventions=['EV mode and participating fraction','storage mode and disabled carriers',
                                       'battery energy multiplier','battery charging source','PSHP working energy','objective priority'],
                invariant_inputs=paired_record))
            write_json(folder/'progress.json', dict(status='solving', pid=os.getpid(), case_id=job['id']))
            row = solve_case(task)
            # Report operating benefits only. Inherited fixed-investment fields
            # are not valid for changed energy duration and are excluded everywhere.
            row = {k:v for k,v in row.items() if not any(s in k for s in
                   ('Annualized_investment','Fixed_OM','Annual_fixed_cost','Storage_Fixed_Cost','Operating_plus_Storage'))}
            op = job['case']['assumptions']['operation']
            bess_energy = SCENARIOS[row['Scenario']].bess_mwh * op['battery'].get('energy_capacity_multiplier', 1.)
            battery_available=op['storage_mode']!='off' and 'battery' not in op.get('disabled_storage',[])
            psh_available=row['Scenario']==2035 and op['storage_mode']!='off' and 'psh' not in op.get('disabled_storage',[])
            if bess_energy: row['BESS_Equivalent_full_cycles'] = row['BESS_Discharge_GWh']*1000/bess_energy
            row.update(Case_ID=job['id'], Family=job['family'], Paired_Inputs_SHA256=paired,
                       Effective_Managed_Fraction=0. if row['Mode']=='uncontrolled' else job['case']['ev']['participation'],
                       BESS_Installed_Energy_MWh=bess_energy,
                       PSH_Installed_Energy_MWh=op['psh']['working_energy_mwh'] if row['Scenario']==2035 else 0.,
                       BESS_Available=battery_available,PSH_Available=psh_available,
                       BESS_Available_Energy_MWh=bess_energy if battery_available else 0.,
                       PSH_Available_Energy_MWh=op['psh']['working_energy_mwh'] if psh_available else 0.,
                       Cost_MIP_Relative_Gap_Target=job['cost_gap'],
                       Evidence_Scope='annual' if job['hours']==8760 else '72-hour physics smoke; not annual results',
                       Wall_Seconds=time.monotonic()-started)
            if job['hours'] != 8760: row.update(Period='smoke72', Season='smoke72')
            write_json(folder/'result.json', row)
            row, verified = validate_result(folder, job['hours'], job['id'],persist_reporting=True)
            write_json(folder/'case_audit.json', dict(signature=signature, status='completed', spec=spec,
                validation=verified, result_scope=row['Evidence_Scope'], elapsed_seconds=time.monotonic()-started))
            write_json(folder/'progress.json', dict(status='completed', pid=os.getpid(), case_id=job['id']))
            return row, 'DONE'
        except BaseException as exc:
            traceback.print_exc()
            write_json(folder/'failure.json', dict(case_id=job['id'], error=str(exc), traceback=traceback.format_exc(),
                       elapsed_seconds=time.monotonic()-started, no_accepted_result=True))
            # The authoritative completed marker is never created on failure.
            if (folder/'case_audit.json').exists():
                failed = json.loads((folder/'case_audit.json').read_text()); failed['status']='failed'
                write_json(folder/'case_audit.json', failed)
            write_json(folder/'progress.json', dict(status='failed', pid=os.getpid(), case_id=job['id']))
            raise


def differences(rows):
    """Matched contrasts; no annual result is inferred from a smoke or failed case."""
    import pandas as pd
    result = []
    index = {(r['Scenario'],r['Draw'],r['Mode'],r['Variant']):r for r in rows if r['Hours']==8760}
    for (year,draw,mode,variant), row in index.items():
        baselines = []
        if mode=='smart' and variant=='optimized': baselines.append(('charging_control','uncontrolled','optimized'))
        if mode=='v2g': baselines.append(('incremental_bidirectionality','smart',variant))
        if variant != 'optimized' and (year,draw,mode,'optimized') in index:
            baselines.append(('variant_vs_optimized',mode,'optimized'))
        for kind,bmode,bvariant in baselines:
            baseline=index.get((year,draw,bmode,bvariant))
            if not baseline: continue
            if row['Paired_Inputs_SHA256'] != baseline['Paired_Inputs_SHA256']:
                raise ValueError('Attempt to compare unmatched weather, prices or mobility inputs')
            if abs(row['EV_Driving_GWh']-baseline['EV_Driving_GWh']) > 1e-6:
                raise ValueError('Matched EV driving requirements changed')
            same = abs(row['Unserved_Energy_MWh']-baseline['Unserved_Energy_MWh']) <= .001
            result.append(dict(Scenario=year,Draw=draw,Comparison=kind,Case_ID=row['Case_ID'],Baseline_ID=baseline['Case_ID'],
                Operating_Cost_Difference_EUR=(row['Net_Variable_Cost_MEUR']-baseline['Net_Variable_Cost_MEUR'])*1e6,
                Operating_Saving_EUR=(baseline['Net_Variable_Cost_MEUR']-row['Net_Variable_Cost_MEUR'])*1e6,
                Avoided_Unserved_MWh=baseline['Unserved_Energy_MWh']-row['Unserved_Energy_MWh'],
                Same_Served_Energy=same,Same_Objective_Order=(variant=='renewable_priority')==(bvariant=='renewable_priority'),
                Interpretation='operating cost only; compare adequacy separately; fixed investment excluded'))
    interactions=[]
    for year,draw in sorted({(k[0],k[1]) for k in index}):
        keys=[(year,draw,m,v) for v in ('storage_off','optimized') for m in ('smart','v2g')]
        if not all(k in index for k in keys): continue
        a,b,c,d=(index[k] for k in keys)
        if len({r['Paired_Inputs_SHA256'] for r in (a,b,c,d)}) != 1: raise ValueError('Unmatched interaction inputs')
        if max(r['EV_Driving_GWh'] for r in (a,b,c,d))-min(r['EV_Driving_GWh'] for r in (a,b,c,d))>1e-6:
            raise ValueError('Matched interaction mobility requirements changed')
        off=(a['Net_Variable_Cost_MEUR']-b['Net_Variable_Cost_MEUR'])*1e6
        opt=(c['Net_Variable_Cost_MEUR']-d['Net_Variable_Cost_MEUR'])*1e6
        interactions.append(dict(Scenario=year,Draw=draw,V2G_Saving_Storage_Off_EUR=off,
            V2G_Saving_Optimized_Storage_EUR=opt,Substitution_Interaction_EUR=off-opt,
            All_Four_Cases_Same_Served_Energy=max(r['Unserved_Energy_MWh'] for r in (a,b,c,d))-min(r['Unserved_Energy_MWh'] for r in (a,b,c,d))<=.001))
    return pd.DataFrame(result),pd.DataFrame(interactions)


def main(argv=None):
    from parallel_runtime import worker_plan
    import highspy, linopy, pypsa
    import pandas as pd
    p=parser(); args=p.parse_args(argv)
    if args.draws<0 or args.seed<0 or args.solver_time_limit_seconds<=0: p.error('Use nonnegative draws/seed and positive time limit')
    if not 0<args.cost_gap<=.002:p.error('Use --cost-gap greater than 0 and at most 0.002 (0.2%)')
    if args.smoke and args.draws: p.error('Smoke mode is deterministic physics validation only')
    if args.require_evidence:
        raise RuntimeError('Required evidence is unavailable: '+ '; '.join(evidence_gates()[k] for k in args.require_evidence))
    jobs, mc=plan(args)
    planned=worker_plan(args.workers,annual=True); workers=min(2,planned['workers'])
    horizon=72 if args.smoke else 8760
    out=(args.output or ROOT/'outputs'/('smoke72' if args.smoke else ('matched_mc'+str(args.draws) if args.draws else 'matched_deterministic'))).resolve()
    output_root=(ROOT/'outputs').resolve()
    if not out.is_relative_to(output_root) or out==output_root: p.error('Use a dedicated folder inside this package outputs')
    report=dict(cases=[dict(id=j['id'],family=j['family'],year=j['case']['year'],mode=j['case']['mode'],variant=j['case']['variant'],draw=j['draw']) for j in jobs],
        count=len(jobs),hours_per_case=horizon,draws_per_variant=args.draws,workers=workers,
        solver_time_limit_per_stage_seconds=args.solver_time_limit_seconds,full_year_perfect_foresight=not args.smoke,
        cost_solver_relative_gap_target=args.cost_gap,
        objective='adequacy then cost; explicit priority sensitivity is separately labelled',
        evidence_gates=evidence_gates(),output=str(out),versions=dict(python=platform.python_version(),pypsa=pypsa.__version__,linopy=linopy.__version__,highs=highspy.Highs().version()))
    if args.check:
        print(json.dumps(report,indent=2)); return 0
    out.mkdir(parents=True,exist_ok=True); write_json(out/'plan.json',report)
    current_hash=code_hash(); started=time.monotonic()
    for job in jobs: job.update(folder=str(out/'cases'/job['id']),hours=horizon,mc=mc,code_hash=current_hash,cost_gap=args.cost_gap)
    rows=[];failures=[]
    print(f'[ANNUAL STUDY] {len(jobs)} cases, {horizon} hours/case, {workers} workers. {out}',flush=True)
    def record(job, answer=None, error=None):
        if error is None:
            row,action=answer;rows.append(row)
            print(f'[{len(rows)+len(failures)}/{len(jobs)}] {action} {job["id"]} | elapsed {(time.monotonic()-started)/60:.1f} min',flush=True)
        else:
            failures.append(dict(case_id=job['id'],error=str(error),log=str(Path(job['folder'])/'worker.log')))
            print(f'[{len(rows)+len(failures)}/{len(jobs)}] FAILED {job["id"]}: {error}',flush=True)
        pd.DataFrame(rows).to_csv(out/'partial_results.csv',index=False)
        write_json(out/'progress.json',dict(completed=len(rows),failed=len(failures),total=len(jobs),elapsed_seconds=time.monotonic()-started,failures=failures))
    pool=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'))
    pending={};iterator=iter(jobs)
    def fill():
        while len(pending)<workers:
            job=next(iterator,None)
            if job is None:break
            pending[pool.submit(execute,job)]=job
            print(f'[QUEUED] {job["id"]}',flush=True)
    try:
        fill()
        while pending:
            done,_=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            if not done:
                statuses=[]
                for job in pending.values():
                    f=Path(job['folder'])/'progress.json'
                    try: state=json.loads(f.read_text());statuses.append(f'{job["id"]}: {state["status"]} PID{state["pid"]}')
                    except (FileNotFoundError,json.JSONDecodeError):statuses.append(job['id']+': starting')
                print('[RUNNING] '+ ' | '.join(statuses)+f' | elapsed {(time.monotonic()-started)/60:.1f} min',flush=True)
            for future in done:
                job=pending.pop(future)
                try: record(job,answer=future.result())
                except Exception as exc: record(job,error=exc)
            fill()
    except KeyboardInterrupt:
        # A cancelled process pool must not keep solver processes running.
        for process in list(pool._processes.values()):process.terminate()
        write_json(out/'interrupted.json',dict(completed=len(rows),status='interrupted',time=time.time()))
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
    state=dict(status='failed' if failures else 'completed',requested_cases=[j['id'] for j in jobs],
        completed_cases=[r['Case_ID'] for r in rows],failures=failures,code_hash=current_hash,elapsed_seconds=time.monotonic()-started,scope='smoke72' if args.smoke else 'annual')
    write_json(out/'run_manifest.json',state)
    if failures:raise RuntimeError(f'{len(failures)} cases failed; full results withheld. Inspect {out}/progress.json')
    pd.DataFrame(rows).to_csv(out/('smoke_results.csv' if args.smoke else 'results.csv'),index=False)
    if not args.smoke:
        # Include other individually validated cases from the same output root,
        # allowing a single-case benchmark to become part of a later full run.
        all_rows=[]
        for f in (out/'cases').glob('*/case_audit.json'):
            audit=json.loads(f.read_text())
            if audit.get('status')=='completed' and audit['spec']['code_hash']==current_hash and audit['spec']['hours']==8760:
                row,_=verify_completed(f.parent,8760,f.parent.name,expected_code_hash=current_hash);all_rows.append(row)
        pd.DataFrame(all_rows).to_csv(out/'all_validated_results.csv',index=False)
        contrasts,interactions=differences(all_rows)
        contrasts.to_csv(out/'matched_differences.csv',index=False);interactions.to_csv(out/'storage_v2g_interactions.csv',index=False)
    print(f'[COMPLETE] {len(rows)} audited cases; no non-optimal results accepted.',flush=True)
    return 0
