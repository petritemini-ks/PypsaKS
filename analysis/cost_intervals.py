"""Read audited cases and expose conservative matched-cost bound intervals.

This reporting utility never modifies case files or changes the running model.
Run after the experiment: python analysis/cost_intervals.py outputs/matched_deterministic
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def saving_interval(baseline, treatment):
    """Enclose the difference of two unknown optima from valid solver bounds."""
    b = baseline['Lower_Dual_Bound_EUR']
    t = treatment['Lower_Dual_Bound_EUR']
    if b is None or t is None:
        return None, None
    return b-treatment['Upper_Objective_EUR'], baseline['Upper_Objective_EUR']-t


def interaction_interval(off_smart,off_v2g,optimized_smart,optimized_v2g):
    """Conservative bounds on V2G value without minus with stationary storage."""
    off_low,off_high=saving_interval(off_smart,off_v2g)
    on_low,on_high=saving_interval(optimized_smart,optimized_v2g)
    if off_low is None or on_low is None:return None,None
    return off_low-on_high,off_high-on_low


def scientific_pair(invariant_inputs):
    """Separate the computation budget from otherwise identical physical inputs.

    The original signature and provenance remain untouched. Cost-gap targets,
    objective status and achieved bounds are checked independently by export().
    A documented seed/heuristic adapter is also allowed after source and option
    validation; no physical setting is removed from the matched comparison.
    """
    from annual_experiments import digest
    inputs=copy.deepcopy(invariant_inputs)
    allowance=inputs['invariant_operation'].pop('solver_time_limit_seconds',None)
    search=inputs['invariant_operation'].pop('solver_search',None)
    if search is not None:validate_search_record(search)
    return digest(inputs), allowance


def validate_search_record(search):
    required={'random_seed','mip_heuristic_effort','applied_stage','adapter_sha256'}
    if set(search)!=required or search['applied_stage']!='net_variable_cost_EUR':
        raise ValueError('Unrecognized solver-search metadata')
    if type(search['random_seed']) is not int or not 0<=search['random_seed']<=2147483647:
        raise ValueError('Invalid solver-search seed')
    if not math.isfinite(search['mip_heuristic_effort']) or not 0<=search['mip_heuristic_effort']<=1:
        raise ValueError('Invalid solver-search heuristic effort')
    current=hashlib.sha256(Path(__file__).with_name('solver_search.py').read_bytes()).hexdigest()
    if search['adapter_sha256']!=current:raise ValueError('Solver adapter source hash changed')


def export(base):
    import pandas as pd
    from annual_experiments import verify_completed,write_json,differences,digest
    base=Path(base).resolve()
    if not base.is_relative_to(ROOT/'outputs'):raise ValueError('Select a result folder inside this package outputs')
    rows=[];bound_rows=[];bounds={}
    hashes=set();targets=set();pairing_records=[]
    for marker in sorted((base/'cases').glob('*/case_audit.json')):
        a=json.loads(marker.read_text())
        if a['status']!='completed' or a['spec']['hours']!=8760:continue
        r,v=verify_completed(marker.parent,8760,marker.parent.name)
        if v['hourly_sha256']!=a['validation']['hourly_sha256']:raise ValueError('Hourly output hash changed')
        hashes.add(a['spec']['code_hash'])
        paired=json.loads((marker.parent/'paired_input_provenance.json').read_text())
        if digest(paired['invariant_inputs'])!=paired['sha256'] or paired['sha256']!=r['Paired_Inputs_SHA256']:
            raise ValueError('Paired-input provenance digest changed')
        search=paired['invariant_inputs']['invariant_operation'].get('solver_search')
        physical_pair,time_allowance=scientific_pair(paired['invariant_inputs'])
        pairing_records.append(dict(case_id=r['Case_ID'],original_pair_sha256=paired['sha256'],
                                    scientific_inputs_sha256=physical_pair,
                                    solver_time_limit_per_stage_seconds=time_allowance,
                                    solver_search_adapter=search))
        target=float(a['spec'].get('cost_gap',.0001));targets.add(target)
        if search is not None:
            from src.numerics import MIP_FEASIBILITY_TOLERANCE,PRIMAL_FEASIBILITY_TOLERANCE
            application=json.loads((marker.parent/'solver_search_application.json').read_text())
            expected=dict(solver_name='highs',threads=2,mip_rel_gap=target,mip_abs_gap=1e-5,
                          mip_feasibility_tolerance=MIP_FEASIBILITY_TOLERANCE,
                          primal_feasibility_tolerance=PRIMAL_FEASIBILITY_TOLERANCE,
                          log_to_console=False,time_limit=float(time_allowance),
                          random_seed=search['random_seed'],mip_heuristic_effort=search['mip_heuristic_effort'])
            if application['adapter']!=search or application['frozen_source_sha256']!=a['spec']['code_hash']:
                raise ValueError('Solver search application differs from signed case metadata')
            if application['exact_cost_stage_options']!=expected:
                raise ValueError('Unapproved solver option, gap or feasibility-tolerance change')
        elif (marker.parent/'solver_search_application.json').exists():
            raise ValueError('Unexplained solver search application in an unsigned case')
        s=json.loads((marker.parent/'solver_audit.json').read_text())['stages'][-1]
        if s['stage']!='net_variable_cost_EUR' or (s['status'],s['termination'])!=('ok','optimal'):
            raise ValueError('Only optimal cost stages may be compared')
        upper=float(s['objective']);raw=s.get('dual_bound')
        if not math.isfinite(upper):raise ValueError('Nonfinite solver objective')
        reconstructed=r['Net_Variable_Cost_MEUR']*1e6
        reconciliation=upper-reconstructed
        if abs(reconciliation)>max(1e-3,abs(upper)*1e-9):
            raise ValueError('Solver objective does not reconcile with audited hourly operating costs')
        lower=float(raw) if raw is not None else None
        if lower is not None:
            if not math.isfinite(lower) or lower>upper+max(1e-5,abs(upper)*1e-9):raise ValueError('Invalid solver bound')
            lower=min(lower,upper)
            achieved_gap=(upper-lower)/max(abs(upper),1e-10)
            if not math.isclose(achieved_gap,float(s['mip_gap']),rel_tol=1e-7,abs_tol=1e-9):
                raise ValueError('Reported solver gap does not match its objective bounds')
            if achieved_gap>target+1e-9:raise ValueError('Achieved cost gap exceeds its declared target')
        row=dict(Case_ID=r['Case_ID'],Scenario=r['Scenario'],Mode=r['Mode'],Variant=r['Variant'],Draw=r['Draw'],
            Upper_Objective_EUR=upper,Lower_Dual_Bound_EUR=lower,
            Absolute_Objective_Gap_EUR=upper-lower if lower is not None else None,
            Relative_Gap=s.get('mip_gap'),Unserved_Energy_MWh=r['Unserved_Energy_MWh'],
            Solver_Time_Limit_Per_Stage_Seconds=time_allowance,
            Solver_Random_Seed=search['random_seed'] if search else 0,
            Solver_Heuristic_Effort=search['mip_heuristic_effort'] if search else .05,
            Original_Paired_Inputs_SHA256=paired['sha256'],Scientific_Inputs_SHA256=physical_pair,
            Cost_Gap_Target=target,Objective_Hourly_Reconciliation_Error_EUR=reconciliation,
            Bound_Source='HiGHS MIP incumbent and dual bound; subject to solver feasibility tolerances')
        # This local copy is solely for comparison. Never rewrite result.json or
        # its original digest to conceal a changed runtime allowance.
        r=dict(r);r['Paired_Inputs_SHA256']=physical_pair
        bounds[r['Case_ID']]=row;bound_rows.append(row);rows.append(r)
    if len(hashes)>1:raise ValueError('Do not pool cases from different code hashes')
    if len(targets)>1:raise ValueError('Do not pool cases from different declared cost-gap protocols')
    contrasts,interactions=differences(rows)
    contrasts.to_csv(base/'analysis_matched_differences.csv',index=False)
    lookup={(r['Scenario'],r['Draw'],r['Mode'],r['Variant']):r['Case_ID'] for r in rows}
    interaction_rows=[]
    for r in interactions.to_dict('records'):
        cases=[bounds[lookup[(r['Scenario'],r['Draw'],mode,variant)]]
               for variant in ('storage_off','optimized') for mode in ('smart','v2g')]
        low,high=interaction_interval(*cases)
        r.update(Interaction_Lower_Bound_EUR=low,Interaction_Upper_Bound_EUR=high,
            Positive_Substitution_Exceeds_Solver_Bounds=bool(low is not None and low>0 and r['All_Four_Cases_Same_Served_Energy']),
            Negative_Substitution_Exceeds_Solver_Bounds=bool(high is not None and high<0 and r['All_Four_Cases_Same_Served_Energy']),
            Interpretation='Numerical bounds on a four-case operating-cost contrast; not statistical uncertainty or investment benefit')
        interaction_rows.append(r)
    pd.DataFrame(interaction_rows).to_csv(base/'analysis_storage_v2g_interactions.csv',index=False)
    interval_rows=[]
    for r in contrasts.to_dict('records'):
        b,t=bounds[r['Baseline_ID']],bounds[r['Case_ID']]
        low,high=saving_interval(b,t)
        available=low is not None
        r.update(Saving_Lower_Bound_EUR=low,Saving_Upper_Bound_EUR=high,
            Positive_Saving_Exceeds_Solver_Bounds=bool(available and low>0 and r['Same_Served_Energy'] and r['Same_Objective_Order']),
            Interpretation='Solver-bound interval, not statistical uncertainty; same served energy and objective order required for an operating-saving claim')
        interval_rows.append(r)
    dest=base/'analysis';dest.mkdir(exist_ok=True)
    pd.DataFrame(bound_rows).to_csv(dest/'annual_solver_objective_bounds.csv',index=False)
    pd.DataFrame(interval_rows).to_csv(dest/'matched_savings_solver_bounds.csv',index=False)
    write_json(dest/'cost_bounds_provenance.json',dict(completed_cases=len(rows),code_hashes=sorted(hashes),
        cost_gap_targets=sorted(targets),paired_input_provenance_verified=True,
        matched_inputs_exclusion='runtime allowance and explicitly verified solver-search seed/heuristic adapter only; original signatures preserved',
        per_case_pairing_and_runtime_allowance=pairing_records,
        objective_and_achieved_gap_reconciled=True,
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        formula='saving interval=[baseline dual bound-treatment incumbent,baseline incumbent-treatment dual bound]',
        same_served_energy_tolerance_MWh=.001,statistical_confidence_interval=False))
    print(f'Exported {len(rows)} objective bounds and {len(interval_rows)} matched comparisons to {dest}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    export(p.parse_args().output)
