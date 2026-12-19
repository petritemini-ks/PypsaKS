"""Fixed-capacity operational experiments inspired by Owens et al. (2022).

Every benefit is relative to a matched EV-containing uncontrolled baseline.
Existing plant investment is constant; no avoided-capacity claim is computed.
"""
from pathlib import Path
import copy
import hashlib
import json
import time
import numpy as np
import pandas as pd
from .config import ROOT
from .research_cli import parser,load_settings,solve_case,write_json,export_tables
from .data_io import read_all
from .profiles import build_scenario_profiles
from .ev import fleet_parameters
from .additions import add_metrics


def read_config():
    c=json.loads((ROOT/'data/paper_study.json').read_text())
    for key in ('participation','verification_participation'):
        if sorted(set(c[key]))!=c[key] or c[key][0]!=0 or c[key][-1]!=1:
            raise ValueError('Participation must increase from 0 to 1 without duplicates')
    if c['sensitivity_participation'] not in c['participation'] or c['sensitivity_participation'] not in c['verification_participation']:
        raise ValueError('Sensitivity participation must be present in both sweep grids')
    if c['storage_mode']!='optimized' or c['priority']!='reliability_then_cost':
        raise ValueError('Paper studies require optimized storage and reliability-then-cost priority')
    for spec in c['access_cases'].values():
        for key,value in spec.items():
            if key not in ('home_access','work_access','home_charger_kw','work_charger_kw') or not np.isfinite(value):
                raise ValueError('Invalid access sensitivity')
            if (key.endswith('access') and not 0<=value<=1) or (key.endswith('kw') and value<=0):
                raise ValueError('Invalid charging fraction/power')
    for key in ('degradation_eur_per_mwh','verification_degradation_eur_per_mwh'):
        if any(not np.isfinite(v) or v<0 for v in c[key]):raise ValueError('Invalid degradation sensitivity')
    return c


def case_key(case):
    return hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()[:20]


def plan(a,ev,c,verification=False,participation_only=False):
    """Deduplicate identical solves across participation and sensitivity studies."""
    cases={};members=[]
    a=copy.deepcopy(a);a['operation']['storage_mode']='optimized'
    a['operation']['evidence_status']='Paper-study sensitivity: optimized dispatch at fixed inherited capacities; efficiencies and reservoir energy are study assumptions.'
    def add(year,period,mode,share,family,variant,changes=None,baseline=None):
        settings=dict(copy.deepcopy(ev),mode=mode,participation=share)
        settings.update(changes or {})
        case=dict(year=year,period=period,mode=mode,participation=share,variant='paper_operational',
                  assumptions=copy.deepcopy(a),ev=settings,priority=False)
        key=case_key(case);cases[key]=case
        members.append(dict(Case_ID=key,Scenario=year,Period=period,Mode=mode,
                            Participation=share,Family=family,Variant=variant,Baseline_ID=baseline))
        return key
    shares=c['verification_participation' if verification else 'participation']
    periods=('winter','summer')  # Seasonal sensitivity studies; annual main cases run separately.
    for year in (2030,2035):
        for period in periods:
            base=add(year,period,'uncontrolled',0,'participation','base')
            members[-1]['Baseline_ID']=base
            for share in shares[1:]:
                for mode in ('v2g',):
                    add(year,period,mode,share,'participation','base',baseline=base)
            if participation_only or period=='annual':continue
            p=c['sensitivity_participation']
            access={k:v for k,v in c['access_cases'].items() if not verification or k in ('base','no_work_charging')}
            for name,settings in access.items():
                ref=add(year,period,'uncontrolled',0,'access',name,settings)
                members[-1]['Baseline_ID']=ref
                for mode in ('v2g',):
                    add(year,period,mode,p,'access',name,settings,ref)
            for rate in c['verification_degradation_eur_per_mwh' if verification else 'degradation_eur_per_mwh']:
                add(year,period,'v2g',p,'degradation',str(rate),
                    {'degradation_eur_per_mwh_grid_discharge':rate},base)
            for location in c['injection_locations']:
                add(year,period,'v2g',p,'location',location,{'injection_location':location},base)
    # 2025 is solved with the SAME objective for the combined dispatch comparison.
    for period in (() if participation_only else ('winter','summer')):
        ref=add(2025,period,'uncontrolled',0,'reference','base')
        members[-1]['Baseline_ID']=ref
    return cases,pd.DataFrame(members)


def cost_components(d):
    columns=[k for k in d if k.endswith('_Cost_EUR') and k not in ('Gross_Variable_Cost_EUR','Net_Variable_Cost_EUR')]
    values={k:float(d[k].sum()) for k in columns}
    values['Export_Revenue_EUR']=-float(d.Export_Revenue_EUR.sum())
    if not np.isclose(sum(values.values()),d.Net_Variable_Cost_EUR.sum(),atol=.05,rtol=1e-8):
        raise ValueError('Component costs do not reconcile with net operating costs')
    return values


def summarize(base,members,rows,ev):
    by_id={r['Case_ID']:r for r in rows};effects=[];breakdown=[];marginal=[]
    for member in members.to_dict('records'):
        row=by_id[member['Case_ID']];ref=by_id[member['Baseline_ID']]
        saved=1e6*(ref['Net_Variable_Cost_MEUR']-row['Net_Variable_Cost_MEUR'])
        denominator=abs(ref['Net_Variable_Cost_MEUR'])*1e6
        comparable=abs(ref['Unserved_Energy_MWh']-row['Unserved_Energy_MWh'])<=.001
        effects.append(dict(member,Operating_Savings_EUR=saved,
                            Savings_pct=100*saved/denominator if denominator>1 else None,
                            Same_Served_Energy=comparable,
                            Avoided_Unserved_MWh=ref['Unserved_Energy_MWh']-row['Unserved_Energy_MWh'],
                            **{k:v for k,v in row.items() if k not in member}))
        for key,value in row['Cost_Components_EUR'].items():
            breakdown.append(dict(member,Component=key,Savings_EUR=ref['Cost_Components_EUR'][key]-value))
    effects=pd.DataFrame(effects).drop(columns=['Cost_Components_EUR'])
    for (year,period),group in effects[effects.Family.eq('participation')].groupby(['Scenario','Period']):
        reference=group[group.Mode.eq('uncontrolled')].iloc[0]
        fleet=fleet_parameters(int(year),ev)['EV_Count']
        for mode in ('v2g',):
            previous=reference
            for _,row in group[group.Mode.eq(mode)].sort_values('Participation').iterrows():
                delta=(row.Participation-previous.Participation)*fleet
                marginal.append(dict(Scenario=year,Period=period,Mode=mode,Participation=row.Participation,
                    Lower_Participation=previous.Participation,Additional_Participating_EVs=delta,
                    Marginal_Operating_Value_EUR_per_EV=(row.Operating_Savings_EUR-previous.Operating_Savings_EUR)/delta,
                    Same_Served_Energy=abs(row.Unserved_Energy_MWh-previous.Unserved_Energy_MWh)<=.001))
                previous=row
    effects.to_csv(base/'effects.csv',index=False)
    pd.DataFrame(breakdown).to_csv(base/'cost_breakdown.csv',index=False)
    pd.DataFrame(marginal).to_csv(base/'marginal_value.csv',index=False)
    return effects


def run(out,verification=False,participation_only=False):
    base=Path(out)/'paper_studies';base.mkdir(parents=True,exist_ok=True)
    config,a,ev,mc=load_settings(parser().parse_args([]));study=read_config()
    cases,members=plan(a,ev,study,verification,participation_only)
    fingerprint_files=[*ROOT.glob('*.py'),*ROOT.joinpath('src').glob('*.py'),*[f for f in ROOT.joinpath('data').rglob('*') if f.is_file()]]
    hashes={f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(fingerprint_files)}
    signature=dict(hashes=hashes,verification=verification,participation_only=participation_only)
    if (base/'study_manifest.json').exists():
        old=json.loads((base/'study_manifest.json').read_text())
        if old['signature']!=signature:raise ValueError('Paper-study code or data changed: use a new output directory')
    state=dict(signature=signature,status='running',cases=len(cases))
    write_json(base/'study_manifest.json',state)
    table_assumptions=copy.deepcopy(a)
    table_assumptions['operation']['storage_mode']='optimized'
    export_tables(base,config,table_assumptions,ev,mc)
    write_json(base/'study_settings.json',study)
    write_json(base/'case_plan.json',cases)
    members.to_csv(base/'study_membership.csv',index=False)
    source=read_all();profiles={y:build_scenario_profiles(source,y) for y in (2025,2030,2035)}
    rows=[];started=time.monotonic()
    for index,(key,case) in enumerate(cases.items(),1):
        folder=base/'cases'/key;marker=folder/'study_result.json'
        print(f'[PAPER STUDY {index}/{len(cases)}] START | {case["year"]} | {case["period"]} | {case["mode"]} | participation={case["participation"]:.0%}',flush=True)
        if marker.exists():
            for name in ('hourly.csv.gz','validation.json','solver_audit.json','parameters_used.json'):
                if not (folder/name).exists():raise ValueError('Incomplete saved paper case: '+str(folder))
            row=json.loads(marker.read_text())
        else:
            row=solve_case((case,profiles[case['year']],mc,None,folder,study['cost_mip_gap']))
            row=add_metrics(folder,row)
            d=pd.read_csv(folder/'hourly.csv.gz',index_col=0,parse_dates=True)
            row.update(Case_ID=key,Cost_Components_EUR=cost_components(d),
                       Net_Grid_Load_Peak_MW=float((d.Load_MW+d.EV_Charge_MW-d.EV_Discharge_MW).max()),
                       Managed_EV_Count=fleet_parameters(case['year'],case['ev'])['EV_Count']*case['participation'])
            write_json(marker,row)
        rows.append(row)
        write_json(base/'progress.json',dict(completed=index,total=len(cases),last_case=key))
        print(f'[PAPER STUDY {index}/{len(cases)}] DONE | elapsed {(time.monotonic()-started)/60:.1f} min',flush=True)
    summarize(base,members,rows,ev)
    state['status']='completed';write_json(base/'study_manifest.json',state)
    print(f'[PAPER STUDY] All {len(cases)} cases completed; capacities fixed, storage dispatch optimized.',flush=True)
