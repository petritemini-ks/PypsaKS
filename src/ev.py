"""Fixed-fleet EV sector coupling: driving loads, batteries and bidirectional links.

All series use the existing local-clock 2025 study chronology. No fleet growth
or measured Kosovo connection profile is implied. Power is MW, energy MWh.
"""
from pathlib import Path
import copy
import json
import numpy as np
import pandas as pd
import xarray as xr
from .config import ROOT
from .pypsa_compat import dense_attribute

DEFAULT_EV = ROOT/'data/ev/ev_v2g.json'


def read_ev_config(path=DEFAULT_EV):
    c=json.loads(Path(path).read_text())
    for key in ('participation','home_access','work_access','soc_min','soc_max','initial_soc','departure_soc'):
        if not np.isfinite(c[key]) or not 0 <= c[key] <= 1:
            raise ValueError(f'Invalid EV fraction: {key}')
    if not c['soc_min'] <= c['initial_soc'] <= c['soc_max'] or not c['soc_min'] <= c['departure_soc'] <= c['soc_max']:
        raise ValueError('EV SOC bounds inconsistent.')
    for key in ('eligible_fleet','battery_kwh','annual_km','kwh_per_km','home_charger_kw','work_charger_kw'):
        if not np.isfinite(c[key]) or c[key] <= 0:raise ValueError(f'Invalid EV input: {key}')
    for key in ('charge_efficiency','discharge_efficiency'):
        if not 0 < c[key] <= 1:raise ValueError(f'Invalid EV efficiency: {key}')
    if c['degradation_eur_per_mwh_grid_discharge'] < 0:raise ValueError('Negative degradation cost.')
    if any(not 0 <= x <= 1 for x in c['adoption'].values()):raise ValueError('Invalid EV adoption.')
    if c['mode'] not in ('off','uncontrolled','smart','v2g'):raise ValueError('Invalid EV mode.')
    if c['injection_location'] not in ('both','home','work'):raise ValueError('Invalid injection location.')
    for key in ('home_hours','work_hours','driving_hours','uncontrolled_charge_hours'):
        if not c[key] or len(set(c[key])) != len(c[key]) or any(h not in range(24) for h in c[key]):
            raise ValueError(f'Invalid hourly mask: {key}')
    if set(c['home_hours']) & set(c['work_hours']):raise ValueError('Home/work masks must not overlap.')
    if set(c['driving_hours']) & (set(c['home_hours']) | set(c['work_hours'])):
        raise ValueError('Vehicles cannot charge while driving.')
    if not set(c['uncontrolled_charge_hours']) <= set(c['home_hours']):
        raise ValueError('Uncontrolled charging requires home availability.')
    return c


def fleet_parameters(year,c):
    count=c['eligible_fleet']*c['adoption'][str(year)] if c['enabled'] and c['mode']!='off' else 0.
    return dict(Scenario=year,EV_Count=count,EV_Adoption_pct=100*c['adoption'][str(year)],
        EV_Battery_MWh=count*c['battery_kwh']/1000,
        EV_Driving_GWh_per_year=count*c['annual_km']*c['kwh_per_km']/1e6,
        EV_Participation_pct=100*c['participation'])


def add_evs(n,year,c):
    c=copy.deepcopy(c);fleet=fleet_parameters(year,c)
    if not fleet['EV_Count']:return
    idx=n.snapshots
    if len(idx)%24 or idx[0].hour!=0 or not np.all(np.diff(idx.values)==np.timedelta64(1,'h')):
        raise ValueError('EV experiments require consecutive complete hourly days starting at midnight.')
    if not np.allclose(n.snapshot_weightings.stores,1):raise ValueError('EV requires hourly store weights.')
    n.add('Carrier','EV')
    n.meta['ev_config']=c;n.meta['ev_fleet']=fleet;n.meta['ev_cohorts']=[]
    participation=0. if c['mode']=='uncontrolled' else c['participation']
    for cohort,fraction,flex in [('Managed',participation,True),('Uncontrolled',1-participation,False)]:
        if fraction<=0:continue
        count=fleet['EV_Count']*fraction;e=count*c['battery_kwh']/1000
        name='EV '+cohort;bus=name+' Battery';store=name+' Store'
        n.add('Bus',bus,carrier='EV')
        daily_factors=np.asarray(c.get('sampled_daily_driving_multipliers',[1.]*(len(idx)//24)))
        shifts=np.asarray(c.get('sampled_daily_clock_shifts',[0]*(len(idx)//24)))
        if len(daily_factors)!=len(idx)//24 or len(shifts)!=len(idx)//24:
            raise ValueError('Sampled EV days do not match snapshots')
        clock=(idx.hour.to_numpy()-np.repeat(shifts,24))%24
        emin=pd.Series(c['soc_min'],index=idx)
        emin.loc[clock==c['departure_check_hour']]=c['departure_soc']
        n.add('Store',store,bus=bus,carrier='EV',e_nom=e,e_initial=e*c['initial_soc'],
              e_cyclic=False,e_min_pu=emin,e_max_pu=c['soc_max'])
        # Consumption is battery-side; charging and V2G losses are separate.
        daily=count*c['annual_km']*c['kwh_per_km']/365/1000*np.repeat(daily_factors,24)
        driving=pd.Series(np.where(np.isin(clock,c['driving_hours']),daily/len(c['driving_hours']),0),index=idx)
        n.add('Load',name+' Driving',bus=bus,carrier='EV',p_set=driving)
        charges=[];discharges=[]
        for location in ('home','work'):
            rating=count*c[location+'_charger_kw']*c[location+'_access']/1000
            if rating<=0:continue
            mask=pd.Series(np.isin(clock,c[location+'_hours']).astype(float),index=idx)
            ch=name+' '+location+' Charge';dis=name+' '+location+' V2G'
            if flex:
                lower=0.;upper=mask
            else:
                power=pd.Series(np.where(np.isin(clock,c['uncontrolled_charge_hours']),daily/c['charge_efficiency']/len(c['uncontrolled_charge_hours']),0),index=idx) if location=='home' else pd.Series(0.,index=idx)
                if (power>rating*mask+1e-7).any():raise ValueError('Uncontrolled schedule exceeds connected charger capacity.')
                lower=upper=power/rating
            n.add('Link',ch,bus0='Kosovo',bus1=bus,carrier='EV',p_nom=rating,
                  p_min_pu=lower,p_max_pu=upper,efficiency=c['charge_efficiency'])
            charges.append(ch)
            if flex and c['mode']=='v2g' and c['injection_location'] in ('both',location):
                # p_nom is battery-side so delivered grid rating equals charger rating.
                n.add('Link',dis,bus0=bus,bus1='Kosovo',carrier='EV',p_nom=rating/c['discharge_efficiency'],
                      p_max_pu=mask,efficiency=c['discharge_efficiency'],
                      marginal_cost=c['degradation_eur_per_mwh_grid_discharge']*c['discharge_efficiency'])
                discharges.append(dis)
        n.meta['ev_cohorts'].append(dict(name=name,store=store,driving=name+' Driving',
            energy=e,count=count,charges=charges,discharges=discharges,flexible=flex))
    configure_ev_slack(n)


def configure_ev_slack(n):
    """Domestic load shedding must be endogenous once EV flexibility is present."""
    if not n.meta.get('ev_cohorts'):return
    if 'Unserved Demand' in n.generators.index:n.remove('Generator','Unserved Demand')
    if 'unserved_demand' not in n.carriers.index:n.add('Carrier','unserved_demand')
    load=n.loads_t.p_set['Kosovo Load']
    n.add('Generator','Unserved Demand',bus='Kosovo',carrier='unserved_demand',
          p_nom=float(load.max()),p_max_pu=load/load.max(),
          marginal_cost=n.meta['economics_assumptions']['unserved_demand_penalty_eur_per_mwh'])


def add_ev_constraints(n):
    if not n.meta.get('ev_cohorts'):return
    m=n.model;p=m.variables['Link-p'];e=m.variables['Store-e']
    ld=next(d for d in p.dims if d!='snapshot');ed=next(d for d in e.dims if d!='snapshot')
    c=n.meta['ev_config']
    for i,g in enumerate(n.meta['ev_cohorts']):
        # Fix end SOC to initial SOC, so the week cannot mine initial energy.
        m.add_constraints(e.sel({ed:g['store'],'snapshot':n.snapshots[-1]})==n.meta.get('terminal_energy',{}).get(g['store'],g['energy']*c['initial_soc']),name=f'EV-terminal-{i}')
        if not g['discharges']:continue
        # Conservative aggregate direction: cannot manufacture renewable uptake
        # by charging and discharging the same managed fleet simultaneously.
        # PyPSA reserves hyphenated variable names for Component-attribute
        # results. Older releases would interpret "EV-charge-mode" as an EV
        # component and raise KeyError during solution assignment. Keep this
        # auxiliary binary in Linopy, outside PyPSA's component namespace.
        u=m.add_variables(binary=True,coords=[pd.Index(n.snapshots,name='snapshot')],name=f'ev_charge_mode_{i}')
        ch=p.sel({ld:g['charges']}).sum(ld);dis=p.sel({ld:g['discharges']}).sum(ld)
        chcap=dense_attribute(n,'Link','p_max_pu')[g['charges']].mul(n.links.loc[g['charges'],'p_nom']).sum(axis=1)
        discap=dense_attribute(n,'Link','p_max_pu')[g['discharges']].mul(n.links.loc[g['discharges'],'p_nom']).sum(axis=1)
        ca=xr.DataArray(chcap.to_numpy(),coords={'snapshot':n.snapshots},dims='snapshot')
        da=xr.DataArray(discap.to_numpy(),coords={'snapshot':n.snapshots},dims='snapshot')
        m.add_constraints(ch<=ca*u,name=f'EV-charge-direction-{i}')
        # Equivalent form avoids scalar-minus-Variable on older Linopy.
        m.add_constraints(dis + da*u <= da, name=f'EV-discharge-direction-{i}')


def ev_loss_expression(n):
    if not n.meta.get('ev_cohorts'):return 0.
    p=n.model.variables['Link-p'];ld=next(d for d in p.dims if d!='snapshot')
    names=[name for g in n.meta['ev_cohorts'] for name in g['charges']+g['discharges']]
    weights=xr.DataArray(1-n.links.loc[names,'efficiency'].to_numpy(),coords={ld:names},dims=ld)
    return (p.sel({ld:names})*weights).sum()


def extract_ev(n):
    d=pd.DataFrame(0.,index=n.snapshots,columns=['EV_Charge_MW','EV_Discharge_MW','EV_Driving_MW',
        'EV_Loss_MW','EV_SOC_MWh','EV_Managed_Charge_MW','EV_Managed_Discharge_MW','EV_Degradation_Cost_EUR'])
    checks={};c=n.meta.get('ev_config')
    if not c:return d,checks
    for i,g in enumerate(n.meta['ev_cohorts']):
        ch=n.links_t.p0[g['charges']].sum(axis=1)
        dis=-n.links_t.p1[g['discharges']].sum(axis=1) if g['discharges'] else pd.Series(0.,index=n.snapshots)
        driving=n.loads_t.p_set[g['driving']];soc=n.stores_t.e[g['store']]
        loss=ch*(1-c['charge_efficiency'])+dis*(1/c['discharge_efficiency']-1)
        previous=soc.shift(1);previous.iloc[0]=n.stores.loc[g['store'],'e_initial']
        residual=soc-previous-(c['charge_efficiency']*ch-dis/c['discharge_efficiency']-driving)
        checks[f'ev_{i}_energy_balance_MWh']=float(residual.abs().max())
        checks[f'ev_{i}_terminal_error_MWh']=abs(float(soc.iloc[-1]-n.meta.get('terminal_energy',{}).get(g['store'],g['energy']*c['initial_soc'])))
        min_soc=dense_attribute(n,'Store','e_min_pu')[g['store']]*g['energy']
        checks[f'ev_{i}_soc_violation_MWh']=float(max(0,(min_soc-soc).max(),(soc-g['energy']*c['soc_max']).max()))
        checks[f'ev_{i}_simultaneous_MW']=float(np.minimum(ch,dis).max())
        for key,series in [('EV_Charge_MW',ch),('EV_Discharge_MW',dis),('EV_Driving_MW',driving),('EV_Loss_MW',loss),('EV_SOC_MWh',soc)]:d[key]+=series
        if g['flexible']:
            d['EV_Managed_Charge_MW']+=ch;d['EV_Managed_Discharge_MW']+=dis
    d['EV_Degradation_Cost_EUR']=d.EV_Discharge_MW*c['degradation_eur_per_mwh_grid_discharge']
    initial=sum(float(n.stores.loc[g['store'],'e_initial']) for g in n.meta['ev_cohorts'])
    checks['ev_fleet_energy_closure_MWh']=abs(float((d.EV_Charge_MW-d.EV_Discharge_MW-d.EV_Driving_MW-d.EV_Loss_MW).sum())-float(d.EV_SOC_MWh.iloc[-1])+initial)
    if max(checks.values(),default=0)>1e-4:raise RuntimeError(f'EV validation failed: {checks}')
    return d,checks
