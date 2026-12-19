"""Chronological, paired weekly Monte Carlo dispatch under stated study assumptions.

Each realization is a perfect-foresight PyPSA dispatch problem. This module does
not introduce non-anticipativity or optimize capacities across uncertainty.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from .config import ROOT, IMPORT_CAPACITY_MW
from .scenarios import SCENARIOS
from .profiles import select_week, _build_lossless_bess_schedule
from .economics import build_economic_network, solve_with_priority, extract_economic_dispatch, summary_row
from .results import extract_storage_soc
from .pypsa_compat import release_solver_model
from .ev import configure_ev_slack
from .reporting_precision import unserved_hours

DEFAULT_CONFIG = ROOT/'data/uncertainty/monte_carlo.json'
UNITS = ('Kosova A3','Kosova A4','Kosova A5','Kosova B1','Kosova B2')
METRICS = {
    'Net_Variable_Cost_MEUR': 'million EUR/week',
    'Import_GWh': 'GWh/week', 'Export_GWh': 'GWh/week',
    'Direct_CO2_Mt': 'Mt/week', 'Renewable_GWh': 'GWh/week',
    'Renewable_Share_Domestic_pct': '% of domestic primary generation',
    'Renewable_Curtailment_pct': '% of renewable potential',
    'Unserved_Energy_MWh': 'MWh/week', 'Unserved_Hours': 'hours/week',
    'BESS_Discharge_GWh': 'GWh/week', 'PSH_Discharge_GWh': 'GWh/week',
    'BESS_Charge_GWh': 'GWh/week', 'PSH_Charge_GWh': 'GWh/week',
    'Maximum_Import_MW': 'MW',
    'EV_Charge_GWh':'GWh/week','EV_Discharge_GWh':'GWh/week',
    'EV_Driving_GWh':'GWh/week','EV_Loss_GWh':'GWh/week',
    'EV_Degradation_Cost_MEUR':'million EUR/week',
    'Grid_Withdrawal_Including_EV_GWh':'GWh/week',
    'Renewable_Curtailment_MWh':'MWh/week',
    'Wind_Curtailment_MWh':'MWh/week', 'Solar_Curtailment_MWh':'MWh/week', 'Hydro_Curtailment_MWh':'MWh/week',
    'Wind_Curtailment_pct':'% of available wind', 'Solar_Curtailment_pct':'% of available solar',
    'Hydro_Curtailment_pct':'% of available hydro',
}
HOURLY_COLUMNS = ['Load_MW','Lignite_MW','Wind_MW','Solar_MW','Hydro_MW',
    'Import_MW','Export_MW','Unserved_Demand_MW','BESS_Charge_MW','BESS_Discharge_MW',
    'PSH_Pump_MW','PSH_Discharge_MW','Net_Variable_Cost_EUR','CO2_t',
    'Wind_Potential_MW','Solar_Potential_MW','Hydro_Potential_MW']


def read_config(path=DEFAULT_CONFIG):
    c=json.loads(Path(path).read_text())
    if c.get('default_horizon') == 'annual':
        spec=c.get('annual_sampling',{})
        if (c.get('annual_hours') != 8760 or spec.get('resource_block_hours') != 168 or
                spec.get('last_block_hours') != 24 or spec.get('seed_namespace') != 1001):
            raise ValueError('Annual sampler requires 8,760 hours, 168-hour blocks, a final 24-hour block and seed namespace 1001')
    if c['days']!=7 or c['start_day']!=1 or c['seasons']!={'winter':1,'summer':7}:
        raise ValueError('This experiment requires 1–7 January and 1–7 July, 168 hours each.')
    if not isinstance(c['n_simulations'],int) or c['n_simulations']<2:
        raise ValueError('At least two realizations are required for sampling uncertainty.')
    if not isinstance(c['random_seed'],int) or c['random_seed']<0:
        raise ValueError('Seed must be a nonnegative integer.')
    if c['resource_order']!=['demand','wind','solar','hydro']:
        raise ValueError('Resource order must be demand, wind, solar, hydro.')
    corr=np.asarray(c['latent_correlation'],float)
    if corr.shape!=(4,4) or not np.allclose(corr,corr.T) or not np.allclose(np.diag(corr),1):
        raise ValueError('A symmetric 4×4 correlation matrix with unit diagonal is required.')
    np.linalg.cholesky(corr)
    for key in ('weekly_log_sigma','hourly_log_sigma'):
        values=np.asarray(c[key],float)
        if values.shape!=(4,) or not np.isfinite(values).all() or np.any(values<0):
            raise ValueError(f'Invalid {key}.')
    if not 0<=c['hourly_ar1_rho']<1 or not 0<=c['cost_mip_gap']<=.001:
        raise ValueError('Invalid persistence or solver tolerance.')
    bounds=np.asarray(c['multiplier_bounds'],float)
    if bounds.shape!=(4,2) or np.any(bounds[:,0]<=0) or np.any(bounds[:,1]<bounds[:,0]):
        raise ValueError('Invalid positive multiplier bounds.')
    for prefix,rate_key in [('thermal','thermal_forced_outage_rate'),('interface','interface_derated_fraction_of_time')]:
        q=c[rate_key];repair=c[prefix+'_mean_repair_hours']
        if not 0<=q<1 or repair<1 or q/(1-q)/repair>1:
            raise ValueError(f'Invalid {prefix} Markov-chain parameters.')
    lo,hi=c['interface_weekly_availability_range']
    if not 0<=lo<=hi<=1 or not 0<=c['interface_derated_multiplier']<=1:
        raise ValueError('Interface availability must lie in [0,1].')
    low,mode,high=c['carbon_price_triangular_eur_per_t']
    if not 0<=low<=mode<=high:
        raise ValueError('Invalid nonnegative carbon-price range.')
    if any(not np.isfinite(c[k]) or c[k]<0 for k in ('fuel_price_log_sigma','trade_price_log_sigma')):
        raise ValueError('Invalid price dispersion.')
    years=c.get('scenario_years',[2030,2035])
    if not years or len(set(years))!=len(years) or any(y not in SCENARIOS for y in years):
        raise ValueError('Select distinct supported scenario years.')
    if 'ev_uncertainty' in c:
        ev=c['ev_uncertainty']
        if not np.isfinite(ev['daily_driving_log_sigma']) or ev['daily_driving_log_sigma']<0:
            raise ValueError('Invalid driving dispersion')
        shift=ev['max_clock_shift_hours']
        if not isinstance(shift,int) or not 0<=shift<=2:raise ValueError('Clock shift must be 0, 1 or 2 hours')
        lo,hi=ev['driving_multiplier_bounds']
        if not 0<lo<=hi or not np.isfinite(hi):raise ValueError('Invalid driving multiplier bounds')
        lo,hi=ev['access_multiplier_range']
        if not 0<lo<=hi<=1:raise ValueError('Access multipliers must be in (0,1]')
    if 'regional_scarcity' in c:
        r=c['regional_scarcity']
        if not isinstance(r['enabled'],bool) or not 0<=r['interface_multiplier']<=1:
            raise ValueError('Invalid regional scarcity settings')
        if any(not np.isfinite(r[k]) or r[k]<=0 for k in ('demand_multiplier_threshold','wind_multiplier_threshold')):
            raise ValueError('Invalid regional scarcity thresholds')
    return c


def markov_availability(rng, hours, outage_fraction, mean_repair_hours):
    """Stationary two-state chain, 1=available. Geometric down-time mean in hours."""
    repair=1/mean_repair_hours
    fail=outage_fraction*repair/(1-outage_fraction)
    available=bool(rng.random()>=outage_fraction)
    out=np.empty(hours)
    for h in range(hours):
        out[h]=float(available)
        u=rng.random()
        available=(u>=fail) if available else (u<repair)
    return out


def draw_uncertainty(c, season, draw_id):
    if season == 'annual':
        from .annual_sampling import draw_annual_uncertainty
        return draw_annual_uncertainty(c, draw_id)
    # Independent deterministic stream per (season, draw), invariant to N, year,
    # process count, scheduling order and resuming an interrupted experiment.
    rng=np.random.default_rng(np.random.SeedSequence([c['random_seed'],c['seasons'][season],int(draw_id)]))
    hours=24*c['days'];chol=np.linalg.cholesky(c['latent_correlation'])
    week=chol@rng.standard_normal(4)
    z=np.empty((hours,4));z[0]=chol@rng.standard_normal(4)
    rho=c['hourly_ar1_rho']
    for h in range(1,hours):
        z[h]=rho*z[h-1]+np.sqrt(1-rho*rho)*(chol@rng.standard_normal(4))
    sw=np.asarray(c['weekly_log_sigma']);sh=np.asarray(c['hourly_log_sigma'])
    factors=np.exp(week*sw+z*sh-.5*(sw**2+sh**2))
    bounds=np.asarray(c['multiplier_bounds'])
    factors=np.clip(factors,bounds[:,0],bounds[:,1])
    outages={u:markov_availability(rng,hours,c['thermal_forced_outage_rate'],
                                  c['thermal_mean_repair_hours']) for u in UNITS}
    normal=markov_availability(rng,hours,c['interface_derated_fraction_of_time'],
                              c['interface_mean_repair_hours'])
    interface_week=rng.uniform(*c['interface_weekly_availability_range'])
    interface=interface_week*np.where(normal>0,1,c['interface_derated_multiplier'])
    prices={}
    for name,sigma in [('fuel_multiplier',c['fuel_price_log_sigma']),('trade_multiplier',c['trade_price_log_sigma'])]:
        prices[name]=float(np.exp(sigma*rng.standard_normal()-.5*sigma*sigma))
    carbon=c['carbon_price_triangular_eur_per_t']
    prices['carbon_price_eur_per_t']=float(rng.triangular(*carbon)) if carbon[0]<carbon[2] else float(carbon[0])
    return {'factors':factors,'thermal':outages,'interface':interface,'prices':prices}


def sampled_inputs(year, baseline, season, draw, assumptions):
    profile=baseline.copy() if season=='annual' else select_week(baseline,month=1 if season=='winter' else 7)
    s=SCENARIOS[year];f=draw['factors']
    profile['Load_MW']*=f[:,0]
    for j,tech in [(1,'Wind'),(2,'Solar')]:
        profile[f'{tech}_Availability_pu']=(profile[f'{tech}_Availability_pu']*f[:,j]).clip(0,1)
        cap=s.wind_mw if tech=='Wind' else s.solar_mw
        profile[f'{tech}_Potential_MW']=profile[f'{tech}_Availability_pu']*cap
    profile['Hydro_Potential_MW']=(profile.Hydro_Potential_MW*f[:,3]).clip(0,s.hydro_mw)
    profile['Hydro_Availability_pu']=profile.Hydro_Potential_MW/s.hydro_mw
    if s.bess_mw:
        charge,discharge=_build_lossless_bess_schedule(profile.index,profile.Solar_Potential_MW,s.bess_mw)
        profile['BESS_Charge_MW']=charge;profile['BESS_Discharge_MW']=discharge
    a=dict(assumptions)
    a['lignite_fuel_eur_per_mwh_th']*=draw['prices']['fuel_multiplier']
    # Common multiplicative trade-price shock preserves the buy/sell spread.
    a['import_eur_per_mwh']*=draw['prices']['trade_multiplier']
    a['export_eur_per_mwh']*=draw['prices']['trade_multiplier']
    a['carbon_price_eur_per_t']=draw['prices']['carbon_price_eur_per_t']
    return profile,a


def apply_availability(n, year, profile, draw, a):
    # The sampled potential is an absolute MW limit. Normalize it only once;
    # multiplying it again by the weekly peak would double-derate hydro.
    n.generators.loc['Hydro Aggregate', 'p_nom'] = SCENARIOS[year].hydro_mw
    n.generators_t.p_max_pu['Hydro Aggregate'] = profile.Hydro_Potential_MW / SCENARIOS[year].hydro_mw
    available_coal=np.zeros(len(profile))
    for unit in SCENARIOS[year].thermal_units:
        av=pd.Series(draw['thermal'][unit.name],index=profile.index)
        n.generators_t.p_max_pu[unit.name]=av
        if n.meta['force_thermal_online']:
            n.generators_t.p_min_pu[unit.name]=av*unit.p_min_mw/unit.p_max_mw
        available_coal+=av.to_numpy()*unit.p_max_mw
    n.generators_t.p_max_pu['Import']=draw['interface']
    if 'Export' in n.generators.index:
        n.generators_t.p_max_pu['Export']=draw['interface']
    # Recompute the bounded physical slack after outages/deratings, not before.
    if 'Unserved Demand' in n.generators.index:
        n.remove('Generator','Unserved Demand')
    supply=(available_coal+profile.Wind_Potential_MW+profile.Solar_Potential_MW+
            profile.Hydro_Potential_MW+IMPORT_CAPACITY_MW*draw['interface']-
            profile.BESS_Charge_MW+profile.BESS_Discharge_MW+profile.PSH_Discharge_MW-profile.PSH_Pump_MW)
    deficit=(profile.Load_MW-supply).clip(lower=0)
    if a['operation']['storage_mode']=='scheduled' and (deficit>profile.Load_MW+1e-7).any():
        raise ValueError('The prescribed pumping schedule itself cannot be supplied in this draw; revise the explicit storage policy.')
    if deficit.max()>1e-7:
        if 'unserved_demand' not in n.carriers.index:n.add('Carrier','unserved_demand')
        n.add('Generator','Unserved Demand',bus='Kosovo',carrier='unserved_demand',
              p_nom=float(deficit.max()),p_max_pu=deficit/deficit.max(),
              marginal_cost=a['unserved_demand_penalty_eur_per_mwh'])
    if n.meta.get('operation'):
        if 'Unserved Demand' in n.generators.index:n.remove('Generator','Unserved Demand')
        if 'unserved_demand' not in n.carriers.index:n.add('Carrier','unserved_demand')
        load=profile.Load_MW
        n.add('Generator','Unserved Demand',bus='Kosovo',carrier='unserved_demand',p_nom=float(load.max()),p_max_pu=load/load.max(),marginal_cost=a['unserved_demand_penalty_eur_per_mwh'])
    configure_ev_slack(n)
    n.meta['sampled_thermal_availability']=True
    n.meta['uncertainty_model']='paired chronological sensitivity; perfect-foresight dispatch'
    return deficit


def run_realization(year, baseline, season, draw_id, c, assumptions, directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    draw=draw_uncertainty(c,season,draw_id)
    profile,a=sampled_inputs(year,baseline,season,draw,assumptions)
    n=build_economic_network(year,profile,a,force_thermal_online=season=='summer',ev_config=c.get('ev_config'))
    deficit=apply_availability(n,year,profile,draw,a)
    try:
        audit=solve_with_priority(n,directory,cost_mip_gap=c['cost_mip_gap'])
        d,checks,compliance=extract_economic_dispatch(n,year,profile,a)
        if not n.meta.get('operation') and not n.meta.get('ev_cohorts') and float((d.Unserved_Demand_MW-deficit).abs().max())>1e-4:
            raise RuntimeError('Unserved energy differs from the bounded physical deficit.')
        if float(np.minimum(d.Unserved_Demand_MW,d.Export_MW).max())>1e-4:
            raise RuntimeError('Unserved domestic load and exports overlap.')
        # Explicit per-unit outage and available-hour summer audits.
        for unit in SCENARIOS[year].thermal_units:
            av=draw['thermal'][unit.name];key=unit.name.replace(' ','_')
            if float((d[f'{key}_MW'].to_numpy()-av*unit.p_max_mw).max())>1e-4:
                raise RuntimeError('Dispatch exceeds available capacity.')
            if n.meta['force_thermal_online'] and not np.allclose(d[f'{key}_Status'],av,atol=1e-6):
                raise RuntimeError('Summer online status must equal sampled availability.')
        soc=extract_storage_soc(n)
        for col in soc:
            store=col.removesuffix('_MWh')
            # Output labels equal PyPSA Store names plus _MWh.
            if soc[col].min() < -1e-5:
                raise RuntimeError('Negative stored energy.')
        row=summary_row(year,d,case='monte_carlo',period=season+'_week',assumptions=a)
        row.update(Season=season,Draw=int(draw_id),
            Maximum_Import_MW=float(d.Import_MW.max()),
            Mean_Thermal_Availability=float(sum(draw['thermal'][u.name].mean()*u.p_max_mw for u in SCENARIOS[year].thermal_units)/SCENARIOS[year].coal_mw),
            Fuel_Price_Multiplier=draw['prices']['fuel_multiplier'],
            Trade_Price_Multiplier=draw['prices']['trade_multiplier'],
            Carbon_Price_EUR_per_t=a['carbon_price_eur_per_t'],
            Mean_Interface_Availability=float(draw['interface'].mean()),
            Unserved_Event=int(unserved_hours(d.Unserved_Demand_MW)>0),
            Maximum_Balance_Error_MW=checks['max_balance_error_MW'],
            Objective_Reconciliation_EUR=checks['objective_reconciliation_EUR'],
            Priority_Floor_Slack_MWh=audit['final_renewable_MWh']-audit['optimal_renewable_MWh'],
            Cost_MIP_Gap=audit['stages'][-1]['mip_gap'] or 0.)
        for j,name in enumerate(c['resource_order']):row[name.capitalize()+'_Mean_Multiplier']=float(draw['factors'][:,j].mean())
        for unit in UNITS:row[unit.replace(' ','_')+'_Available_Hours']=int(draw['thermal'][unit].sum()) if unit in [u.name for u in SCENARIOS[year].thermal_units] else 0
        h=d[HOURLY_COLUMNS+[col for col in d if col.startswith('EV_')]].copy()
        h['Renewable_MW']=d.Wind_MW+d.Solar_MW+d.Hydro_MW
        h['Renewable_Curtailment_MW']=d.Wind_Curtailment_MW+d.Solar_Curtailment_MW+d.Hydro_Curtailment_MW
        h['Import_Capacity_MW']=IMPORT_CAPACITY_MW*draw['interface']
        h['Available_Lignite_MW']=sum(draw['thermal'][u.name]*u.p_max_mw for u in SCENARIOS[year].thermal_units)
        for j,name in enumerate(c['resource_order']):h[name+'_multiplier']=draw['factors'][:,j]
        for unit in SCENARIOS[year].thermal_units:h[unit.short_name+'_availability']=draw['thermal'][unit.name]
        for col in soc:h[col]=soc[col]
        h.insert(0,'Hour',np.arange(168));h.insert(0,'Draw',draw_id)
        h.to_csv(directory/'hourly.csv.gz',compression={'method':'gzip','compresslevel':9,'mtime':0},float_format='%.8f')
        (directory/'validation.json').write_text(json.dumps(checks,indent=2))
        # Commit summary last: resumable only after dispatch and audit are saved.
        (directory/'result.json').write_text(json.dumps(row,indent=2,default=lambda x:x.item()))
        return row
    finally:
        release_solver_model(n)


def describe_sample(values):
    v=np.asarray(values,float);v=v[np.isfinite(v)];n=len(v)
    if n<2:raise ValueError('At least two finite draws are needed.')
    mean=float(v.mean());sd=float(v.std(ddof=1));se=sd/np.sqrt(n)
    half=float(student_t.ppf(.975,n-1)*se)
    return dict(N=n,Mean=mean,SD=sd,MC_SE=se,Mean_CI95_Lower=mean-half,
                Mean_CI95_Upper=mean+half,P05=float(np.quantile(v,.05)),
                P50=float(np.quantile(v,.5)),P95=float(np.quantile(v,.95)),
                Minimum=float(v.min()),Maximum=float(v.max()),
                Upper_Tail_Mean_5pct=float(np.sort(v)[-max(1,int(np.ceil(.05*n))):].mean()))


def statistical_tables(results):
    summaries=[];paired=[];convergence=[]
    for (season,year),g in results.groupby(['Season','Scenario']):
        g=g.sort_values('Draw')
        for metric,unit in METRICS.items():
            if metric not in g:continue
            summaries.append(dict(Season=season,Scenario=year,Metric=metric,Unit=unit,**describe_sample(g[metric])))
            checkpoints=sorted(set([2,5,10,20,50,100,200,500,1000,len(g)]))
            for n in checkpoints:
                if 2<=n<=len(g):
                    convergence.append(dict(Season=season,Scenario=year,Metric=metric,**describe_sample(g[metric].iloc[:n])))
    for season,g in results.groupby('Season'):
        reference=int(g.Scenario.min())
        ref=g[g.Scenario.eq(reference)].set_index('Draw')
        if ref.empty:continue
        for year,s in g[g.Scenario.ne(reference)].groupby('Scenario'):
            s=s.set_index('Draw').sort_index();b=ref.reindex(s.index)
            if b.isna().all(axis=1).any():raise ValueError('Unmatched reference draws.')
            for metric,unit in METRICS.items():
                if metric not in s:continue
                delta=s[metric]-b[metric];base=float(b[metric].mean())
                stats=describe_sample(delta)
                share=metric.endswith('_pct')
                paired.append(dict(Season=season,Scenario=year,Reference=reference,Metric=metric,
                    Difference_Unit='percentage points' if share else unit,
                    Reference_Mean=base,Scenario_Mean=float(s[metric].mean()),
                    Relative_Change_of_Means_pct=100*stats['Mean']/abs(base) if not share and abs(base)>1e-9 else np.nan,
                    **stats))
    return pd.DataFrame(summaries),pd.DataFrame(paired),pd.DataFrame(convergence)
