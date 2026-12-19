"""The original 31 figures plus six full-run robustness figures from saved results.

Main dispatch retains the inherited renewable-priority/storage policy. V2G
sensitivity studies explicitly use reliability-then-cost and optimized storage.
The two experiment families are labelled and never pooled as identical cases.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from . import combined_plots as cp
from .addition_plots import read_hourly
from .paper_plots import select, read_case
from .research_cli import write_json

YEARS=(2025,2030,2035)
PAIRS=[(y,s) for y in (2030,2035) for s in ('summer','winter')]
SHARES=(.1,.25,.5,.75,1.)


def inventory_file(out,name,items):
    for item in items:
        item['path']=Path(item['path']).relative_to(out).as_posix()
    write_json(Path(out)/(name+'_figure_inventory.json'),dict(count=len(items),figures=items))


def scenario_metrics(d):
    return dict(cost=d.Net_Variable_Cost_EUR.sum(),lignite=d.Lignite_MW.sum(),
        imports=d.Import_MW.sum(),exports=d.Export_MW.sum(),co2=d.CO2_t.sum(),
        renewables=sum(d[t+'_MW'].sum() for t in ('Wind','Solar','Hydro')),
        curtailment=sum(d[t+'_Curtailment_MW'].sum() for t in ('Wind','Solar','Hydro')),
        ev_charge=d.EV_Charge_MW.sum(),v2g=d.EV_Discharge_MW.sum())


def relative_change(value,reference):
    return 100*(value-reference)/abs(reference) if abs(reference)>1e-9 else np.nan


def scenario_comparison(frames,folder,inventory,annual):
    values={y:scenario_metrics(frames[y,'annual'] if annual else pd.concat([frames[y,s] for s in cp.SEASONS])) for y in YEARS}
    specs=[('cost','Net variable cost'),('lignite','Lignite generation'),('imports','Imports'),
           ('exports','Exports'),('co2','Direct domestic CO₂'),('renewables','Renewable generation'),
           ('curtailment','Renewable curtailment'),('ev_charge','EV charging demand'),('v2g','V2G discharge')]
    fig,axes=cp.plt.subplots(3,3,figsize=(14,11));table=[]
    for i,(key,title) in enumerate(specs):
        ax=axes.flat[i];absolute=i>=6
        v=[values[y][key]/1000 if absolute else relative_change(values[y][key],values[2025][key]) for y in YEARS]
        ax.bar(range(3),v,width=.62,color=[cp.YEAR_COLORS[y] for y in YEARS]);ax.axhline(0,color='.4',lw=.7)
        ax.set_xticks(range(3),[str(y) for y in YEARS]);ax.set_ylabel('Energy [GWh]' if absolute else 'Change versus 2025 [%]')
        for x,z in enumerate(v):
            if np.isfinite(z):ax.annotate(f'{z:,.2f}' if absolute else f'{z:+.1f}%',(x,z),xytext=(0,4 if z>=0 else -13),textcoords='offset points',ha='center',fontsize=10)
            else:ax.text(x,0,'n.a.',ha='center')
            table.append(dict(Scenario=YEARS[x],Metric=key,Value=values[YEARS[x]][key],Relative_change_pct=None if absolute or not np.isfinite(z) else z))
        cp.panel(ax,i,title);ax.tick_params(labelsize=10)
        finite=[z for z in v if np.isfinite(z)] or [0.]
        low=min(0.,min(finite));high=max(0.,max(finite));span=max(high-low,.01 if absolute else 1.)
        ax.set_ylim(low-(.22*span if low<0 else 0),high+.22*span)
        ax.yaxis.set_major_locator(cp.plt.MaxNLocator(nbins=5))
    cp.export(fig,folder/'03_scenario_comparison',inventory,'Scenario comparison | '+('annual results' if annual else 'two seasonal weeks combined'),
              'a–f: change versus 2025 [%]. g–i: absolute energy [GWh]. Zero benchmark: n.a. Scenario differences are not isolated V2G benefits.',
              [Patch(facecolor=cp.YEAR_COLORS[y]) for y in YEARS],[str(y) for y in YEARS])
    pd.DataFrame(table).to_csv(folder/'03_scenario_comparison.csv',index=False)


def deterministic_figures(out,verification=False):
    out=Path(out);folder=out/'combined_figures';items=[];frames={}
    for y in YEARS:
        for season in cp.SEASONS + (() if verification else ('annual',)):
            file=(out/'reference_without_ev/economics/base'/f'scenario_{y}'/('annual' if season=='annual' else season+'_week')/'hourly_dispatch_and_cost.csv' if y==2025 else
                  out/'scenarios_with_vehicles'/str(y)/'v2g'/season/'hourly.csv.gz')
            frames[y,season]=read_hourly(file,require_vehicles=y>2025)
    with cp.plt.rc_context(cp.STYLE):
        cp.input_figures(folder/'inputs',items)
        scenario_comparison(frames,folder,items,not verification)
        cp.seasonal_dispatch(frames,'v2g',folder/'seasonal/04_dispatch',items)
        cp.thermal_grid(frames,'v2g',folder/'seasonal/05_thermal_units_4x6',items)
        cp.batteries(frames,'v2g',folder/'seasonal/06_vehicle_and_storage',items)
        for number,kind in enumerate(('renewables','curtailment','operating_cost','trade'),7):
            cp.seasonal_series(frames,'v2g',kind,folder/'seasonal'/f'{number:02d}_{kind}',items)
        if not verification:cp.annual_figures(frames,'v2g',folder/'annual',items)
    assert len(items)==(10 if verification else 19)
    inventory_file(out,'deterministic',items)


def daily_profiles(base,table,folder,items):
    """Whole fleet only: four year/season rows by five participation columns."""
    p=table[table.Family.eq('participation')]
    fig,axes=cp.plt.subplots(4,5,figsize=(20,13));profiles=[]
    for row,(year,season) in enumerate(PAIRS):
        ref=read_case(base,select(p,Scenario=year,Period=season,Mode='uncontrolled'))
        baseline=(ref.EV_Charge_MW-ref.EV_Discharge_MW).groupby(ref.index.hour).mean()
        for col,share in enumerate(SHARES):
            d=read_case(base,select(p,Scenario=year,Period=season,Mode='v2g',Participation=share))
            series=d.EV_Charge_MW-d.EV_Discharge_MW
            if share==1. and not np.allclose(series,d.EV_Managed_Charge_MW-d.EV_Managed_Discharge_MW,atol=1e-5,rtol=0):
                raise ValueError('At 100% participation the whole fleet must equal the participating fleet')
            ax=axes[row,col];g=series.groupby(series.index.hour)
            low,mid,high=g.quantile(.05),g.mean(),g.quantile(.95)
            ax.fill_between(range(24),low,high,color='#F1A56A',alpha=.5,label='P5–P95 across seven days')
            ax.plot(range(24),mid,color='#ED7A23',label='Mean whole-fleet net power')
            ax.plot(range(24),baseline,'k--',lw=1,label='Uncontrolled whole-fleet reference')
            ax.axhline(0,color='.4',lw=.6);ax.set_xticks([0,6,12,18,23]);ax.set_xlabel('Hour')
            cp.panel(ax,row*5+col,f'{year} {season.title()} ({share:.0%})')
            if col==0:ax.set_ylabel('Whole-fleet net power [MW]')
            for hour in range(24):
                profiles.append(dict(Scenario=year,Season=season,Participation=share,Group='Whole fleet',Hour=hour,
                                     Mean=mid[hour],P05=low[hour],P95=high[hour],Uncontrolled_reference=baseline[hour]))
    limit=max(abs(v) for ax in axes.flat for v in ax.get_ylim())
    for ax in axes.flat:ax.set_ylim(-limit,limit)
    cp.export(fig,folder/'20_daily_profiles_all_participation',items,'Whole EV fleet at different V2G participation levels',
              'Includes nonparticipants. Positive: charging; negative: grid injection. Band: seven-day variation, not Monte Carlo. Study: reliability then cost; optimized storage.')
    pd.DataFrame(profiles).to_csv(folder/'20_daily_profiles.csv',index=False)


def study_figures(out):
    out=Path(out);base=out/'paper_studies';folder=out/'combined_figures/v2g_studies';items=[]
    state=json.loads((base/'study_manifest.json').read_text())
    if state['status']!='completed':raise ValueError('Paper study is incomplete')
    table=pd.read_csv(base/'effects.csv');p=table[table.Family.eq('participation')]
    marginal=pd.read_csv(base/'marginal_value.csv');cost=pd.read_csv(base/'cost_breakdown.csv')
    with cp.plt.rc_context(cp.STYLE):
        daily_profiles(base,table,folder,items)
        fig,axes=cp.plt.subplots(4,4,figsize=(21,15))
        for col,(year,season) in enumerate(PAIRS):
            g=p[(p.Scenario==year)&(p.Period==season)&p.Mode.isin(['uncontrolled','v2g'])].sort_values('Participation')
            for ri,(key,label,scale) in enumerate([('Operating_Savings_EUR','Operating savings [thousand EUR/week]',1000),('Renewable_Curtailment_pct','Renewable curtailment [%]',1),('Direct_CO2_Mt','Direct CO₂ [kt/week]',.001),('EV_Discharge_GWh','V2G supply [MWh/week]',.001)]):
                ax=axes[ri,col];ax.plot(g.Participation*100,g[key]/scale,'o-',color='#167B60',label='V2G');ax.set_xlabel('Participation [%]');ax.set_ylabel(label);cp.panel(ax,ri*4+col,f'{year} — {season}')
        cp.export(fig,folder/'21_participation_outcomes',items,'Operational effects of V2G participation — both seasons',
                  'Savings relative to matched uncontrolled EV fleet. Fixed capacities; optimized storage. Weekly results are not annualized.')
        fig,axes=cp.plt.subplots(2,2,figsize=(14,10))
        for i,(year,season) in enumerate(PAIRS):
            ax=axes.flat[i];g=marginal[(marginal.Scenario==year)&(marginal.Period==season)&marginal.Mode.eq('v2g')].sort_values('Participation')
            ax.plot(g.Participation*100,g.Marginal_Operating_Value_EUR_per_EV,'o-',color='#167B60',label='V2G');ax.set_xlabel('Participation interval upper bound [%]');ax.set_ylabel('Marginal operating value [EUR/EV/week]');cp.panel(ax,i,f'{year} — {season}')
        cp.export(fig,folder/'22_marginal_value',items,'Marginal operational value of V2G participation',
                  'Finite differences between participation levels; not a payment tariff or avoided investment. Check Same_Served_Energy in source tables.')
        fig,axes=cp.plt.subplots(2,2,figsize=(15,10))
        for i,(year,season) in enumerate(PAIRS):
            ax=axes.flat[i];g=cost[(cost.Scenario==year)&(cost.Period==season)&cost.Mode.eq('v2g')&cost.Family.eq('participation')]
            pivot=g.pivot(index='Participation',columns='Component',values='Savings_EUR').sort_index()/1000
            x=np.arange(len(pivot));pos=np.zeros(len(x));neg=pos.copy()
            for j,key in enumerate(pivot):
                v=pivot[key].to_numpy()
                if np.max(np.abs(v))<1e-8:continue
                ax.bar(x,v,bottom=np.where(v>=0,pos,neg),label=key.replace('_Cost_EUR','').replace('_EUR','').replace('_',' '),color=cp.plt.get_cmap('tab20')(j%20));pos+=np.maximum(v,0);neg+=np.minimum(v,0)
            ax.plot(x,pivot.sum(axis=1),'ko-',label='Net operating saving',ms=3);ax.set_xticks(x,[f'{v:.0%}' for v in pivot.index]);ax.set_ylabel('Savings [thousand EUR/week]');cp.panel(ax,i,f'{year} — {season}')
        cp.export(fig,folder/'23_cost_components',items,'Cost components of V2G operating savings',
                  'Positive: saving; negative: added expense. Matched uncontrolled EV baseline; investment is unchanged.')
        fig,axes=cp.plt.subplots(4,2,figsize=(15,15))
        for ri,(year,season) in enumerate(PAIRS):
            for ci,family in enumerate(('access','location')):
                ax=axes[ri,ci];g=table[(table.Scenario==year)&(table.Period==season)&table.Family.eq(family)&table.Mode.eq('v2g')]
                ax.bar(range(len(g)),g.Operating_Savings_EUR/1000,color='#167B60',label='V2G');ax.set_xticks(range(len(g)),[v.replace('_','\n') for v in g.Variant],fontsize=8)
                ax.set_ylabel('Savings [thousand EUR/week]');cp.panel(ax,ri*2+ci,f'{year} — {season} — {family}')
        cp.export(fig,folder/'24_charging_access_and_location',items,'V2G charging access, power and injection location',
                  '50% participation. Access variants have matched uncontrolled references. Location restricts injection, not charging.')
        fig,axes=cp.plt.subplots(4,2,figsize=(15,14))
        for ri,(year,season) in enumerate(PAIRS):
            g=table[(table.Scenario==year)&(table.Period==season)&table.Family.eq('degradation')].copy();g['rate']=pd.to_numeric(g.Variant);g=g.sort_values('rate')
            for ci,(key,label,scale) in enumerate([('Operating_Savings_EUR','Savings [thousand EUR/week]',1000),('EV_Discharge_GWh','V2G supply [MWh/week]',.001)]):
                ax=axes[ri,ci];ax.plot(g.rate,g[key]/scale,'o-',color='#167B60',label='V2G');ax.set_xlabel('Degradation penalty [EUR/MWh discharged]');ax.set_ylabel(label);cp.panel(ax,ri*2+ci,f'{year} — {season}')
        cp.export(fig,folder/'25_degradation_sensitivity',items,'Sensitivity to V2G battery degradation cost',
                  '50% participation; an assumed throughput penalty, not a battery-ageing forecast.')
    assert len(items)==6
    inventory_file(out,'study',items)


def correlation_values(inputs,outputs):
    """Spearman ranks; undefined constant series remain NaN, never false zeros."""
    result=np.full((inputs.shape[1],outputs.shape[1]),np.nan)
    for i in range(inputs.shape[1]):
        for j in range(outputs.shape[1]):
            a,b=inputs.iloc[:,i],outputs.iloc[:,j]
            keep=a.notna()&b.notna();a,b=a[keep],b[keep]
            if len(a)>2 and np.ptp(a.to_numpy())>1e-10 and np.ptp(b.to_numpy())>1e-10:
                result[i,j]=a.rank().corr(b.rank())
    return result


def unserved_energy_audit(base,group,year,season):
    """Reconcile summary MWh to the hourly 1-hour snapshots; preserve raw values."""
    rows=[];tolerance=1e-4
    for row in group.itertuples():
        path=base/'samples'/str(year)/season/'v2g'/f'draw_{int(row.Draw)+1:04d}'/'hourly.csv.gz'
        hourly=pd.read_csv(path,index_col=0,parse_dates=True)
        if len(hourly)!=168 or not hourly.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all():
            raise ValueError('Unserved-energy audit requires 168 consecutive hourly snapshots')
        power=hourly.Unserved_Demand_MW.to_numpy()
        if not np.isfinite(power).all() or power.min() < -1e-7:
            raise ValueError('Invalid unserved-demand hourly values')
        energy=float(np.maximum(power,0).sum())
        reported=float(row.Unserved_Energy_MWh)
        if not np.isfinite(reported) or abs(energy-reported)>tolerance:
            raise ValueError('Unserved-energy summary does not match saved hourly dispatch')
        rows.append(dict(Scenario=year,Season=season,Draw=int(row.Draw),Unserved_Energy_MWh=energy,
                         Reported_Unserved_Energy_MWh=reported,Shortage=energy>tolerance))
    count=sum(r['Shortage'] for r in rows)
    summary=dict(Scenario=year,Season=season,N=len(rows),Runs_with_shortages=count,
                 Mean_unserved_energy_MWh=float(np.mean([r['Unserved_Energy_MWh'] for r in rows])),
                 Maximum_unserved_energy_MWh=max(r['Unserved_Energy_MWh'] for r in rows),
                 Numerical_zero_tolerance_MWh=tolerance)
    return rows,summary


def associations(base,n,folder,items):
    from .monte_carlo import draw_uncertainty
    from .scenarios import SCENARIOS
    c=json.loads((base/'all_parameters.json').read_text())['uncertainty']
    data=pd.read_csv(base/'results.csv');inputs=['Demand','Wind','Solar PV','Hydrology','Fuel price','Carbon price','Trade price','Thermal availability','Interconnection availability']
    outcomes=['Net_Variable_Cost_MEUR','Import_GWh','Renewable_Curtailment_MWh','Unserved_Energy_MWh','EV_Charge_GWh','EV_Discharge_GWh']
    labels=['Cost','Imports','Curtailment','Unserved energy','EV charging','V2G discharge'];records=[];coefficients=[];ens_rows=[];ens_summaries=[]
    fig,axes=cp.plt.subplots(2,2,figsize=(16,14));cmap=cp.plt.get_cmap('RdBu_r').copy();cmap.set_bad('#eeeeee')
    for i,(year,season) in enumerate(PAIRS):
        g=data[(data.Scenario==year)&data.Season.eq(season)&data.Mode.eq('v2g')].sort_values('Draw')
        if len(g)!=n or set(g.Draw)!=set(range(n)):raise ValueError('Missing or duplicate Monte Carlo draws')
        rows=[]
        for draw in g.Draw:
            d=draw_uncertainty(c,season,int(draw));stress=c.get('regional_scarcity',{})
            if stress.get('enabled'):
                scarcity=(d['factors'][:,0]>stress['demand_multiplier_threshold'])&(d['factors'][:,1]<stress['wind_multiplier_threshold'])
                d['interface'][scarcity]*=stress['interface_multiplier']
            units=SCENARIOS[year].thermal_units
            thermal=sum(d['thermal'][u.name].mean()*u.p_max_mw for u in units)/sum(u.p_max_mw for u in units)
            row=list(d['factors'].mean(axis=0))+[d['prices']['fuel_multiplier'],d['prices']['carbon_price_eur_per_t'],d['prices']['trade_multiplier'],thermal,d['interface'].mean()]
            rows.append(row);records.append(dict(Scenario=year,Season=season,Draw=int(draw),**dict(zip(inputs,row))))
        audit,ens=unserved_energy_audit(base,g,year,season)
        ens_rows.extend(audit);ens_summaries.append(ens)
        outputs=g[outcomes].reset_index(drop=True).copy()
        if ens['Runs_with_shortages']==0:outputs['Unserved_Energy_MWh']=0.
        vals=correlation_values(pd.DataFrame(rows,columns=inputs),outputs)
        ax=axes.flat[i];im=ax.imshow(np.ma.masked_invalid(vals),vmin=-1,vmax=1,cmap=cmap,aspect='auto')
        for r in range(len(inputs)):
            for col in range(len(labels)):
                v=vals[r,col];ax.text(col,r,'n.a.' if not np.isfinite(v) else f'{v:.2f}',ha='center',va='center',color='white' if np.isfinite(v) and abs(v)>.65 else 'black',fontsize=9)
                coefficients.append(dict(Scenario=year,Season=season,N=n,Input=inputs[r],Outcome=labels[col],Spearman=None if not np.isfinite(v) else float(v)))
        ax.set_xticks(range(6),labels,rotation=30,ha='right');ax.set_yticks(range(len(inputs)),inputs);cp.panel(ax,i,f'{year} {season.title()} (N = {n})');ax.grid(False)
        label=(f'No unserved energy in {n} runs*' if ens['Runs_with_shortages']==0 else
               f"Shortages: {ens['Runs_with_shortages']}/{n} runs; mean {ens['Mean_unserved_energy_MWh']:.3g} MWh")
        ax.set_title(f'{cp.panel_letter(i)}) {year} {season.title()} (N = {n})\n'+label,loc='left',fontsize=10,pad=9)
    # Explicit space for one bottom colour scale and the adequacy explanation.
    fig.suptitle(f'Monte Carlo input–outcome associations | V2G | N = {n}',y=.99,fontsize=16)
    fig.subplots_adjust(left=.18,right=.98,top=.94,bottom=.18,wspace=.70,hspace=.42)
    cax=fig.add_axes([.32,.09,.48,.015]);fig.colorbar(im,cax=cax,orientation='horizontal',label='Spearman rank correlation')
    fig.text(.5,.025,'Exploratory associations, not causal effects. n.a.: constant/insufficient series. *Numerical zero: ≤0.0001 MWh/run; see unserved_energy_summary.csv.',ha='center',fontsize=9)
    path=folder/'31_input_outcome_associations'
    fig.savefig(path.with_suffix('.png'),dpi=600,facecolor='white')
    cp.plt.close(fig);items.append(dict(path=str(path),panels=4,title='Monte Carlo associations',panel_titles=[f'{y} {s}' for y,s in PAIRS]))
    pd.DataFrame(ens_rows).to_csv(folder/'unserved_energy_audit.csv',index=False)
    pd.DataFrame(ens_summaries).to_csv(folder/'unserved_energy_summary.csv',index=False)
    pd.DataFrame(records).to_csv(folder/'correlation_inputs.csv',index=False)
    pd.DataFrame(coefficients).to_csv(folder/'correlations.csv',index=False)
    print(f'[FIGURE] Correlation heatmaps complete | N={n}',flush=True)


def final_figures(out,n,verification=False):
    out=Path(out)
    if not (out/'deterministic_figure_inventory.json').exists():deterministic_figures(out,verification)
    if not (out/'study_figure_inventory.json').exists():study_figures(out)
    folder=out/'combined_figures/monte_carlo';items=[]
    with cp.plt.rc_context(cp.STYLE):
        if verification:
            cp.monte_carlo(out/'monte_carlo',n,folder,items)
            associations(out/'monte_carlo',n,folder,items)
        else:
            from .annual_outputs import make_annual_figures
            make_annual_figures(out/'monte_carlo',n,folder,items)
    assert len(items)==6
    inventory_file(out,'monte_carlo',items)
    all_items=[]
    for name in ('deterministic','study','monte_carlo'):
        all_items.extend(json.loads((out/(name+'_figure_inventory.json')).read_text())['figures'])
    expected=22 if verification else 31
    if not verification:
        extra=json.loads((out/'robustness_figure_inventory.json').read_text())['figures']
        if len(extra)!=6:raise RuntimeError('Expected six robustness figures')
        all_items.extend(extra);expected=37
    if len(all_items)!=expected:raise RuntimeError(f'Expected {expected} figures; got {len(all_items)}')
    for item in all_items:
        for ext in ('png',):
            if not (out/item['path']).with_suffix('.'+ext).is_file():raise RuntimeError('Missing figure file')
    write_json(out/'figure_inventory.json',dict(count=len(all_items),monte_carlo_n=n,
        monte_carlo_horizon='weekly' if verification else 'annual',verification=verification,
        formats=['png'],dpi=600,figures=all_items))
    print(f'[FIGURES COMPLETE] {len(all_items)} combined figures, each PNG at 600 dpi | Monte Carlo N={n}',flush=True)


def annual_only_figures(out,n):
    from .annual_outputs import make_annual_figures
    out=Path(out);items=[]
    with cp.plt.rc_context(cp.STYLE):
        make_annual_figures(out/'monte_carlo',n,out/'combined_figures/monte_carlo',items)
    if len(items)!=6:raise RuntimeError('Expected six annual Monte Carlo figures')
    inventory_file(out,'monte_carlo',items)
    write_json(out/'figure_inventory.json',dict(count=6,monte_carlo_n=n,horizon='annual',
        formats=['png'],dpi=600,figures=items))
    print('[FIGURES COMPLETE] Six annual Monte Carlo figures; PNG at 600 dpi',flush=True)
