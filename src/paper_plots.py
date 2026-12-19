"""Figures for the Kosovo operational adaptation of Owens et al. (2022)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from .combined_plots import plt,STYLE,panel,export,time_axis,SUPPLY,limits_by_column
from .addition_plots import read_hourly

MODE_COLORS={'smart':'#D87822','v2g':'#167B60','uncontrolled':'#555555'}
PERIODS=('summer','winter')


def select(table,**values):
    result=table
    for key,value in values.items():
        result=result[np.isclose(result[key],value) if isinstance(value,float) else result[key].eq(value)]
    if len(result)!=1:raise ValueError(f'Expected one result for {values}, got {len(result)}')
    return result.iloc[0]


def read_case(base,row):
    return read_hourly(base/'cases'/row.Case_ID/'hourly.csv.gz',require_vehicles=row.Scenario>2025)


def demand_lines(d):
    managed=d.get('EV_Managed_Charge_MW',pd.Series(0.,index=d.index))
    uncontrolled=d.EV_Charge_MW-managed
    if uncontrolled.min() < -1e-5:raise ValueError('Managed charging exceeds fleet charging')
    base=d.Load_MW+uncontrolled
    other=d.BESS_Charge_MW+d.PSH_Pump_MW+d.Export_MW
    total=base+managed+other
    supply=sum(d[key] for _,key,_ in SUPPLY)
    if (supply-total).abs().max()>1e-4:raise ValueError('Figure supply-demand accounting does not balance')
    return base,managed,other,total


def dispatch(base,table,share,folder,inventory):
    fig,axes=plt.subplots(3,2,figsize=(17,12))
    for i,(year,period) in enumerate((y,s) for y in (2025,2030,2035) for s in PERIODS):
        row=select(table,Scenario=year,Period=period,Family='reference' if year==2025 else 'participation',
                   Mode='uncontrolled' if year==2025 else 'v2g',Participation=0. if year==2025 else float(share))
        d=read_case(base,row);ax=axes.flat[i]
        supply=[(label,key,color) for label,key,color in SUPPLY if d[key].max()>1e-7 or (year>2025 and key=='EV_Discharge_MW')]
        ax.stackplot(d.index,*[d[k].clip(lower=0) for _,k,_ in supply],colors=[c for _,_,c in supply],labels=[l for l,_,_ in supply],alpha=.9)
        fixed,managed,other,total=demand_lines(d)
        ax.plot(d.index,fixed,'--',color='#C62828',lw=1.3,label='Base load + uncontrolled EV charging')
        ax.plot(d.index,managed,'--',color='#1565C0',lw=1.3,label='Managed EV charging')
        ax.plot(d.index,other,':',color='#7B4397',lw=1.1,label='Stationary charging + pumping + exports')
        ax.plot(d.index,total,color='black',lw=1.2,label='Total system withdrawals')
        panel(ax,i,f'{year} — {period.title()}'+(' — no EVs' if year==2025 else f' — {share:.0%} EV participation'))
        ax.set_ylabel('Power [MW]');time_axis(ax,d);ax.set_ylim(bottom=0)
    limits_by_column(axes)
    export(fig,folder/'01_dispatch_all_years_seasons',inventory,'Generation and demand with optimized EV/V2G operation',
           'Fixed capacities; optimized storage operation. V2G is supply. The three demand components sum to total withdrawals, avoiding double counting.')


def participation(table,folder,inventory):
    p=table[table.Family.eq('participation')]
    periods=[s for s in ('annual',*PERIODS) if s in p.Period.unique()]
    specs=[('Operating_Savings_EUR','Operating savings [million EUR]',1e6),
           ('Renewable_Curtailment_pct','Renewable curtailment [%]',1),
           ('Direct_CO2_Mt','Direct power-sector CO2 [Mt]',1),
           ('EV_Discharge_GWh','V2G supply [GWh]',1)]
    for period in periods:
        fig,axes=plt.subplots(4,2,figsize=(14,13))
        for col,year in enumerate((2030,2035)):
            ref=p[(p.Scenario==year)&(p.Period==period)&p.Mode.eq('uncontrolled')]
            for mode in ('smart','v2g'):
                g=pd.concat([ref,p[(p.Scenario==year)&(p.Period==period)&p.Mode.eq(mode)]]).sort_values('Participation')
                for k,(metric,label,scale) in enumerate(specs):
                    ax=axes[k,col];ax.plot(g.Participation*100,g[metric]/scale,'o-',color=MODE_COLORS[mode],label='Smart charging' if mode=='smart' else 'V2G',ms=4)
                    panel(ax,k*2+col,f'{year} — {period.title()}');ax.set_ylabel(label);ax.set_xlabel('Participating share of EV fleet [%]')
        export(fig,folder/f'02_participation_{period}',inventory,f'Operational effects of participation — {period}',
               'Savings relative to the same EV fleet with uncontrolled charging. Fixed capacities: no avoided investment. Weeks are not annualized.')


def daily_profiles(base,table,folder,inventory):
    p=table[table.Family.eq('participation')]
    shares=sorted(p.loc[p.Mode.eq('v2g'),'Participation'].unique())
    for period in [s for s in ('annual',*PERIODS) if s in p.Period.unique()]:
        fig,axes=plt.subplots(4,len(shares),figsize=(max(12,3.2*len(shares)),12),squeeze=False)
        for i,year in enumerate((2030,2035)):
            reference=read_case(base,select(p,Scenario=year,Period=period,Mode='uncontrolled'))
            ref=reference.EV_Charge_MW.groupby(reference.index.hour).mean()
            for col,share in enumerate(shares):
                d=read_case(base,select(p,Scenario=year,Period=period,Mode='v2g',Participation=float(share)))
                series=[d.EV_Managed_Charge_MW-d.EV_Managed_Discharge_MW,d.EV_Charge_MW-d.EV_Discharge_MW]
                for j,s in enumerate(series):
                    ax=axes[i*2+j,col];q=s.groupby(s.index.hour)
                    ax.fill_between(range(24),q.quantile(.05),q.quantile(.95),color='#ED9A52',alpha=.35,label='P5–P95 across days')
                    ax.plot(range(24),q.mean(),color='#D66A10',lw=1.3,label='Mean optimized net EV demand')
                    ax.plot(range(24),ref*(share if j==0 else 1),'k--',lw=1,label='Uncontrolled comparator')
                    ax.axhline(0,color='.4',lw=.6);ax.set_xticks([0,6,12,18,23]);ax.set_xlabel('Hour of day');ax.set_ylabel('Net EV demand [MW]')
                    panel(ax,(i*2+j)*len(shares)+col,f'{year} | {share:.0%} | '+('Managed EVs' if j==0 else 'Whole EV fleet'))
        # Consistent scales within each cohort/year across participation levels.
        for row in axes:
            lo=min(ax.get_ylim()[0] for ax in row);hi=max(ax.get_ylim()[1] for ax in row)
            for ax in row:ax.set_ylim(lo,hi)
        export(fig,folder/f'03_daily_net_EV_{period}',inventory,f'Daily EV service profiles — {period}',
               'Positive: charging; negative: grid injection. Bands describe variation across days, NOT Monte Carlo uncertainty or confidence intervals.')


def grids(annual=False):
    pairs=[(y,'annual') for y in (2030,2035)] if annual else [(y,s) for y in (2030,2035) for s in PERIODS]
    fig,axes=plt.subplots(1 if annual else 2,2,figsize=(15,6 if annual else 10),squeeze=False)
    return fig,axes,pairs


def value_figures(base,table,folder,inventory):
    marginal=pd.read_csv(base/'marginal_value.csv');cost=pd.read_csv(base/'cost_breakdown.csv')
    for annual in ([False,True] if table.Period.eq('annual').any() else [False]):
        suffix='annual' if annual else 'seasonal'
        fig,axes,pairs=grids(annual)
        for i,(year,period) in enumerate(pairs):
            ax=axes.flat[i];g=marginal[(marginal.Scenario==year)&(marginal.Period==period)]
            for mode in ('smart','v2g'):
                r=g[g.Mode==mode].sort_values('Participation')
                ax.plot(100*r.Participation,r.Marginal_Operating_Value_EUR_per_EV,'o-',color=MODE_COLORS[mode],label=mode.title())
            panel(ax,i,f'{year} — {period.title()}');ax.set_xlabel('Participation interval upper bound [%]')
            ax.set_ylabel('Marginal operating value [EUR/EV/'+('year' if annual else 'week')+']')
        export(fig,folder/f'04_marginal_value_{suffix}',inventory,'Marginal operational value of EV participation',
               'Finite differences between simulated participation levels; system savings, not a payment tariff. No investment savings included.')
        fig,axes,pairs=grids(annual)
        for i,(year,period) in enumerate(pairs):
            ax=axes.flat[i];g=cost[(cost.Scenario==year)&(cost.Period==period)&cost.Family.eq('participation')&cost.Mode.eq('v2g')]
            pivot=g.pivot(index='Participation',columns='Component',values='Savings_EUR').sort_index()/1e6
            pos=np.zeros(len(pivot));neg=pos.copy();x=np.arange(len(pivot))
            for j,key in enumerate(pivot):
                v=pivot[key].to_numpy()
                if np.abs(v).max()<1e-8:continue
                ax.bar(x,v,bottom=np.where(v>=0,pos,neg),color=plt.get_cmap('tab20')(j%20),label=key.replace('_Cost_EUR','').replace('_EUR','').replace('_',' '))
                pos+=np.maximum(v,0);neg+=np.minimum(v,0)
            ax.plot(x,pivot.sum(axis=1),'ko-',ms=3,label='Net operating saving')
            ax.set_xticks(x,[f'{100*p:g}' for p in pivot.index]);ax.set_xlabel('EV participation [%]');ax.set_ylabel('Operating savings [million EUR]')
            panel(ax,i,f'{year} — {period.title()}')
        export(fig,folder/f'05_cost_breakdown_{suffix}',inventory,'Sources of operating savings from V2G',
               'Positive = avoided expense / increased revenue; negative = additional expense / reduced revenue. Fixed investment is unchanged.')


def sensitivities(table,folder,inventory):
    for family in ('access','location'):
        fig,axes,pairs=grids()
        for i,(year,period) in enumerate(pairs):
            ax=axes.flat[i];g=table[(table.Scenario==year)&(table.Period==period)&table.Family.eq(family)]
            variants=list(dict.fromkeys(g.Variant));modes=['smart','v2g'] if family=='access' else ['v2g']
            for j,mode in enumerate(modes):
                values=[select(g,Mode=mode,Variant=v).Operating_Savings_EUR/1e3 for v in variants]
                ax.bar(np.arange(len(variants))+(j-(len(modes)-1)/2)*.35,values,.33,color=MODE_COLORS[mode],label=mode.title())
            ax.set_xticks(range(len(variants)),[v.replace('_','\n') for v in variants],fontsize=8)
            ax.set_ylabel('Operating savings [thousand EUR/week]');panel(ax,i,f'{year} — {period.title()}')
        export(fig,folder/f'06_{family}',inventory,'Charging infrastructure sensitivity' if family=='access' else 'V2G injection-location sensitivity',
               '50% participation. Access cases use matched uncontrolled baselines. Location limits injection only; charging access is unchanged.')
    fig,axes=plt.subplots(4,2,figsize=(15,13))
    for i,(year,period) in enumerate((y,s) for y in (2030,2035) for s in PERIODS):
        g=table[(table.Scenario==year)&(table.Period==period)&table.Family.eq('degradation')].copy()
        g['Rate']=pd.to_numeric(g.Variant);g=g.sort_values('Rate')
        for j,(key,label,scale) in enumerate([('Operating_Savings_EUR','Operating savings [thousand EUR/week]',1000),('EV_Discharge_GWh','V2G supply [MWh/week]',.001)]):
            ax=axes[i,j];ax.plot(g.Rate,g[key]/scale,'o-',color=MODE_COLORS['v2g'])
            panel(ax,i*2+j,f'{year} — {period.title()}');ax.set_ylabel(label);ax.set_xlabel('Degradation proxy [EUR/MWh exported]')
    export(fig,folder/'07_degradation',inventory,'Sensitivity to the cost of V2G battery cycling',
           '50% participation; illustrative per-MWh penalty, not a battery ageing prediction.',
           handles=[Line2D([],[],color=MODE_COLORS['v2g'],marker='o')],labels=['V2G'])


def make_all(out):
    base=Path(out)/'paper_studies';state=json.loads((base/'study_manifest.json').read_text())
    if state['status']!='completed':raise ValueError('Paper study must finish before plotting')
    table=pd.read_csv(base/'effects.csv');c=json.loads((base/'study_settings.json').read_text())
    folder=base/'figures';inventory=[]
    with plt.rc_context(STYLE):
        dispatch(base,table,c['sensitivity_participation'],folder,inventory)
        participation(table,folder,inventory)
        daily_profiles(base,table,folder,inventory)
        value_figures(base,table,folder,inventory)
        sensitivities(table,folder,inventory)
    expected=14 if table.Period.eq('annual').any() else 10
    if len(inventory)!=expected:raise ValueError(f'Unexpected paper figure count {len(inventory)}')
    for item in inventory:item['path']=str(Path(item['path']).relative_to(Path(out)))
    (base/'figure_inventory.json').write_text(json.dumps(dict(figures=inventory,count=len(inventory),
        reference='10.1039/D2YA00204C',scope='Fixed-capacity operational adaptation',verification=state['signature']['verification']),indent=2),encoding='utf-8')
