"""43 additional figures. Original plotting modules are never edited or called here."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from .config import COLORS, FONT_SERIF
from .additions import MODES, SEASONS

plt.rcParams.update({'font.family':'serif', 'font.serif':list(FONT_SERIF),
                     'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})
MODE_COLORS = {'original':'#808080','uncontrolled':'#d55e00','smart':'#357bad','v2g':'#008060'}
YEAR_COLORS = {2030:'#d87920', 2035:'#23804d'}
EV_CHARGE = '#de73b7'
EV_DISCHARGE = '#167a72'


def read_hourly(path, require_vehicles=False):
    d = pd.read_csv(path, index_col=0, parse_dates=True)
    if require_vehicles:
        required = {'EV_Charge_MW','EV_Discharge_MW','EV_SOC_MWh','EV_Loss_MW','EV_Degradation_Cost_EUR'}
        missing = required.difference(d.columns)
        if missing or d['EV_Charge_MW'].fillna(0).sum() <= 0:
            raise ValueError(f'Main 2030/2035 figure requires solved vehicle results: {path}; missing: {sorted(missing)}')
    for col in ('EV_Charge_MW','EV_Discharge_MW','EV_SOC_MWh','EV_Loss_MW','EV_Degradation_Cost_EUR',
                'BESS_SOC_MWh','PSH_SOC_MWh','BESS_Loss_MW','PSH_Loss_MW','Unserved_Demand_MW'):
        if col not in d: d[col] = 0.
    return d


def save(fig, path, inventory):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path)+'.png', dpi=600, bbox_inches='tight')
    plt.close(fig)
    inventory.append(str(path))
    print(f'[FIGURE {len(inventory)}] {path.name}', flush=True)


def clean(ax):
    ax.grid(axis='y', alpha=.17)
    ax.set_axisbelow(True)


def chronology(ax, d):
    ax.set_xlim(d.index[0], d.index[-1]+pd.Timedelta(hours=1))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    clean(ax)


def dispatch(d, year, season, mode, path, inventory):
    fig, ax = plt.subplots(figsize=(14, 6), layout='constrained')
    items = [('Wind','Wind_MW',COLORS['wind']), ('Solar','Solar_MW',COLORS['solar']),
             ('Hydro','Hydro_MW',COLORS['hydro']), ('BESS discharge (+)','BESS_Discharge_MW',COLORS['bess']),
             ('PSHP discharge (+)','PSH_Discharge_MW',COLORS['psh']), ('V2G discharge (+)','EV_Discharge_MW',EV_DISCHARGE)]
    items += [(u,'Kosova_'+u+'_MW',COLORS[u]) for u in ('A3','A4','A5','B1','B2')]
    items += [('Import','Import_MW',COLORS['import']), ('Unserved demand','Unserved_Demand_MW','#d00000')]
    present = [(label,key,color) for label,key,color in items
               if d[key].max()>1e-7 or (key=='EV_Discharge_MW' and mode=='v2g')]
    ax.stackplot(d.index, *[d[k].clip(lower=0).to_numpy() for _,k,_ in present],
                 labels=[t for t,_,_ in present], colors=[c for _,_,c in present], alpha=.90)
    bottom = np.zeros(len(d))
    for key,label,color in [('BESS_Charge_MW','BESS charging (-)',COLORS['charge']),
                            ('PSH_Pump_MW','PSHP pumping (-)',COLORS['psh_pump']),
                            ('EV_Charge_MW','EV charging (-)',EV_CHARGE),
                            ('Export_MW','Exports (-)','#204a60')]:
        if d[key].max() > 1e-7:
            lower = bottom-d[key].clip(lower=0).to_numpy()
            ax.fill_between(d.index,bottom,lower,color=color,alpha=.8,label=label)
            bottom = lower
    ax.plot(d.index,d.Load_MW,color=COLORS['load'],lw=1.7,label='Base load')
    ax.axhline(0,color='.3',lw=.7)
    ax.set_ylabel('Power [MW]')
    title = f'{season.title()} week - {year} | {mode}'
    if season == 'summer': title += '\nAll in-service thermal units online'
    ax.set_title(title); chronology(ax,d)
    ax.legend(title='Technology / flow',frameon=False,loc='center left',bbox_to_anchor=(1.01,.5),fontsize=9)
    fig.supxlabel('Positive supply minus charging, pumping and exports equals base load. EV charging is counted once.',fontsize=9)
    save(fig,path,inventory)


def battery_panels(d,year,season,mode,path,inventory):
    fig,axes = plt.subplots(4,1,figsize=(13,10),sharex=True,layout='constrained')
    axes[0].plot(d.index,d.EV_Charge_MW,label='EV charging',color=EV_CHARGE)
    axes[0].plot(d.index,d.EV_Discharge_MW,label='V2G discharge',color=EV_DISCHARGE)
    axes[0].plot(d.index,d.EV_Driving_MW,label='Driving (battery-side)',color='.4',ls=':')
    axes[0].set_ylabel('EV power [MW]')
    for label,prefix,color in [('EV','EV',EV_DISCHARGE),('BESS','BESS',COLORS['bess']),('PSHP','PSH',COLORS['psh'])]:
        axes[1].plot(d.index,d[prefix+'_SOC_MWh'],label=label,color=color)
        axes[2].plot(d.index,d[prefix+'_Loss_MW'],label=label,color=color)
    axes[1].set_ylabel('Stored energy [MWh]'); axes[2].set_ylabel('Losses [MW]')
    axes[3].plot(d.index,d.EV_Degradation_Cost_EUR.cumsum(),color=EV_DISCHARGE,label='Cumulative V2G degradation cost')
    axes[3].set_ylabel('Cost [EUR]')
    for ax in axes: ax.legend(ncol=3,fontsize=9); chronology(ax,d)
    fig.suptitle(f'{year} {season} | {mode}: vehicle and storage operation')
    fig.supxlabel('Stationary storage retains the original lossless schedule. EV losses and V2G degradation are explicit.',fontsize=9)
    save(fig,path,inventory)


def metrics(d):
    result = dict(cost=d.Net_Variable_Cost_EUR.sum()/1e6, imports=d.Import_MW.sum()/1000,
                  co2=d.CO2_t.sum()/1000, ev_loss=d.EV_Loss_MW.sum(), degradation=d.EV_Degradation_Cost_EUR.sum())
    for tech in ('Wind','Solar','Hydro'):
        potential = d[tech+'_Potential_MW'].sum()
        energy = (d[tech+'_Potential_MW']-d[tech+'_MW']).clip(lower=0).sum()
        result[tech+'_curtailment_MWh'] = energy
        result[tech+'_curtailment_pct'] = 100*energy/potential if potential>0 else np.nan
    return result


def compare_week(frames,year,season,path,inventory):
    table = pd.DataFrame({mode:metrics(d) for mode,d in frames.items()}).T
    path.parent.mkdir(parents=True,exist_ok=True); table.to_csv(str(path)+'.csv')
    fig,axes = plt.subplots(2,3,figsize=(15,9),layout='constrained')
    labels = list(table.index); x=np.arange(len(labels))
    for ax,key,label in zip([axes[0,0],axes[0,1],axes[0,2],axes[1,1],axes[1,2]],
                           ['cost','imports','co2','ev_loss','degradation'],
                           ['Net operating cost [million EUR]','Imports [GWh]','Direct CO2 [kt]','EV losses [MWh]','V2G degradation cost [EUR]']):
        ax.bar(x,table[key],color=[MODE_COLORS[k] for k in labels]); ax.set_ylabel(label)
    ax=axes[1,0]
    for offset,tech in zip([-.25,0,.25],('Wind','Solar','Hydro')):
        ax.bar(x+offset,table[tech+'_curtailment_pct'],width=.24,label=tech,color=COLORS[tech.lower()])
    ax.set_ylabel('Curtailed / available energy [%]'); ax.legend(ncol=3,fontsize=9)
    for ax in axes.flat:
        ax.set_xticks(x,labels,rotation=15); clean(ax)
    fig.suptitle(f'{year} {season}: original case and EV strategies')
    save(fig,path,inventory)


def annual_values(d):
    primary = {t:float(d[t+'_MW'].sum()) for t in ('Lignite','Wind','Solar','Hydro')}
    injections = dict(primary)
    injections['Solar'] -= d.get('BESS_Charge_From_Solar_MW',d.BESS_Charge_MW).sum()
    for name,col in [('BESS','BESS_Discharge_MW'),('PSHP','PSH_Discharge_MW'),('V2G','EV_Discharge_MW')]:
        injections[name] = float(d[col].sum())
    demand = float((d.Load_MW+d.EV_Charge_MW).sum())
    return dict(primary={k:100*v/sum(primary.values()) for k,v in primary.items()},
                injections={k:100*v/sum(injections.values()) for k,v in injections.items()},
                storage={k:100*injections[k]/demand for k in ('BESS','PSHP','V2G')},
                trade={'Import / demand':100*d.Import_MW.sum()/demand,
                       'Export / primary generation':100*d.Export_MW.sum()/sum(primary.values())})


def annual_comparison(frames,mode,path,inventory):
    values={year:annual_values(d) for year,d in frames.items()}
    fig,axes=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    years=[2025,2030,2035]; x=np.arange(3)
    palette={'Lignite':COLORS['B2'],'Wind':COLORS['wind'],'Solar':COLORS['solar'],'Hydro':COLORS['hydro'],
             'BESS':COLORS['bess'],'PSHP':COLORS['psh'],'V2G':EV_DISCHARGE,
             'Import / demand':COLORS['import'],'Export / primary generation':'#164f63'}
    for ax,kind,title in [(axes[0,0],'primary','(a) Domestic primary generation'),
                          (axes[0,1],'injections','(b) Gross domestic grid injections')]:
        bottom=np.zeros(3)
        for tech in values[2025][kind]:
            v=np.array([values[y][kind][tech] for y in years])
            ax.bar(x,v,bottom=bottom,label=tech,color=palette[tech])
            for i,amount in enumerate(v):
                if amount>=3:ax.text(i,bottom[i]+amount/2,f'{amount:.1f}%',ha='center',va='center',fontsize=10)
            bottom+=v
        ax.set_ylim(0,125);ax.set_ylabel('Share [%]');ax.set_title(title);ax.legend(ncol=3,fontsize=9)
    for ax,kind,title,ylabel in [(axes[1,0],'storage','(c) Storage contribution to annual supply','Discharge / demand [%]'),
                               (axes[1,1],'trade','(d) Cross-border trade exposure','Ratio [%], denominators as labelled')]:
        keys=list(values[2025][kind]); width=.8/len(keys)
        for i,key in enumerate(keys):
            v=[values[y][kind][key] for y in years]
            bars=ax.bar(x+(i-(len(keys)-1)/2)*width,v,width*.94,label=key,color=palette[key])
            ax.bar_label(bars,fmt='%.2f%%',padding=3,fontsize=9)
        ax.set_title(title);ax.set_ylabel(ylabel);ax.margins(y=.25);ax.legend(fontsize=9)
    for ax in axes.flat:ax.set_xticks(x,[str(y) for y in years]);clean(ax)
    fig.suptitle(f'Annual scenario comparison: 2025 baseline; 2030 / 2035 {mode}')
    fig.supxlabel('Demand = base electricity demand + EV charging. Storage is not primary generation. PV charging BESS is excluded from direct grid injections.',fontsize=9)
    path.parent.mkdir(parents=True,exist_ok=True)
    (path.parent/(path.name+'.json')).write_text(json.dumps(values,indent=2))
    save(fig,path,inventory)


def sample_quantiles(base,n,annual=False):
    records=[]; quantiles={}
    cols=['Wind_MW','Solar_MW','Hydro_MW','EV_Charge_MW','EV_Discharge_MW','EV_SOC_MWh']
    for year in (2030,2035):
        for season in SEASONS:
            for mode in MODES:
                folder=base/'samples'/str(year)/('annual' if annual else season)/mode
                files=sorted(folder.glob('draw_*/hourly.csv.gz'))
                if len(files)!=n:raise RuntimeError(f'Expected {n} completed samples: {folder}, found {len(files)}')
                values=[]
                for file in files:
                    if not (file.parent/'result.json').exists():raise RuntimeError(f'Unvalidated sample: {file}')
                    if annual:
                        d=pd.read_csv(file,index_col=0,parse_dates=True)
                        from .annual_sampling import validate_annual_index
                        validate_annual_index(d.index,year)
                        d=d.loc[(d.index.month==(1 if season=='winter' else 7)) & (d.index.day<=7),cols]
                    else:
                        d=pd.read_csv(file,usecols=cols)
                    if len(d)!=168:raise RuntimeError(f'Expected a 168-hour sample: {file}')
                    values.append(np.column_stack([d[['Wind_MW','Solar_MW','Hydro_MW']].sum(axis=1),d[cols[3:]]]))
                q=np.quantile(np.stack(values),[.05,.5,.95],axis=0)
                quantiles[(year,season,mode)]=q
                for j,metric in enumerate(['Renewable_MW',*cols[3:]]):
                    for hour in range(168):records.append(dict(Year=year,Season=season,Mode=mode,Hour=hour,Metric=metric,
                                                           P05=q[0,hour,j],P50=q[1,hour,j],P95=q[2,hour,j]))
    pd.DataFrame(records).to_csv(base/'hourly_quantiles.csv',index=False)
    return quantiles


def monte_carlo_figures(base,n,inventory):
    q=sample_quantiles(base,n)
    for season in SEASONS:
        for mode in MODES:
            fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True,sharey=True,layout='constrained')
            ymax=max(float(q[(year,season,mode)][2,:,0].max()) for year in (2030,2035))
            for ax,year in zip(axes,(2030,2035)):
                quant=q[(year,season,mode)][:,:,0]; color=YEAR_COLORS[year]
                x=pd.date_range(f'2025-{"01" if season=="winter" else "07"}-01',periods=168,freq='h')
                ax.fill_between(x,quant[0],quant[2],color=color,alpha=.22,label='P5-P95 outcomes')
                ax.plot(x,quant[1],color=color,lw=1.5,label='Median')
                ax.set_ylabel(f'{year}\nPrimary renewable generation [MW]');ax.set_ylim(0,max(1,ymax)*1.08)
                ax.legend(ncol=2);chronology(ax,pd.DataFrame(index=x))
            fig.suptitle(f'{season.title()} week: hourly renewable outcomes | {mode} | N = {n}')
            fig.supxlabel('Wind + solar + hydro. Paired samples; pointwise percentiles are not a feasible trajectory or a confidence interval for the mean.',fontsize=9)
            save(fig,base/'renewable_generation'/f'{season}_{mode}',inventory)
        for year in (2030,2035):
            fig,axes=plt.subplots(3,3,figsize=(15,10),sharex=True,layout='constrained')
            for row,mode in enumerate(MODES):
                quant=q[(year,season,mode)];color=MODE_COLORS[mode]
                for j,label in enumerate(['EV charging [MW]','V2G discharge [MW]','Stored EV energy [MWh]'],1):
                    ax=axes[row,j-1];ax.fill_between(x,quant[0,:,j],quant[2,:,j],color=color,alpha=.2,label='P5-P95')
                    ax.plot(x,quant[1,:,j],color=color,label='Median');ax.set_title(mode+' | '+label,fontsize=10)
                    chronology(ax,pd.DataFrame(index=x));ax.set_ylim(bottom=0)
            axes[0,0].legend(ncol=2,fontsize=9)
            fig.suptitle(f'{year} {season}: EV outcome envelopes | N = {n}')
            fig.supxlabel('Pointwise outcome percentiles; not a confidence interval for the mean.',fontsize=9)
            save(fig,base/'ev_v2g'/f'{year}_{season}',inventory)
    results=pd.read_csv(base/'results.csv')
    items=[('Net_Variable_Cost_MEUR','Net cost [million EUR]'),('Import_GWh','Imports [GWh]'),
           ('Renewable_Curtailment_pct','Renewable curtailment [%]'),('Direct_CO2_Mt','Direct CO2 [Mt]'),
           ('Unserved_Energy_MWh','Unserved energy [MWh]'),('EV_Loss_GWh','EV losses [GWh]'),
           ('EV_Degradation_Cost_MEUR','V2G degradation [million EUR]'),('Export_GWh','Exports [GWh]')]
    for season in SEASONS:
        fig,axes=plt.subplots(2,4,figsize=(18,9),layout='constrained')
        groups=[results[(results.Scenario==year)&(results.Season==season)&(results.Mode==mode)]
                for year in (2030,2035) for mode in MODES]
        if any(len(g)!=n for g in groups):raise RuntimeError('Incomplete Monte Carlo comparison')
        labels=[f'{year}\n{mode}' for year in (2030,2035) for mode in MODES]
        for ax,(metric,label) in zip(axes.flat,items):
            ax.boxplot([g[metric].to_numpy() for g in groups],tick_labels=labels,showfliers=False)
            ax.set_ylabel(label);ax.tick_params(axis='x',labelsize=8,rotation=35);clean(ax)
        fig.suptitle(f'{season.title()}: strategy outcome distributions | N = {n} per group')
        fig.supxlabel('Boxes: median and interquartile range; whiskers: 1.5 IQR. Outliers retained in CSV, hidden here. Weekly samples are not annual risk estimates.',fontsize=9)
        save(fig,base/'comparison'/f'{season}_distributions',inventory)


def make_all(out,n,verification=False):
    out=Path(out);inventory=[]; annual={mode:{} for mode in MODES}
    econ=out/'reference_without_ev/economics/base'
    for year in (2030,2035):
        for season in SEASONS:
            baseline=read_hourly(econ/f'scenario_{year}'/(season+'_week')/'hourly_dispatch_and_cost.csv')
            frames={'original':baseline}
            for mode in MODES:
                folder=out/'scenarios_with_vehicles'/str(year)/mode
                d=read_hourly(folder/season/'hourly.csv.gz', require_vehicles=True); frames[mode]=d
                dispatch(d,year,season,mode,folder/(season+'_dispatch'),inventory)
                battery_panels(d,year,season,mode,folder/(season+'_battery_operation'),inventory)
            compare_week(frames,year,season,out/'scenarios_with_vehicles/comparison'/f'{year}_{season}',inventory)
        if not verification:
            for mode in MODES:
                annual[mode][year]=read_hourly(out/'scenarios_with_vehicles'/str(year)/mode/'annual/hourly.csv.gz', require_vehicles=True)
    if not verification:
        baseline=read_hourly(econ/'scenario_2025/annual/hourly_dispatch_and_cost.csv')
        for mode in MODES:
            annual[mode][2025]=baseline
            annual_comparison(annual[mode],mode,out/'scenarios_with_vehicles/comparison'/('annual_'+mode),inventory)
    monte_carlo_figures(out/'monte_carlo',n,inventory)
    expected=40 if verification else 43
    if len(inventory)!=expected:raise RuntimeError(f'Expected {expected} new figures; generated {len(inventory)}')
    relative=[str(Path(p).relative_to(out)) for p in inventory]
    (out/'new_figure_inventory.json').write_text(json.dumps(dict(new_figures=len(inventory),
          formats=['png'],dpi=600,paths=relative,original_figures='Preserved separately; not included in this count'),indent=2))
    print(f'[FIGURES] {len(inventory)} new figures saved as PNG and SVG, plus unchanged original figures.',flush=True)
