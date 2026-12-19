"""Scenario comparison figures drawn from validated hourly data, never stitched PNGs.

Layout reference: Lyu et al., Nature Energy (2026), doi:10.1038/s41560-026-02073-y.
Only the presentation is informed by that paper, not its industrial model.
"""
from pathlib import Path
import calendar
import json
import string
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from .config import COLORS
from .scenarios import SCENARIOS
from .addition_plots import read_hourly, annual_values, sample_quantiles
from .additions import MODES

YEARS = (2025, 2030, 2035)
SEASONS = ('summer', 'winter')
MODE_NAMES = {'uncontrolled': 'Uncontrolled charging', 'smart': 'Smart charging', 'v2g': 'V2G'}
EV_CHARGE, EV_DISCHARGE = '#CC79A7', '#00796B'
YEAR_COLORS = {2025: '#35699C', 2030: '#D47826', 2035: '#23804D'}
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
         'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
         'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 9,
         'axes.spines.top': False, 'axes.spines.right': False,
         'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'}


FIGURE_SOURCES = Path(__file__).resolve().parents[1] / 'data' / 'sources' / 'figure_sources.csv'


def figure_sources(stem):
    """Data-source line registered for one figure file name; empty when none."""
    try:
        table = pd.read_csv(FIGURE_SOURCES)
        row = table.loc[table['Figure'] == str(stem), 'Sources']
        return '' if row.empty else 'Sources: ' + str(row.iloc[0])
    except Exception:
        return ''


def source_line(fig, stem, y_inches=.05):
    """Write the registered source line at the bottom of a figure; return its height in inches."""
    lines = textwrap.wrap(figure_sources(stem), max(40, int(fig.get_figwidth() * 20)))
    if lines:
        fig.text(.5, y_inches / fig.get_figheight(), '\n'.join(lines), ha='center', va='bottom',
                 fontsize=6.5, color='#444444')
    return .13 * len(lines)


def panel_letter(number):
    label = ''
    while number >= 0:
        label = string.ascii_lowercase[number % 26] + label
        number = number // 26 - 1
    return label


def panel(ax, number, title):
    ax.set_title(f'{panel_letter(number)}) {title}', loc='left', pad=9)
    ax.grid(axis='y', alpha=.16)
    ax.set_axisbelow(True)


def time_axis(ax, d, annual=False):
    ax.set_xlim(d.index[0], d.index[-1] + pd.Timedelta(hours=1))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2) if annual else mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b' if annual else '%d %b'))


def limits_by_column(axes):
    for column in np.asarray(axes).T:
        lo = min(ax.get_ylim()[0] for ax in column)
        hi = max(ax.get_ylim()[1] for ax in column)
        for ax in column: ax.set_ylim(lo, hi)


def export(fig, path, inventory, title, note='', handles=None, labels=None):
    """One bottom legend; reserve physical space for legend rows and the note."""
    if handles is None:
        entries = {}
        for ax in fig.axes:
            h, l = ax.get_legend_handles_labels()
            for artist, label in zip(h, l): entries.setdefault(label, artist)
            if ax.get_legend() is not None: ax.get_legend().remove()
        labels, handles = list(entries), list(entries.values())
    ncol = min(5, len(handles)) if handles else 1
    rows = int(np.ceil(len(handles) / ncol)) if handles else 0
    height = fig.get_figheight()
    path = Path(path)
    extra = source_line(fig, path.name)  # data sources from data/sources/figure_sources.csv
    bottom_inches = .64 + rows * .24 + extra
    fig.suptitle(title, fontsize=14, y=1 - .12 / height)
    fig.tight_layout(rect=(0, bottom_inches / height, 1, 1 - .52 / height), h_pad=2, w_pad=2)
    if handles:
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, (.45 + extra) / height),
                   ncol=ncol, frameon=False, columnspacing=1.4, handlelength=2)
    if note: fig.text(.5, (.14 + extra) / height, note, ha='center', va='bottom', fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ('png',):
        target = path.with_suffix('.' + fmt)
        temporary = target.with_suffix(target.suffix + '.part')
        fig.savefig(temporary, format=fmt, dpi=600, facecolor='white')
        temporary.replace(target)
    inventory.append({'path': str(path), 'panels': len(fig.axes), 'title': title,
                      'panel_titles': [ax.get_title(loc='left') for ax in fig.axes]})
    plt.close(fig)
    print(f'[FIGURE {len(inventory)}] {path.name}: PNG at 600 dpi', flush=True)


SUPPLY = [('Wind', 'Wind_MW', COLORS['wind']), ('Solar PV', 'Solar_MW', COLORS['solar']),
          ('Hydro', 'Hydro_MW', COLORS['hydro']),
          ('BESS discharge', 'BESS_Discharge_MW', COLORS['bess']),
          ('PSHP discharge', 'PSH_Discharge_MW', COLORS['psh']),
          ('V2G discharge', 'EV_Discharge_MW', EV_DISCHARGE)] + [
          ('Kosova ' + u, 'Kosova_' + u + '_MW', COLORS[u]) for u in ('A3','A4','A5','B1','B2')] + [
          ('Import', 'Import_MW', COLORS['import']), ('Unserved demand', 'Unserved_Demand_MW', '#D00000')]
WITHDRAWALS = [('BESS charging', 'BESS_Charge_MW', COLORS['charge']),
               ('PSHP pumping', 'PSH_Pump_MW', COLORS['psh_pump']),
               ('EV charging', 'EV_Charge_MW', EV_CHARGE), ('Export', 'Export_MW', '#164E63')]


def dispatch_panel(ax, d, year, mode):
    selected = [(label, key, color) for label,key,color in SUPPLY
                if d[key].max() > 1e-7 or (key == 'EV_Discharge_MW' and year > 2025 and mode == 'v2g')]
    ax.stackplot(d.index, *[d[key].clip(lower=0).to_numpy() for _,key,_ in selected],
                 colors=[c for _,_,c in selected], labels=[l for l,_,_ in selected], alpha=.9)
    bottom = np.zeros(len(d))
    for label,key,color in WITHDRAWALS:
        if d[key].max() <= 1e-7: continue
        next_bottom = bottom - d[key].clip(lower=0).to_numpy()
        ax.fill_between(d.index, bottom, next_bottom, color=color, alpha=.85, label=label+' (-)')
        bottom = next_bottom
    ax.plot(d.index, d.Load_MW, color=COLORS['load'], lw=1.25, label='Base electricity load')
    ax.axhline(0, color='.3', lw=.6)
    ax.set_ylabel('Power [MW]'); time_axis(ax,d)


def seasonal_dispatch(frames, mode, path, inventory):
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    for i,(year,season) in enumerate((y,s) for y in YEARS for s in SEASONS):
        ax=axes.flat[i]; dispatch_panel(ax,frames[year,season],year,mode)
        panel(ax,i,f'{year} {season.title()}')
    limits_by_column(axes)
    export(fig,path,inventory,'Seasonal electricity dispatch: 2025, 2030 and 2035',
           'Positive supply minus charging, pumping and exports equals base load. Summer: all in-service thermal units online.')


def thermal_cases():
    return [(year,unit,season) for year in YEARS for unit in SCENARIOS[year].thermal_units for season in SEASONS]


def thermal_grid(frames, mode, path, inventory):
    cases=thermal_cases()
    if len(cases)>24: raise ValueError('Thermal portfolio exceeds the requested 24-panel layout')
    fig,axes=plt.subplots(6,4,figsize=(20,19))
    for i,(year,unit,season) in enumerate(cases):
        ax=axes.flat[i];d=frames[year,season];prefix=unit.name.replace(' ','_')
        ax.axhspan(unit.p_min_mw,unit.p_max_mw,color=COLORS[unit.short_name],alpha=.09)
        ax.axhline(unit.p_min_mw,color='.45',ls='--',lw=.8)
        ax.axhline(unit.p_max_mw,color='.3',ls=':',lw=.8)
        ax.plot(d.index,d[prefix+'_MW'],color=COLORS[unit.short_name],lw=1.25)
        offline=d[prefix+'_Status']<.5
        if offline.any(): ax.fill_between(d.index,0,unit.p_max_mw,where=offline,color='.8',alpha=.4)
        panel(ax,i,f'{unit.name} ({year}) — {season.title()}')
        ax.text(.98,.97,f'Online limits: {unit.p_min_mw:g}–{unit.p_max_mw:g} MW',
                transform=ax.transAxes,ha='right',va='top',fontsize=8)
        ax.set_ylim(0,unit.p_max_mw*1.18);ax.set_ylabel('Power [MW]');time_axis(ax,d)
    for ax in axes.flat[len(cases):]: ax.set_visible(False)
    h=[Line2D([],[],color=COLORS[u],label='Kosova '+u) for u in ('A3','A4','A5','B1','B2')]
    h += [Line2D([],[],color='.45',ls='--',label='Minimum when online'),
          Line2D([],[],color='.3',ls=':',label='Maximum'),Patch(facecolor='.8',label='Offline')]
    export(fig,path,inventory,'Thermal-unit operation | '+MODE_NAMES[mode],
           '2030/2035 dispatch includes vehicles. Retired units are omitted. Minimum generation applies only when online.',
           h,[a.get_label() for a in h])


def seasonal_series(frames,mode,kind,path,inventory):
    specs={
        'renewables': ([(t+'_MW',t,COLORS[t.lower()]) for t in ('Wind','Solar','Hydro')],'Renewable generation [MW]'),
        'curtailment': ([(t+'_Curtailment_MW',t,COLORS[t.lower()]) for t in ('Wind','Solar','Hydro')],'Curtailed power [MW]'),
        'operating_cost': ([('Gross_Variable_Cost_EUR','Gross cost','#AF553F'),('Export_Revenue_EUR','Export revenue','#23804D'),('Net_Variable_Cost_EUR','Net cost','#35699C')],'Cost [thousand EUR/h]'),
        'trade': ([('Import_MW','Import',COLORS['import']),('Export_MW','Export','#164E63')],'Power [MW]')}
    items,ylabel=specs[kind];fig,axes=plt.subplots(3,2,figsize=(16,12))
    for i,(year,season) in enumerate((y,s) for y in YEARS for s in SEASONS):
        ax=axes.flat[i];d=frames[year,season]
        if kind=='renewables':
            ax.stackplot(d.index,*[d[key].to_numpy() for key,_,_ in items],
                         labels=[label for _,label,_ in items],colors=[color for _,_,color in items],alpha=.9)
            ax.set_ylim(bottom=0)
        else:
            for key,label,color in items:
                ax.plot(d.index,d[key]/(1000 if kind=='operating_cost' else 1),label=label,color=color,lw=1.1)
        panel(ax,i,f'{year} {season.title()}');ax.set_ylabel(ylabel);time_axis(ax,d)
    limits_by_column(axes)
    export(fig,path,inventory,('Seasonal renewable generation' if kind=='renewables' else kind.replace('_',' ').title()+' | '+MODE_NAMES[mode]),
           '2025: reference without EVs. 2030 and 2035: vehicle-inclusive cases; identical capacities across charging strategies.')


def batteries(frames,mode,path,inventory):
    cases=[(y,s) for y in (2030,2035) for s in SEASONS]
    fig,axes=plt.subplots(4,4,figsize=(21,14))
    for col,(year,season) in enumerate(cases):
        d=frames[year,season]
        for key,label,color in [('EV_Charge_MW','EV charging',EV_CHARGE),('EV_Discharge_MW','V2G discharge',EV_DISCHARGE),('EV_Driving_MW','Driving consumption','#555555')]:
            axes[0,col].plot(d.index,d[key],label=label,color=color)
        for tech,label,color in [('EV','EV',EV_DISCHARGE),('BESS','BESS',COLORS['bess']),('PSH','PSHP',COLORS['psh'])]:
            axes[1,col].plot(d.index,d[tech+'_SOC_MWh'],label=label,color=color)
            axes[2,col].plot(d.index,d[tech+'_Loss_MW'],label=label,color=color)
        axes[3,col].plot(d.index,d.EV_Degradation_Cost_EUR.cumsum(),label='V2G degradation cost',color=EV_DISCHARGE)
        for row,(name,label) in enumerate([('Vehicle flows','Power [MW]'),('Stored energy','Energy [MWh]'),('Conversion losses','Loss [MW]'),('Cumulative degradation','Cost [EUR]')]):
            ax=axes[row,col];panel(ax,row*4+col,f'{year} — {season.title()} — {name}');ax.set_ylabel(label);time_axis(ax,d)
    for row in axes:
        ymax=max(ax.get_ylim()[1] for ax in row)
        for ax in row: ax.set_ylim(0,max(ymax,.01))
    export(fig,path,inventory,'Vehicle and storage operation | '+MODE_NAMES[mode],
           'EV losses are explicit. BESS and PSHP retain the prescribed lossless schedule; zero V2G is valid when not dispatched.')


def outcome_comparison(frames_by_mode,path,inventory,annual=False):
    from .addition_plots import metrics
    cases=[(2025,'reference')]+[(y,m) for y in (2030,2035) for m in MODES]
    specs=[('cost','Net operating cost [million EUR]'),('imports','Imports [GWh]'),('co2','Direct CO2 [kt]'),
           ('curtailment','Renewable curtailment [%]'),('ev_loss','EV losses [MWh]'),('degradation','V2G degradation [EUR]')]
    periods=('annual',) if annual else SEASONS
    fig,axes=plt.subplots(6,len(periods),figsize=(8*len(periods),19),squeeze=False)
    rows=[]
    for col,period in enumerate(periods):
        values=[]
        for year,mode in cases:
            d=frames_by_mode[MODES[0] if year==2025 else mode][year,period]
            v=metrics(d);potential=sum(d[t+'_Potential_MW'].sum() for t in ('Wind','Solar','Hydro'))
            v['curtailment']=100*sum(v[t+'_curtailment_MWh'] for t in ('Wind','Solar','Hydro'))/potential if potential else np.nan
            values.append(v);rows.append(dict(Year=year,Mode=mode,Period=period,**v))
        for row,(key,label) in enumerate(specs):
            ax=axes[row,col];ax.bar(np.arange(len(cases)),[v[key] for v in values],color=[YEAR_COLORS[y] for y,m in cases])
            ax.set_xticks(np.arange(len(cases)),[f'{y}\n'+('reference' if m=='reference' else m) for y,m in cases],rotation=20)
            panel(ax,row*len(periods)+col,period.title()+' — '+label.split(' [')[0]);ax.set_ylabel(label)
    export(fig,path,inventory,('Annual' if annual else 'Seasonal')+' comparison of years and charging strategies',
           '2025 reference has no vehicles. Curtailment denominator: available renewable energy. Storage is not primary generation.',
           handles=[Patch(facecolor=YEAR_COLORS[y]) for y in YEARS],labels=[str(y) for y in YEARS])
    pd.DataFrame(rows).to_csv(Path(path).with_suffix('.csv'),index=False)


def annual_figures(frames,mode,folder,inventory):
    from .trade_benchmark import monthly_benchmark
    from .storage_economics import storage_fixed_costs
    from .economics import read_assumptions
    a=read_assumptions()
    for kind in ('monthly_generation','monthly_cost','monthly_trade','annual_storage','annual_curtailment','hourly_cost','trade_duration','storage_cost'):
        if kind=='storage_cost':
            storage_cost_and_losses(frames,folder/kind,inventory,a)
            continue
        fig,axes=plt.subplots(1,3,figsize=(18,6))
        for i,year in enumerate(YEARS):
            d=frames[year,'annual'];m=d.resample('MS').sum();ax=axes[i];x=np.arange(12)
            if kind=='monthly_generation':
                bottom=np.zeros(12)
                for label,key,color in SUPPLY:
                    if d[key].max()<=1e-7:continue
                    v=m[key].to_numpy()/1000;ax.bar(x,v,bottom=bottom,color=color,label=label);bottom+=v
                ax.set_ylabel('Gross supply [GWh/month]')
            elif kind=='monthly_cost':
                bottom=np.zeros(12)
                costcols=[c for c in d if c.endswith('_Cost_EUR') and c not in ('Net_Variable_Cost_EUR','Gross_Variable_Cost_EUR')]
                palette={'Lignite':COLORS['B2'],'Wind':COLORS['wind'],'Solar':COLORS['solar'],'Hydro':COLORS['hydro'],
                         'Import':COLORS['import'],'BESS':COLORS['bess'],'PSH':COLORS['psh'],'EV_Degradation':EV_DISCHARGE}
                for j,key in enumerate(costcols):
                    v=m[key].to_numpy()/1e6
                    if np.abs(v).max()<=1e-9:continue
                    label=key.removesuffix('_Cost_EUR');ax.bar(x,v,bottom=bottom,color=palette.get(label,plt.get_cmap('tab20')(j%20)),label=label.replace('_',' '));bottom+=v
                ax.bar(x,-m.Export_Revenue_EUR/1e6,color='#164E63',label='Export revenue (-)')
                ax.plot(x,m.Net_Variable_Cost_EUR/1e6,'ko-',ms=3,label='Net operating cost');ax.set_ylabel('Million EUR/month')
            elif kind=='monthly_trade':
                ax.bar(x-.2,m.Import_MW/1000,.4,color=COLORS['import'],label='Model import')
                ax.bar(x+.2,m.Export_MW/1000,.4,color='#164E63',label='Model export')
                b=monthly_benchmark(year)
                for tech,color in [('Import','#A13D67'),('Export','#555555')]:
                    ax.plot(x,b[tech+'_benchmark_MWh']/1000,ls='--',color=color,label=tech+' reference')
                ax.set_ylabel('Traded energy [GWh/month]')
            elif kind in ('annual_storage','annual_curtailment','hourly_cost'):
                if kind=='annual_storage':
                    items=[(t+'_SOC_MWh',l,c) for t,l,c in [('EV','EV',EV_DISCHARGE),('BESS','BESS',COLORS['bess']),('PSH','PSHP',COLORS['psh'])]];ylabel='Stored energy [MWh]'
                elif kind=='annual_curtailment':
                    items=[(t+'_Curtailment_MW',t,COLORS[t.lower()]) for t in ('Wind','Solar','Hydro')];ylabel='Curtailed power [MW]'
                else:
                    items=[('Net_Variable_Cost_EUR','Net operating cost','#35699C'),('Import_Cost_EUR','Import expenditure',COLORS['import']),('Export_Revenue_EUR','Export revenue','#23804D')];ylabel='Thousand EUR/h'
                for key,label,color in items:ax.plot(d.index,d[key]/(1000 if kind=='hourly_cost' else 1),color=color,label=label,lw=.5)
                ax.set_ylabel(ylabel);time_axis(ax,d,annual=True)
            elif kind=='trade_duration':
                for key,label,color in [('Import_MW','Import',COLORS['import']),('Export_MW','Export','#164E63')]:
                    ax.plot(np.arange(1,len(d)+1),np.sort(d[key])[::-1],label=label,color=color)
                ax.set_xlabel('Hours ranked independently');ax.set_ylabel('Power [MW]')
            else:
                f=storage_fixed_costs(year,a).groupby('Technology').sum(numeric_only=True)
                ax.bar([0,1],f.loc[['BESS','PSH'],'Annualized_investment_EUR']/1e6,label='Annualized investment',color='#35699C')
                ax.bar([0,1],f.loc[['BESS','PSH'],'Fixed_OM_EUR']/1e6,bottom=f.loc[['BESS','PSH'],'Annualized_investment_EUR']/1e6,label='Fixed O&M',color='#D47826')
                ax.set_xticks([0,1],['BESS','PSHP']);ax.set_ylabel('Annual fixed cost [million EUR]')
            if kind.startswith('monthly_'):ax.set_xticks(x,[calendar.month_abbr[j] for j in range(1,13)],rotation=45)
            panel(ax,i,str(year)+(' — no EV reference' if year==2025 else ' — '+MODE_NAMES[mode]))
        note='2025 reference without EVs; 2030/2035 include vehicles. '
        if kind=='monthly_trade': note+='Trade reference is observed 2025 monthly energy, demand-scaled for future scenarios.'
        elif kind=='monthly_generation': note+='Storage and V2G are recycled energy, shown as grid supply, not primary generation.'
        elif kind=='storage_cost': note+='Fixed-capacity storage cost accounting; these are not optimized investments.'
        export(fig,folder/kind,inventory,('Seasonal renewable generation' if kind=='renewables' else kind.replace('_',' ').title()+' | '+MODE_NAMES[mode]),note)
    values={y:annual_values(frames[y,'annual']) for y in YEARS}
    fig,axes=plt.subplots(2,2,figsize=(15,10))
    palette={'Lignite':COLORS['B2'],'Wind':COLORS['wind'],'Solar':COLORS['solar'],'Hydro':COLORS['hydro'],
             'BESS':COLORS['bess'],'PSHP':COLORS['psh'],'V2G':EV_DISCHARGE,
             'Import / demand':COLORS['import'],'Export / primary generation':'#164E63'}
    for i,(kind,title) in enumerate([('primary','Domestic primary generation'),('injections','Gross domestic grid injections'),
                                   ('storage','Storage discharge / demand'),('trade','Trade exposure')]):
        ax=axes.flat[i];keys=list(values[2025][kind]);x=np.arange(3);bottom=np.zeros(3)
        for j,key in enumerate(keys):
            v=np.array([values[y][kind][key] for y in YEARS])
            if kind in ('primary','injections'):
                ax.bar(x,v,bottom=bottom,label=key,color=palette[key]);bottom+=v
            else:ax.bar(x+(j-(len(keys)-1)/2)*.8/len(keys),v,.75/len(keys),label=key,color=palette[key])
        panel(ax,i,title);ax.set_xticks(x,[str(y) for y in YEARS]);ax.set_ylabel('Share / ratio [%]')
    export(fig,folder/'annual_energy_shares',inventory,'Annual scenario comparison | '+MODE_NAMES[mode],
           'Demand = base load + EV charging. PV charging BESS is excluded from direct grid injections. Storage is not primary generation.')
    (folder/'annual_energy_shares.json').write_text(json.dumps(values,indent=2))


def storage_cost_and_losses(frames,path,inventory,assumptions):
    from .storage_economics import storage_fixed_costs
    fig,axes=plt.subplots(3,3,figsize=(16,12));rows=[]
    for col,year in enumerate(YEARS):
        d=frames[year,'annual'];f=storage_fixed_costs(year,assumptions).groupby('Technology').sum(numeric_only=True)
        ax=axes[0,col]
        investment=f.loc[['BESS','PSH'],'Annualized_investment_EUR']/1e6
        fixed=f.loc[['BESS','PSH'],'Fixed_OM_EUR']/1e6
        ax.bar([0,1],investment,label='Annualized investment',color='#35699C')
        ax.bar([0,1],fixed,bottom=investment,label='Fixed O&M',color='#D47826')
        ax.set_xticks([0,1],['BESS','PSHP']);ax.set_ylabel('Fixed cost [million EUR/year]')
        operating=[float(d.get(k,pd.Series(0.)).sum())/1000 for k in ('BESS_Cost_EUR','PSH_Cost_EUR','EV_Degradation_Cost_EUR')]
        losses=[d[k+'_Loss_MW'].sum()/1000 for k in ('BESS','PSH','EV')]
        for row,values,ylabel in [(1,operating,'Variable cost / degradation [thousand EUR]'),(2,losses,'Conversion losses [GWh/year]')]:
            axes[row,col].bar(range(3),values,color=[COLORS['bess'],COLORS['psh'],EV_DISCHARGE])
            axes[row,col].set_xticks(range(3),['BESS','PSHP','EV/V2G']);axes[row,col].set_ylabel(ylabel)
        for row,label in enumerate(('Fixed accounting','Variable / degradation costs','Conversion losses')):panel(axes[row,col],row*3+col,f'{year} — {label}')
        for tech,cost,loss in zip(('BESS','PSHP','EV/V2G'),operating,losses):rows.append(dict(Scenario=year,Technology=tech,Variable_cost_kEUR=cost,Loss_GWh=loss))
    export(fig,path,inventory,'Storage costs and losses — all scenarios',
           'Fixed portfolios, not investment optimization. EV vehicle/charger capital costs are not modelled. Prescribed lossless stationary storage has zero losses.')
    pd.DataFrame(rows).to_csv(Path(path).with_suffix('.csv'),index=False)


def input_figures(folder,inventory):
    from .data_io import read_all
    from .profiles import build_scenario_profiles
    from .ev import read_ev_config,fleet_parameters
    from .tables import project_portfolio_table
    source=read_all();ev=read_ev_config();rows=[]
    fig,axes=plt.subplots(4,3,figsize=(17,13))
    for col,year in enumerate(YEARS):
        s=SCENARIOS[year];p=build_scenario_profiles(source,year)
        rows.append(dict(Year=year,Wind_MW=s.wind_mw,Solar_PV_MW=s.solar_mw,Hydro_MW=s.hydro_mw,
                         Total_Renewables_MW=s.wind_mw+s.solar_mw+s.hydro_mw,BESS_MW=s.bess_mw,
                         BESS_MWh=s.bess_mwh,PSHP_Rated_MW=s.psh_mw,**fleet_parameters(year,ev)))
        for row,key in enumerate(('Load_MW','Wind_Potential_MW','Solar_Potential_MW','Hydro_Potential_MW')):
            ax=axes[row,col];ax.plot(p.index,p[key],color=YEAR_COLORS[year],lw=.5,label=str(year))
            panel(ax,row*3+col,f'{year} — '+key.replace('_Potential_MW',' availability').replace('Load_MW','Base demand'))
            ax.set_ylabel('Power [MW]');time_axis(ax,p,annual=True)
    for row in axes:
        top=max(ax.get_ylim()[1] for ax in row)
        for ax in row:ax.set_ylim(0,top)
    export(fig,folder/'input_profiles',inventory,'Scenario inputs: demand and renewable availability',
           'Common source chronology. Availability is potential output, not optimized dispatch.')
    pd.DataFrame(rows).to_csv(folder/'scenario_capacity_and_vehicles.csv',index=False)
    project_portfolio_table().to_csv(folder/'project_portfolio.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(16,6))
    for i,y in enumerate(YEARS):
        s=SCENARIOS[y];labels=['Lignite','Wind','PV','Hydro','BESS','PSHP'];v=[s.coal_mw,s.wind_mw,s.solar_mw,s.hydro_mw,s.bess_mw,s.psh_mw]
        axes[i].bar(labels,v,color=[COLORS[k] for k in ('B2','wind','solar','hydro','bess','psh')])
        panel(axes[i],i,f'{y} — Installed model capacities');axes[i].set_ylabel('Power capacity [MW]');axes[i].set_ylim(0,1400)
    export(fig,folder/'capacity_portfolios',inventory,'Fixed capacity portfolios',
           'PSHP: 250 MW in 2035. Storage is shown separately from renewable primary generation.')


def monte_carlo(base,n,folder,inventory,annual=False,renewables_only=False):
    q=sample_quantiles(base,n,annual=annual)
    for mode in MODES:
        for j,(metric,label) in enumerate([('renewables','Primary renewable generation [MW]'),('ev_charging','EV charging [MW]'),
                                           ('v2g_discharge','V2G discharge [MW]'),('ev_stored_energy','EV stored energy [MWh]')]):
            if renewables_only and j != 0: continue
            fig,axes=plt.subplots(2,2,figsize=(14,9))
            top=max(float(q[y,s,mode][2,:,j].max()) for y in (2030,2035) for s in SEASONS)
            for i,(year,season) in enumerate((y,s) for y in (2030,2035) for s in SEASONS):
                ax=axes.flat[i];values=q[year,season,mode][:,:,j];x=pd.date_range(f'{year}-'+('07' if season=='summer' else '01')+'-01',periods=168,freq='h')
                color={2030:'#35699C',2035:'#23804D'}[year]
                ax.fill_between(x,values[0],values[2],color=color,alpha=.22,label=f'{year} P5–P95 outcomes')
                ax.plot(x,values[1],color=color,label=f'{year} Median');ax.set_ylabel(label);ax.set_ylim(0,max(top,.01)*1.1)
                panel(ax,i,f'{year} {season.title()}');time_axis(ax,pd.DataFrame(index=x))
            export(fig,folder/mode/metric,inventory,f'Monte Carlo {metric.replace("_"," ")} | {MODE_NAMES[mode]} | N = {n}',
                   ('January/July slices of continuous annual runs. ' if annual else '')+
                   'Pointwise percentiles are not confidence intervals for the mean or a feasible dispatch trajectory.')
    if annual:
        return
    results=pd.read_csv(base/'results.csv')
    items=[('Net_Variable_Cost_MEUR','Net operating cost [million EUR]'),('Import_GWh','Imports [GWh]'),
           ('Renewable_Curtailment_pct','Renewable curtailment [%]'),('Direct_CO2_Mt','Direct CO2 [Mt]'),
           ('Unserved_Energy_MWh','Unserved energy [MWh]'),('EV_Loss_GWh','EV losses [GWh]'),
           ('EV_Degradation_Cost_MEUR','V2G degradation [million EUR]'),('Export_GWh','Exports [GWh]')]
    fig,axes=plt.subplots(4,4,figsize=(23,16))
    for k,(metric,label) in enumerate(items):
        for col,season in enumerate(SEASONS):
            idx=(k//2)*4+(k%2)*2+col;ax=axes.flat[idx]
            groups=[results[(results.Scenario==y)&(results.Season==season)&(results.Mode==m)] for y in (2030,2035) for m in MODES]
            if any(len(g)!=n for g in groups):raise ValueError('Incomplete Monte Carlo groups')
            bp=ax.boxplot([g[metric].to_numpy() for g in groups],showfliers=False,patch_artist=True)
            for patch,y in zip(bp['boxes'],[y for y in (2030,2035) for _ in MODES]):patch.set_facecolor(YEAR_COLORS[y]);patch.set_alpha(.5)
            ax.set_xticks(range(1,1+2*len(MODES)),[f'{y}\n{m}' for y in (2030,2035) for m in MODES],rotation=20)
            panel(ax,idx,f'{season.title()} — '+label.split(' [')[0]);ax.set_ylabel(label)
    export(fig,folder/'outcome_distributions',inventory,f'Monte Carlo: V2G outcome distributions | N = {n} per group',
           'Boxes: median and IQR; whiskers: 1.5 IQR. Outliers remain in CSV. Seasonal weeks do not establish annual risk.',
           handles=[Patch(facecolor=YEAR_COLORS[y],alpha=.5) for y in (2030,2035)],labels=['2030','2035'])


def make_all(out,n,verification=False,include_monte_carlo=True):
    out=Path(out);folder=out/'combined_figures';inventory=[];frames_by_mode={}
    # Model signatures are checked by the runner; hourly readers reject missing EV results.
    with plt.rc_context(STYLE):
        input_figures(folder/'inputs',inventory)
        for mode in MODES:
            frames={}
            for y in YEARS:
                for period in SEASONS+(('annual',) if not verification else ()):
                    file=(out/'reference_without_ev/economics/base'/f'scenario_{y}'/('annual' if period=='annual' else period+'_week')/'hourly_dispatch_and_cost.csv'
                          if y==2025 else out/'scenarios_with_vehicles'/str(y)/mode/period/'hourly.csv.gz')
                    frames[y,period]=read_hourly(file,require_vehicles=y>2025)
            frames_by_mode[mode]=frames;dest=folder/mode
            seasonal_dispatch(frames,mode,dest/'seasonal_dispatch',inventory)
            thermal_grid(frames,mode,dest/'thermal_units_4x6',inventory)
            batteries(frames,mode,dest/'vehicle_and_storage_operation',inventory)
            for kind in ('renewables','curtailment','operating_cost','trade'):
                seasonal_series(frames,mode,kind,dest/('seasonal_'+kind),inventory)
            if not verification:annual_figures(frames,mode,dest/'annual',inventory)
        outcome_comparison(frames_by_mode,folder/'seasonal_strategy_comparison',inventory)
        if not verification:outcome_comparison(frames_by_mode,folder/'annual_strategy_comparison',inventory,annual=True)
        if include_monte_carlo: monte_carlo(out/'monte_carlo',n,folder/'monte_carlo',inventory)
    expected=(24 if verification else 52)+(13 if include_monte_carlo else 0)
    if len(inventory)!=expected: raise RuntimeError(f'Expected {expected} combined figures, got {len(inventory)}')
    for item in inventory:item['path']=str(Path(item['path']).relative_to(out))
    (out/'new_figure_inventory.json').write_text(json.dumps(dict(new_figures=len(inventory),formats=['png'],dpi=600,
        verification=verification,n_per_group=n,includes_monte_carlo=include_monte_carlo,figures=inventory),indent=2),encoding='utf-8')
    print(f'[FIGURES] {len(inventory)} combined figures; all formats saved under {folder}',flush=True)
