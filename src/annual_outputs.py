"""Annual distributions and associations from validated 8,760-hour realizations."""
from pathlib import Path
import numpy as np
import pandas as pd
from .annual_sampling import INPUT_NAMES, INPUT_KEYS, validate_annual_index
from .monte_carlo import METRICS, describe_sample
from .reporting_precision import unserved_hours, ANNUAL_ENERGY_TOLERANCE_MWH

from .study_scope import MONTE_CARLO_YEARS as YEARS
ZERO_MWH = ANNUAL_ENERGY_TOLERANCE_MWH


def validate_groups(data, n):
    if len(data) != len(YEARS)*n or set(data.Scenario) != set(YEARS):
        raise ValueError(f'Expected {len(YEARS)*n} annual realizations across 2030 and 2035')
    for year in YEARS:
        group = data[data.Scenario.eq(year)]
        if (len(group) != n or set(group.Draw) != set(range(n)) or
                not group.Season.eq('annual').all() or not group.Hours.eq(8760).all() or
                not group.Mode.eq('off' if year == 2025 else 'v2g').all()):
            raise ValueError(f'Incomplete, duplicate or non-annual samples for {year}')
        if not np.isfinite(group[INPUT_KEYS].to_numpy(dtype=float)).all():
            raise ValueError('Annual sampled input summaries are missing or invalid')


def annual_audit(base, data, n):
    validate_groups(data, n)
    records = []
    for row in data.sort_values(['Scenario', 'Draw']).itertuples():
        folder = Path(base)/'samples'/str(row.Scenario)/'annual'/row.Mode/f'draw_{int(row.Draw)+1:04d}'
        for name in ('result.json', 'solver_audit.json', 'validation.json', 'parameters_used.json', 'sampled_inputs.json'):
            if not (folder/name).exists():
                raise ValueError(f'Missing validated case artifact: {folder/name}')
        hourly = pd.read_csv(folder/'hourly.csv.gz', index_col=0, parse_dates=True)
        validate_annual_index(hourly.index, row.Scenario)
        power = hourly.Unserved_Demand_MW.to_numpy()
        try:
            hours = unserved_hours(power)  # Shared solver/serialization-aware validation.
        except ValueError as exc:
            raise ValueError(f'{folder}: {exc}') from exc
        energy = float(np.maximum(power, 0).sum())
        if not np.isfinite(row.Unserved_Energy_MWh) or abs(energy-row.Unserved_Energy_MWh) > ZERO_MWH:
            raise ValueError(f'{folder}: annual unserved-energy summary does not match hourly dispatch')
        if hours != row.Unserved_Hours:
            raise ValueError(f'{folder}: annual unserved-hour count mismatch: '
                             f'summary={row.Unserved_Hours}, saved dispatch={hours}')
        # Audit the key plotted sums as well as the horizon, not just its label.
        for field, column, scale in [('Net_Variable_Cost_MEUR','Net_Variable_Cost_EUR',1e6),
                                     ('Import_GWh','Import_MW',1000), ('Direct_CO2_Mt','CO2_t',1e6),
                                     ('EV_Charge_GWh','EV_Charge_MW',1000), ('EV_Discharge_GWh','EV_Discharge_MW',1000)]:
            if not np.isclose(getattr(row, field), hourly[column].sum()/scale, atol=1e-6, rtol=1e-9):
                raise ValueError(f'Annual summary mismatch: {field}')
        if row.Scenario == 2025 and (hourly.EV_Charge_MW.abs().max() > 1e-7 or hourly.EV_Discharge_MW.abs().max() > 1e-7):
            raise ValueError('2025 reference must not contain EV dispatch')
        if row.Scenario > 2025 and hourly.EV_Charge_MW.sum() <= 0:
            raise ValueError('2030/2035 annual results must include the EV fleet')
        records.append(dict(Scenario=row.Scenario, Draw=row.Draw, Hours=8760,
            Unserved_Energy_MWh=energy, Reported_Unserved_Energy_MWh=row.Unserved_Energy_MWh,
            Unserved_Hours=hours, Shortage=energy > ZERO_MWH,
            Minimum_Unserved_Dispatch_MW=float(power.min()),
            Numerical_Negative_Unserved_MWh=float(-power[power < 0].sum())))
    audit = pd.DataFrame(records)
    summaries = []
    for year, g in audit.groupby('Scenario'):
        summaries.append(dict(Scenario=int(year), N=len(g), Runs_with_shortages=int(g.Shortage.sum()),
            Mean_unserved_energy_MWh=float(g.Unserved_Energy_MWh.mean()),
            Maximum_unserved_energy_MWh=float(g.Unserved_Energy_MWh.max()),
            Mean_unserved_hours=float(g.Unserved_Hours.mean()),
            Maximum_unserved_hours=int(g.Unserved_Hours.max()), Numerical_zero_tolerance_MWh=ZERO_MWH))
    return audit, pd.DataFrame(summaries)


def export_annual_tables(base, data, n):
    base = Path(base)
    audit, shortages = annual_audit(base, data, n)
    audit.to_csv(base/'unserved_energy_audit.csv', index=False)
    shortages.to_csv(base/'unserved_energy_summary.csv', index=False)
    statistics, paired = [], []
    for year in YEARS:
        g = data[data.Scenario.eq(year)].sort_values('Draw')
        for metric, unit in METRICS.items():
            if metric not in g or g[metric].notna().sum() < 2:
                continue
            statistics.append(dict(Scenario=year, Metric=metric, Unit=unit.replace('/week','/year'),
                                   **describe_sample(g[metric])))
    # Pair only sampled future years. A fixed 2025 baseline is not an MC draw.
    reference = YEARS[0]
    ref = data[data.Scenario.eq(reference)].set_index('Draw').sort_index()
    for year in YEARS[1:]:
        g = data[data.Scenario.eq(year)].set_index('Draw').sort_index()
        for metric, unit in METRICS.items():
            if metric not in g or g[metric].isna().any() or ref[metric].isna().any():
                continue
            paired.append(dict(Scenario=year, Reference=reference, Metric=metric,
                Unit='percentage points' if metric.endswith('_pct') else unit.replace('/week','/year'),
                **describe_sample(g[metric]-ref[metric])))
    pd.DataFrame(statistics).to_csv(base/'annual_sample_statistics.csv', index=False)
    pd.DataFrame(paired).to_csv(base/'annual_paired_scenario_changes.csv', index=False)
    return shortages


def outcome_distributions(data, n, folder, items):
    from . import combined_plots as cp
    from matplotlib.patches import Patch
    specs = [('Net_Variable_Cost_MEUR', 'Net operating cost [million EUR/year]', 1),
             ('Import_GWh', 'Imports [GWh/year]', 1),
             ('Direct_CO2_Mt', 'Direct domestic CO₂ [kt/year]', 1000),
             ('Renewable_Curtailment_pct', 'Renewable curtailment [%]', 1),
             ('Unserved_Energy_MWh', 'Unserved electricity [MWh/year]', 1),
             ('Unserved_Hours', 'Hours with unserved demand [h/year]', 1)]
    fig, axes = cp.plt.subplots(2, 3, figsize=(15, 9)); statistics = []
    for i, (key, label, scale) in enumerate(specs):
        ax = axes.flat[i]
        values = [data.loc[data.Scenario.eq(y), key].to_numpy(dtype=float)*scale for y in YEARS]
        if any(len(v) != n or not np.isfinite(v).all() for v in values):
            raise ValueError(f'Incomplete annual distribution: {key}')
        bp = ax.boxplot(values, whis=(5, 95), showfliers=True, showmeans=True, patch_artist=True,
            medianprops=dict(color='black', linewidth=1.4),
            meanprops=dict(marker='D', markerfacecolor='black', markeredgecolor='black', markersize=5))
        for j, (year, v) in enumerate(zip(YEARS, values)):
            bp['boxes'][j].set_facecolor(cp.YEAR_COLORS[year]); bp['boxes'][j].set_alpha(.7)
            ax.scatter(j+1+np.linspace(-.12,.12,len(v)),v,s=5,color='#333333',alpha=.30,zorder=3)
            # Mean label beside the box, clear of the draws and the whiskers.
            ax.annotate(f'{v.mean():,.2f}', (j+1.27, v.mean()), xytext=(4,0),
                        textcoords='offset points', ha='left', va='center', fontsize=10)
            statistics.append(dict(Scenario=year, Metric=key, Unit=label, N=n, Mean=v.mean(),
                                  P05=np.quantile(v,.05), P25=np.quantile(v,.25),
                                  P50=np.quantile(v,.5), P75=np.quantile(v,.75), P95=np.quantile(v,.95)))
        ax.set_xticks(range(1,len(YEARS)+1), [str(y) for y in YEARS]); ax.set_ylabel(label)
        cp.panel(ax,i,label.split(' [')[0])
        ax.set_xlim(.5, len(YEARS)+.95)  # room for the mean label beside each box
        # With small N, Matplotlib may place a whisker at Q3 rather than the
        # interpolated P95. Reserve space explicitly for every annotation.
        low=min(0.,min(float(np.min(v)) for v in values),min(float(v.mean()) for v in values))
        high=max(0.,max(float(np.max(v)) for v in values),max(float(v.mean()) for v in values))
        span=max(high-low,.01)
        ax.set_ylim(low-(.1*span if low<0 else 0),high+.22*span)
    cp.export(fig, Path(folder)/'01_outcome_distributions', items,
        f'Annual outcome distributions | N = {n} per scenario',
        'Box: P25–P75; line: median; whiskers: P5–P95; diamond/label: mean; dots: all draws. Full-year sensitivity runs; illustrative uncertainty.',
        [Patch(facecolor=cp.YEAR_COLORS[y],alpha=.7) for y in YEARS], [str(y) for y in YEARS])
    pd.DataFrame(statistics).to_csv(Path(folder)/'01_outcome_distributions.csv', index=False)


def associations(data, n, shortages, folder, items):
    from . import combined_plots as cp
    from .publication_plots import correlation_values
    outcomes = ['Net_Variable_Cost_MEUR','Import_GWh','Renewable_Curtailment_MWh',
                'Unserved_Energy_MWh','EV_Charge_GWh','EV_Discharge_GWh']
    labels = ['Cost','Imports','Curtailment','Unserved energy','EV charging','V2G discharge']
    # An input held constant in the Monte Carlo (the carbon price is treated by
    # scenarios) has no rank correlation and is left out of the figure.
    varied=[k for k in INPUT_KEYS if np.ptp(data.loc[data.Scenario.isin((2030,2035)),k].to_numpy(dtype=float))>1e-10]
    shown_keys=varied or list(INPUT_KEYS); shown_names=[INPUT_NAMES[INPUT_KEYS.index(k)] for k in shown_keys]
    fig, axes = cp.plt.subplots(1,2,figsize=(15,8)); records=[]; inputs=[]
    cmap=cp.plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#eeeeee')
    for i,year in enumerate((2030,2035)):
        g=data[data.Scenario.eq(year)].sort_values('Draw').reset_index(drop=True)
        outputs=g[outcomes].copy(); shortage=shortages[shortages.Scenario.eq(year)].iloc[0]
        if shortage.Runs_with_shortages == 0:
            outputs['Unserved_Energy_MWh']=0.
        vals=correlation_values(g[shown_keys],outputs); ax=axes[i]
        im=ax.imshow(np.ma.masked_invalid(vals),vmin=-1,vmax=1,cmap=cmap,aspect='auto')
        for r,name in enumerate(shown_names):
            for c,label in enumerate(labels):
                v=vals[r,c]
                ax.text(c,r,'n.a.' if not np.isfinite(v) else f'{v:.2f}',ha='center',va='center',
                        color='white' if np.isfinite(v) and abs(v)>.65 else 'black',fontsize=10)
                records.append(dict(Scenario=year,N=n,Input=name,Outcome=label,Spearman=v))
        ax.set_xticks(range(6),labels,rotation=30,ha='right'); ax.set_yticks(range(len(shown_names)),shown_names)
        info=(f'No unserved energy in {n} runs*' if shortage.Runs_with_shortages==0 else
              f'Shortages: {int(shortage.Runs_with_shortages)}/{n}; mean {shortage.Mean_unserved_energy_MWh:,.1f} MWh/year')
        ax.set_title(f'{cp.panel_letter(i)}) {year} annual (N = {n})\n{info}',loc='left',fontsize=11)
        inputs.append(g[['Scenario','Draw',*INPUT_KEYS]])
    fig.suptitle(f'Annual input–outcome associations | N = {n} per scenario',fontsize=15,y=.985)
    fig.subplots_adjust(left=.15,right=.99,top=.88,bottom=.25,wspace=.60)
    cax=fig.add_axes([.29,.11,.52,.02])
    fig.colorbar(im,cax=cax,orientation='horizontal',label='Spearman rank correlation')
    fig.text(.5,.035,'Annual input summaries; exploratory associations, not causal effects. n.a.: constant/insufficient series. *Numerical zero ≤0.0001 MWh/run.',ha='center',fontsize=8)
    path=Path(folder)/'31_input_outcome_associations';path.parent.mkdir(parents=True,exist_ok=True)
    cp.source_line(fig,path.name,y_inches=.03)
    temp=path.with_suffix('.png.part'); fig.savefig(temp,format='png',dpi=600,facecolor='white')
    temp.replace(path.with_suffix('.png'));cp.plt.close(fig)
    items.append(dict(path=str(path),panels=2,title='Annual input–outcome associations',panel_titles=['2030 annual','2035 annual']))
    pd.DataFrame(records).to_csv(Path(folder)/'correlations.csv',index=False)
    pd.concat(inputs).to_csv(Path(folder)/'correlation_inputs.csv',index=False)
    shortages.to_csv(Path(folder)/'unserved_energy_summary.csv',index=False)
    print('[FIGURE] Annual associations: 2030 and 2035',flush=True)


def make_annual_figures(base, n, folder, items):
    base,folder=Path(base),Path(folder);folder.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(base/'results.csv')
    shortages=export_annual_tables(base,data,n)
    outcome_distributions(data,n,folder,items)
    associations(data,n,shortages,folder,items)
    from .combined_plots import monte_carlo
    monte_carlo(base,n,folder,items,annual=True)
