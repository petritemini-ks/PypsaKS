"""Finite-sample diagnostics; these do not certify calibrated shortage risk."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.annual_outputs import validate_groups
from src.study_scope import MONTE_CARLO_YEARS

METRICS={'Net_Variable_Cost_MEUR':'Net cost [million EUR/year]',
         'Import_GWh':'Imports [GWh/year]',
         'Direct_CO2_Mt':'Direct domestic CO₂ [Mt/year]',
         'Renewable_Curtailment_MWh':'Curtailment [MWh/year]',
         'Unserved_Energy_MWh':'Unserved energy [MWh/year]',
         'Unserved_Hours':'Unserved hours [h/year]'}

def diagnostics(data,n):
    validate_groups(data,n)
    sizes=sorted({min(n,k) for k in (10,20,50,n)})
    prefixes=[];subsets=[];rng=np.random.default_rng(8675309)
    for year in MONTE_CARLO_YEARS:
        group=data[data.Scenario.eq(year)].sort_values('Draw')
        for key in METRICS:
            full=group[key].to_numpy(float)
            if not np.isfinite(full).all():raise ValueError(f'Nonfinite metric {key}')
            for size in sizes:
                v=full[:size]
                prefixes.append(dict(Scenario=year,Metric=key,N=size,Mean=float(v.mean()),
                    MCSE=float(v.std(ddof=1)/np.sqrt(size)),P05=float(np.quantile(v,.05)),
                    P50=float(np.quantile(v,.5)),P95=float(np.quantile(v,.95)),
                    Nonzero_Count=int((v>1e-4).sum()),
                    Scope='prefix diagnostics; no automatic convergence declaration'))
    reference=data[data.Scenario.eq(MONTE_CARLO_YEARS[0])].sort_values('Draw').set_index('Draw')
    # The same subset indices are applied to both years: preserve common draws.
    for year in MONTE_CARLO_YEARS[1:]:
        group=data[data.Scenario.eq(year)].sort_values('Draw').set_index('Draw')
        for size in sizes:
            indices=np.array([rng.choice(n,size=size,replace=False) for _ in range(500)])
            for key in METRICS:
                delta=(group[key]-reference[key]).to_numpy(float)
                means=delta[indices].mean(axis=1)
                subsets.append(dict(Scenario=year,Reference=MONTE_CARLO_YEARS[0],Metric=key,Subset_N=size,
                    Full_Archive_Mean=float(delta.mean()),Subset_Mean_P05=float(np.quantile(means,.05)),
                    Subset_Mean_P50=float(np.quantile(means,.5)),Subset_Mean_P95=float(np.quantile(means,.95)),
                    Repetitions=500,Sampling='without replacement; finite archive sensitivity, not a confidence interval'))
    return pd.DataFrame(prefixes),pd.DataFrame(subsets)

def plot(out,items):
    from src import combined_plots as cp
    out=Path(out);base=out/'monte_carlo'
    data=pd.read_csv(base/'results.csv');n=len(data[data.Scenario.eq(MONTE_CARLO_YEARS[0])])
    prefixes,subsets=diagnostics(data,n)
    dest=out/'combined_figures/robustness';dest.mkdir(parents=True,exist_ok=True)
    prefixes.to_csv(dest/'mc_prefix_diagnostics.csv',index=False)
    subsets.to_csv(dest/'paired_subset_sensitivity.csv',index=False)
    fig,axes=cp.plt.subplots(2,3,figsize=(13,8))
    for i,(key,label) in enumerate(METRICS.items()):
        ax=axes.flat[i]
        for year in MONTE_CARLO_YEARS:
            g=prefixes[prefixes.Scenario.eq(year)&prefixes.Metric.eq(key)]
            ax.errorbar(g.N,g.Mean,yerr=g.MCSE,color=cp.YEAR_COLORS[year],marker='o',capsize=3,label=str(year))
        ax.set_xlabel('Number of annual draws');ax.set_ylabel(label);cp.panel(ax,i,label.split(' [')[0])
    cp.export(fig,dest/'36_sampling_diagnostics',items,'Annual Monte Carlo sampling diagnostics',
        'Mean ± one Monte Carlo standard error. Prefixes reuse the same draws; rare-event convergence is not established.',
        *axes.flat[0].get_legend_handles_labels())
    fig,axes=cp.plt.subplots(2,3,figsize=(13,8))
    for i,(key,label) in enumerate(METRICS.items()):
        ax=axes.flat[i]
        for year in MONTE_CARLO_YEARS[1:]:
            color=cp.YEAR_COLORS[year]
            g=subsets[subsets.Scenario.eq(year)&subsets.Metric.eq(key)]
            ax.plot(g.Subset_N,g.Subset_Mean_P50,color=color,marker='o',label=f'{year} − {MONTE_CARLO_YEARS[0]}')
            ax.fill_between(g.Subset_N,g.Subset_Mean_P05,g.Subset_Mean_P95,color=color,alpha=.16)
            ax.axhline(g.Full_Archive_Mean.iloc[0],color=color,ls=':',lw=1)
        ax.axhline(0,color='gray',lw=.6);ax.set_xlabel('Paired subset size');ax.set_ylabel('Change in '+label[0].lower()+label[1:])
        cp.panel(ax,i,label.split(' [')[0])
    cp.export(fig,dest/'37_paired_subset_sensitivity',items,'Sensitivity to Monte Carlo subset size',
        'Median and P5–P95 of 500 subsets without replacement; dotted: full-archive mean. Not confidence intervals or marginal V2G effects.',
        *axes.flat[0].get_legend_handles_labels())
