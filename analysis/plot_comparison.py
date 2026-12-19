"""Plot six validated matched annual cases, with numerical cost-saving bounds."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from annual_experiments import verify_completed,write_json
from analysis.cost_intervals import export


def plot(base):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    base=base.resolve()
    required=[f'{year}_{mode}_optimized' for year in (2030,2035) for mode in ('uncontrolled','smart','v2g')]
    rows=[]
    for case in required:
        folder=base/'cases'/case
        if not (folder/'case_audit.json').exists():raise ValueError(f'Required case is missing: {case}')
        row,_=verify_completed(folder,8760,case)
        rows.append(row)
    export(base)
    data=pd.DataFrame(rows)
    bounds=pd.read_csv(base/'analysis'/'matched_savings_solver_bounds.csv')
    bounds=bounds[bounds.Comparison.isin(['charging_control','incremental_bidirectionality']) & bounds.Case_ID.isin(required)]
    if len(bounds)!=4 or not bounds.Same_Served_Energy.all() or not bounds.Same_Objective_Order.all():
        raise ValueError('Need all four comparable same-adequacy, same-objective annual cost contrasts')
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':8.5,
                         'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65})
    modes=['uncontrolled','smart','v2g'];labels=['Uncontrolled','Smart charging','V2G']
    colors={'uncontrolled':'#8A8D91','smart':'#2379AD','v2g':'#238443'}
    objective_bounds=pd.read_csv(base/'analysis'/'annual_solver_objective_bounds.csv').set_index('Case_ID')
    fig,axs=plt.subplots(2,3,figsize=(7.2,5.25))
    fig.subplots_adjust(left=.085,right=.985,top=.94,bottom=.215,wspace=.44,hspace=.63)
    metrics=[('Net operating cost','Net_Variable_Cost_MEUR',1,r'Million € yr$^{-1}$'),
             ('Imports','Import_GWh',.001,r'TWh yr$^{-1}$'),
             (r'Domestic CO$_2$','Direct_CO2_Mt',1,r'Mt CO$_2$ yr$^{-1}$')]
    x=np.arange(3)
    for iy,year in enumerate((2030,2035)):
        part=data[data.Scenario.eq(year)].set_index('Mode').loc[modes]
        for ix,(title,column,scale,ylabel) in enumerate(metrics):
            ax=axs[iy,ix];values=part[column].to_numpy()*scale
            ax.bar(x,values,.65,color=[colors[m] for m in modes],edgecolor='white',linewidth=.4,zorder=3)
            if ix==0:
                b=objective_bounds.loc[part.Case_ID]
                upper=b.Upper_Objective_EUR.to_numpy()/1e6
                lower=b.Lower_Dual_Bound_EUR.to_numpy()/1e6
                if not np.isfinite(np.r_[upper,lower]).all():raise ValueError('Complete numerical cost bounds are required')
                ax.errorbar(x,upper,yerr=np.vstack([upper-lower,np.zeros(3)]),fmt='none',
                            ecolor='#111111',elinewidth=.8,capsize=3,zorder=4)
            for xpos,value in zip(x,values):
                ax.text(xpos,value+max(values)*.025,f'{value:.2f}',ha='center',va='bottom',fontsize=7)
            ax.set_xticks(x,labels,rotation=25,ha='right')
            ax.set_ylabel(ylabel)
            ax.set_title(f'{chr(97+3*iy+ix)}) {year}, {title}',loc='left',fontweight='bold',pad=8)
            ax.set_ylim(0,max(values)*1.18 if max(values)>0 else 1)
            ax.grid(axis='y',color='#E6E6E6',linewidth=.5,zorder=0);ax.tick_params(width=.65,length=3)
    fig.legend(handles=[Patch(facecolor=colors[m],label=l) for m,l in zip(modes,labels)],
               loc='lower center',bbox_to_anchor=(.5,.085),ncol=3,frameon=False)
    fig.text(.5,.046,'Bars: feasible incumbent values. Cost whiskers: solver bounds, not confidence intervals.',
             ha='center',va='center',fontsize=6.8)
    fig.text(.5,.019,'Matched annual operation; 50% managed participation for smart and V2G; relative cost gap ≤0.2%.',
             ha='center',va='center',fontsize=6.8)
    dest=base/'analysis';dest.mkdir(exist_ok=True)
    path=dest/'matched_annual_flexibility_comparison.png'
    fig.savefig(path,dpi=600,facecolor='white');plt.close(fig)
    data.to_csv(dest/'matched_annual_scientific_summary.csv',index=False)
    write_json(dest/'figure_provenance.json',dict(required_cases=required,source_results=str(base),
        figure=str(path),dpi=600,size_inches=[7.2,5.25],scope='deterministic full-year incumbent outcomes',
        uncertainty='numerical objective-bound intervals only; no sampling-confidence claim',
        displayed_fields=[m[1] for m in metrics],comparisons=bounds.to_dict('records')))
    print(path)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    plot(p.parse_args().output)
