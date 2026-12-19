"""Combined annual counterfactual and uncertainty figures from audited cases."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
from src import combined_plots as cp
from src.publication_plots import inventory_file

def run(out):
    out=Path(out);base=out/'annual_studies'
    marker=json.loads((base/'completion.json').read_text())
    if marker['status']!='completed' or marker['hours']!=8760 or marker['cases']!=34:
        raise ValueError('All 34 full-year studies must pass validation before comparison')
    from analysis.cost_intervals import export
    from analysis.plot_comparison import plot
    export(base);plot(base)
    cp.plt.rcParams.update(cp.STYLE)
    from annual_experiments import verify_completed
    from study_runner import make_jobs
    rows=[verify_completed(Path(j['folder']),8760,j['id'],expected_code_hash=j['code_hash'])[0]
          for j in make_jobs(out)]
    data=pd.DataFrame(rows)
    dest=out/'combined_figures/robustness';dest.mkdir(parents=True,exist_ok=True)
    shutil.copy2(base/'analysis/matched_annual_flexibility_comparison.png',dest/'32_annual_charging_strategies.png')
    items=[dict(path=str(dest/'32_annual_charging_strategies'),panels=6,
                title='Matched annual charging strategies',panel_titles=[f'{y} {m}' for y in (2030,2035) for m in ('cost','imports','emissions')])]
    bounds=pd.read_csv(base/'analysis/matched_savings_solver_bounds.csv')
    costs=pd.read_csv(base/'analysis/annual_solver_objective_bounds.csv').set_index('Case_ID')
    # Incremental V2G value within each storage configuration, never cross-year attribution.
    fig,axes=cp.plt.subplots(1,2,figsize=(13,5))
    for i,year in enumerate((2030,2035)):
        variants=['optimized','storage_off']+(['battery_only','psh_only'] if year==2035 else [])
        ax=axes[i];lo=[];hi=[];mid=[]
        for variant in variants:
            r=bounds[bounds.Case_ID.eq(f'{year}_v2g_{variant}')&bounds.Comparison.eq('incremental_bidirectionality')].iloc[0]
            if not r.Same_Objective_Order or not r.Same_Served_Energy:
                raise ValueError('Storage V2G value requires matched served energy and objective policy')
            lo.append(r.Saving_Lower_Bound_EUR/1e6);hi.append(r.Saving_Upper_Bound_EUR/1e6);mid.append(r.Operating_Saving_EUR/1e6)
        ax.bar(range(len(variants)),mid,color='#238443',alpha=.8)
        ax.errorbar(range(len(variants)),mid,yerr=[np.array(mid)-lo,np.array(hi)-mid],fmt='none',ecolor='black',capsize=4)
        ax.axhline(0,color='black',lw=.6);ax.set_xticks(range(len(variants)),[v.replace('_',' ').title() for v in variants],rotation=20,ha='right')
        ax.set_ylabel('V2G saving versus smart [million EUR/year]');cp.panel(ax,i,str(year))
    cp.export(fig,dest/'33_storage_v2g_interactions',items,'Stationary storage and incremental V2G value',
        'Matched smart versus V2G, same served energy. Whiskers are numerical cost bounds, not confidence intervals; investment excluded.')
    # Duration sensitivities change stored energy only; charging ratings are held fixed.
    fig,axes=cp.plt.subplots(1,2,figsize=(13,5))
    for i,year in enumerate((2030,2035)):
        ax=axes[i];variants=['optimized','battery_4h','battery_8h']+(['psh_4h','psh_8h'] if year==2035 else [])
        for j,(mode,color) in enumerate((('smart','#2477B4'),('v2g','#238443'))):
            ids=[f'{year}_{mode}_{v}' for v in variants]
            part=data.set_index('Case_ID').loc[ids];b=costs.loc[ids]
            y=part.Net_Variable_Cost_MEUR.to_numpy();x=np.arange(len(variants))+(j-.5)*.34
            ax.bar(x,y,width=.32,color=color,label='Smart charging' if mode=='smart' else 'V2G')
            ax.errorbar(x,y,yerr=[np.maximum(0,y-b.Lower_Dual_Bound_EUR.to_numpy()/1e6),np.zeros(len(y))],fmt='none',ecolor='black',capsize=2)
        ax.set_xticks(range(len(variants)),['Base (2 h BESS)' if v=='optimized' else v.replace('_',' ').upper() for v in variants],rotation=25,ha='right')
        ax.set_ylabel('Net operating cost [million EUR/year]');cp.panel(ax,i,str(year))
    cp.export(fig,dest/'34_storage_duration',items,'Annual sensitivity to storage energy duration',
        'Energy capacities varied at fixed power and pump ratings. Cost whiskers: numerical bounds. No investment-optimal duration claim.',
        *axes[0].get_legend_handles_labels())
    fig,axes=cp.plt.subplots(2,2,figsize=(12,8))
    labels=['Base PV charging','Grid charging','Renewable priority'];variants=['optimized','grid_charging','renewable_priority']
    for iy,year in enumerate((2030,2035)):
        for ix,(key,label) in enumerate((('Net_Variable_Cost_MEUR','Net cost [million EUR/year]'),('Unserved_Energy_MWh','Unserved energy [MWh/year]'))):
            ax=axes[iy,ix]
            for j,(mode,color) in enumerate((('smart','#2477B4'),('v2g','#238443'))):
                part=data.set_index('Case_ID').loc[[f'{year}_{mode}_{v}' for v in variants]]
                ax.bar(np.arange(3)+(j-.5)*.34,part[key],width=.32,color=color,label='Smart charging' if mode=='smart' else 'V2G')
                if key=='Unserved_Energy_MWh':
                    for x,value in zip(np.arange(3)+(j-.5)*.34,part[key]):
                        ax.annotate(f'{value:.2f}',(x,value),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
                    ax.set_ylim(bottom=0,top=max(1.,float(data[key].max())*1.2))
            ax.set_xticks(range(3),labels,rotation=18,ha='right');ax.set_ylabel(label);cp.panel(ax,iy*2+ix,f'{year}, '+label.split(' [')[0])
    cp.export(fig,dest/'35_operation_policy_sensitivity',items,'Charging-source and objective-policy sensitivity',
        'Separate counterfactuals: grid charging changes the BESS restriction; renewable priority changes objective order. Feasible incumbent outcomes.',
        *axes[0,0].get_legend_handles_labels())
    from analysis.sampling_diagnostics import plot as sampling_plot
    sampling_plot(out,items)
    inventory_file(out,'robustness',items)
    print('[ROBUSTNESS FIGURES] Six combined figures; PNG 600 dpi.',flush=True)
