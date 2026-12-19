"""New 600-dpi economic figures; never writes to the original figure folders."""
from pathlib import Path
from PIL import Image
import calendar
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from . import plotting  # Reuse existing publication typography, unchanged.
from .config import COLORS
from .trade_benchmark import monthly_benchmark, ERO_IMPORT_MWH, ERO_EXPORT_MWH
from .storage_economics import storage_fixed_costs

PALETTE = {"Lignite": COLORS["B2"], "Wind": COLORS["wind"], "Solar": COLORS["solar"],
           "Hydro": COLORS["hydro"], "Import": COLORS["import"],
           "BESS": COLORS["bess"], "PSH": COLORS["psh"], "Carbon": "#9f3159", "Unserved": "#d82035"}
YEAR_COLORS = {2025: "#245b8f", 2030: "#d47826", 2035: "#277945"}


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    png=path.with_suffix(".png")
    temporary=path.with_suffix(".png.part")
    fig.savefig(temporary, format="png", dpi=600, facecolor="white", bbox_inches="tight",
                pil_kwargs={"optimize": True, "compress_level": 9})
    with Image.open(temporary) as check:
        check.verify()
    temporary.replace(png)
    temporary=path.with_suffix(".svg.part")
    fig.savefig(temporary, format="svg", facecolor="white", bbox_inches="tight")
    temporary.replace(path.with_suffix(".svg"))
    plt.close(fig)


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)


def plot_period(year, d, folder, period, assumptions=None):
    folder = Path(folder)
    if assumptions is None:
        from .economics import read_assumptions
        assumptions = read_assumptions()
    if period == "annual":
        m = d.resample("MS").sum()
        x = np.arange(len(m))
        labels = [calendar.month_abbr[t.month] for t in m.index]
        fig, axes = plt.subplots(2, 1, figsize=(12, 9), layout="constrained")
        bottom = np.zeros(len(m))
        for tech, color in PALETTE.items():
            v = m[f"{tech}_Cost_EUR"].to_numpy()/1e6
            if np.any(v > 1e-7):
                axes[0].bar(x, v, bottom=bottom, label=tech, color=color)
                bottom += v
        axes[0].bar(x, -m.Export_Revenue_EUR/1e6, label="Export revenue (-)", color="#164e63")
        axes[0].plot(x, m.Net_Variable_Cost_EUR/1e6, "ko-", label="Net cost", ms=4)
        axes[0].axhline(0, color="black", lw=.7)
        axes[0].set_ylabel("Variable cost / revenue [million EUR]")
        axes[0].set_title(f"Scenario {year}: monthly operating economics")
        axes[0].legend(ncol=3, fontsize=11)
        axes[1].bar(x-.2, m.Import_MW/1000, .4, label="Import", color=PALETTE["Import"])
        axes[1].bar(x+.2, m.Export_MW/1000, .4, label="Export", color="#164e63")
        axes[1].set_ylabel("Traded electricity [GWh]")
        axes[1].legend(ncol=2)
        for ax in axes:
            ax.set_xticks(x, labels)
            _clean(ax)
        fig.supxlabel("2025 prices held constant; monthly export-energy allowance follows ERO 2025", fontsize=11)
        save(fig, folder / "01_monthly_cost_and_trade")

        benchmark = monthly_benchmark(year)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10.4), layout="constrained")
        ax = axes[0, 0]
        for c, label, color in [("Net_Variable_Cost_EUR", "Net operating cost", "#245b8f"),
                                ("Import_Cost_EUR", "Import expenditure", PALETTE["Import"]),
                                ("Export_Revenue_EUR", "Export revenue", "#277945")]:
            ax.plot(d.index, d[c]/1000, label=label, color=color, lw=.55)
        ax.set_ylabel("Thousand EUR per hour")
        ax.legend(fontsize=11, ncol=1)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_xlim(d.index[0],d.index[-1])
        ax.set_title("(a) Modelled hourly operating costs",fontsize=15)
        ax = axes[0, 1]
        for col, label, color in [("Import_MW", "Model import", PALETTE["Import"]),
                                  ("Export_MW", "Model export", "#164e63")]:
            ax.plot(np.arange(1,len(d)+1), np.sort(d[col])[::-1], label=label, color=color, lw=1.5)
        ax.axhline(benchmark.Import_benchmark_MWh.sum()/8760, color=PALETTE["Import"],
                   linestyle='--', lw=1, label='Reference import annual mean')
        ax.axhline(benchmark.Export_benchmark_MWh.sum()/8760, color='#164e63',
                   linestyle=':', lw=1.5, label='Reference export annual mean')
        ax.set_xlabel("Hours ranked independently")
        ax.set_ylabel("Power [MW]")
        ax.set_title("(b) Modelled trade duration curves",fontsize=15)
        ax.legend(fontsize=10)
        ref_label = "ERO 2025 observation" if year == 2025 else "Demand-scaled ERO reference"
        for ax, tech, panel in [(axes[1,0], 'Import', '(c)'), (axes[1,1], 'Export', '(d)')]:
            color = PALETTE['Import'] if tech == 'Import' else '#164e63'
            actual = m[f'{tech}_MW'].to_numpy()/1000
            reference = benchmark[f'{tech}_benchmark_MWh'].to_numpy()/1000
            ax.bar(x, actual, color=color, alpha=.85, label='Optimized dispatch')
            ax.plot(x, reference, 'o--', color='#9d3154', ms=4, lw=1.3, label=ref_label)
            ax.set_xticks(x, labels, rotation=45, ha='right')
            ax.set_ylabel(f'Monthly {tech.lower()} [GWh]')
            ax.set_title(f'{panel} {tech}: model {sum(actual):.1f}; reference {sum(reference):.1f} GWh',fontsize=14)
            ax.legend(fontsize=10)
            ax.margins(y=.23)
        for ax in axes.flat:
            _clean(ax)
        fig.suptitle(f'Scenario {year}: operating cost and trade benchmark',fontsize=18)
        fig.supxlabel('ERO Table 6.26 provides monthly energy, not observed hourly curves. Future references are conditional.',fontsize=11)
        save(fig, folder / "03_hourly_cost_and_duration_curves")
        plot_storage_period(year, d, folder, assumptions)
    else:
        fig, axes = plt.subplots(2, 1, figsize=(13, 8.8), sharex=True, layout="constrained")
        technologies = [("Wind_MW","Wind",PALETTE["Wind"]),
                        ("Solar_MW","Solar",PALETTE["Solar"]),
                        ("Hydro_MW","Hydro",PALETTE["Hydro"])]
        for unit in ("A3","A4","A5","B1","B2"):
            technologies.append((f"Kosova_{unit}_MW",unit,COLORS[unit]))
        technologies += [("BESS_Discharge_MW","BESS",PALETTE["BESS"]),
                         ("PSH_Discharge_MW","PSHP",PALETTE["PSH"]),
                         ("Import_MW","Import",PALETTE["Import"]),
                         ("Unserved_Demand_MW","Unserved demand",PALETTE["Unserved"])]
        selected = [t for t in technologies if d[t[0]].max() > 1e-6]
        axes[0].stackplot(d.index, [d[c] for c,_,_ in selected],
                          labels=[l for _,l,_ in selected], colors=[c for _,_,c in selected])
        sinks = d.Load_MW + d.BESS_Charge_MW + d.PSH_Pump_MW + d.Export_MW
        axes[0].plot(d.index, sinks, color="black", lw=1.5, label="Load + charge + export")
        axes[0].plot(d.index, d.Load_MW, color=COLORS["load"], lw=1.3, label="Load")
        axes[0].set_ylabel("Power [MW]")
        axes[0].legend(ncol=5, fontsize=10, loc="upper center")
        axes[0].set_ylim(top=max(sinks.max(),d.Load_MW.max())*1.27)
        axes[0].set_title(f"Scenario {year}: {period.replace('_',' ')} economic dispatch")
        axes[1].plot(d.index, d.Gross_Variable_Cost_EUR/1000, color="#b1482e", label="Gross cost")
        axes[1].plot(d.index, d.Export_Revenue_EUR/1000, color="#277945", label="Export revenue")
        axes[1].plot(d.index, d.Net_Variable_Cost_EUR/1000, color="#245b8f", label="Net cost")
        axes[1].set_ylabel("Thousand EUR per hour")
        axes[1].legend(ncol=3)
        axes[1].xaxis.set_major_locator(mdates.DayLocator())
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axes[1].set_xlim(d.index[0],d.index[-1])
        for ax in axes:
            _clean(ax)
        save(fig, folder / "01_dispatch_and_cost")


def plot_comparisons(summary, changes, folder, assumptions=None):
    folder = Path(folder)
    base = summary[summary.Case.eq("base")].sort_values("Scenario")
    if base.empty:
        return
    labels = base.Scenario.astype(str)
    x = np.arange(len(base))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    bottom = np.zeros(len(base))
    for t, color in PALETTE.items():
        v = base[f"{t}_Cost_MEUR"].to_numpy()
        if np.any(v > 1e-7):
            axes[0].bar(x, v, bottom=bottom, color=color, label=t)
            bottom += v
    axes[0].bar(x, -base.Export_Revenue_MEUR, color="#164e63", label="Export revenue (-)")
    axes[0].plot(x, base.Net_Variable_Cost_MEUR, "ko", label="Net cost")
    axes[0].axhline(0, color="black", lw=.7)
    axes[0].set_ylabel("Annual cost / revenue [million EUR]")
    axes[0].legend(fontsize=10, ncol=2)
    axes[0].set_title("Annual variable-cost breakdown")
    bars = axes[1].bar(x, base.Net_Cost_per_Demand_EUR_per_MWh,
                       color=[YEAR_COLORS[y] for y in base.Scenario])
    axes[1].bar_label(bars, fmt="%.2f", padding=4)
    axes[1].set_ylabel("Net variable cost / demand [EUR/MWh]")
    axes[1].set_title("Cost intensity (not LCOE or a retail tariff)")
    axes[1].margins(y=.2)
    for ax in axes:
        ax.set_xticks(x,labels)
        _clean(ax)
    save(fig, folder / "01_annual_cost_comparison")

    metrics = [("Net_Variable_Cost_MEUR","Net variable cost"),
               ("Lignite_GWh","Lignite generation"),
               ("Import_GWh","Imports"), ("Export_GWh","Exports"),
               ("Direct_CO2_Mt","Direct domestic CO2"),
               ("Renewable_GWh","Renewable generation")]
    fig, axes = plt.subplots(2,3,figsize=(12,7.5),layout="constrained")
    for ax,(metric,title) in zip(axes.flat,metrics):
        part = changes[changes.Case.eq("base") & changes.Metric.eq(metric)].sort_values("Scenario")
        vals = part.Change.to_numpy()
        bars = ax.bar(part.Scenario.astype(str), np.nan_to_num(vals),
                      color=[YEAR_COLORS[y] for y in part.Scenario])
        for b,v in zip(bars,vals):
            ax.annotate(f"{v:+.1f}%" if np.isfinite(v) else "N/A",
                        (b.get_x()+b.get_width()/2,b.get_height()),
                        xytext=(0,4 if v>=0 else -14),textcoords="offset points",ha="center",fontsize=11)
        ax.axhline(0,color="black",lw=.7)
        finite=vals[np.isfinite(vals)]
        extent=max(1,float(np.max(np.abs(finite)))) if len(finite) else 1
        ax.set_ylim(min(0,float(np.min(finite)) if len(finite) else 0)-.2*extent,
                    max(0,float(np.max(finite)) if len(finite) else 0)+.2*extent)
        ax.set_title(title,fontsize=14)
        ax.set_ylabel("Change vs 2025 [%]")
        _clean(ax)
    fig.suptitle("Scenario comparison: relative change from the 2025 benchmark")
    save(fig,folder / "02_percentage_changes_vs_2025")

    plot_generation_comparison(base, folder / "03_energy_and_trade_percentages")
    plot_storage_cost_comparison(base, folder, assumptions)
    plot_trade_comparison(base, folder)

    if summary.Case.nunique()>1:
        fig,axes=plt.subplots(1,3,figsize=(13,4.8),layout="constrained")
        specs=[("Net_Variable_Cost_MEUR","Net cost [million EUR]"),
               ("Direct_CO2_Mt","Direct CO2 [Mt]"),
               ("Renewable_Curtailment_pct","Renewable curtailment [%]")]
        for ax,(metric,label) in zip(axes,specs):
            for case,subset in summary.groupby("Case",sort=False):
                subset=subset.sort_values("Scenario")
                styles={"base":dict(color="#245b8f",marker="o",linewidth=2.5,markersize=5),
                        "no_export":dict(color="#d47826",marker="^",linewidth=1.5,markersize=6),
                        "cost_only":dict(color="#277945",marker="s",linestyle="--",linewidth=1.2,
                                         markersize=9,markerfacecolor="none")}
                ax.plot(subset.Scenario.astype(str),subset[metric],label=case.replace('_',' '),**styles[case])
            ax.set_ylabel(label)
            _clean(ax)
        axes[0].legend(fontsize=10)
        fig.suptitle("Model sensitivities: identical generation capacities and profiles")
        fig.supxlabel("Each sensitivity retains the same capacities, resource profiles and demand",fontsize=11)
        save(fig,folder / "04_policy_and_export_sensitivities")


def plot_generation_comparison(base, path):
    """Storage is shown without labelling recycled electricity as primary generation."""
    base=base.sort_values('Scenario')
    x=np.arange(len(base)); labels=base.Scenario.astype(str)
    fig,axes=plt.subplots(2,2,figsize=(14,10.5),layout='constrained')
    for ax, key, title, technologies in [
        (axes[0,0], 'Share_Domestic_pct', '(a) Domestic primary generation', ('Lignite','Wind','Solar','Hydro')),
        (axes[0,1], 'Grid_Injection_Share_pct', '(b) Gross domestic grid injections', ('Lignite','Wind','Solar','Hydro','BESS','PSH'))]:
        bottom=np.zeros(len(base))
        for tech in technologies:
            v=base[f'{tech}_{key}'].to_numpy()
            label={'BESS':'BESS discharge','PSH':'PSHP discharge','Solar':'PV to grid' if key.startswith('Grid') else 'Solar PV'}.get(tech,tech)
            ax.bar(x,v,bottom=bottom,color=PALETTE[tech],label=label)
            for i,z in enumerate(v):
                if z>=3:
                    ax.text(i,bottom[i]+z/2,f'{z:.1f}%',ha='center',va='center',fontsize=10,
                            color='white' if tech in ('Lignite','PSH') else 'black')
            bottom+=v
        ax.set_ylim(0,130)
        ax.legend(ncol=2,loc='upper center',fontsize=10)
        ax.set_ylabel('Share [%]')
        ax.set_title(title,fontsize=15)
    ax=axes[1,0]
    for offset,tech in [(-.2,'BESS'),(.2,'PSH')]:
        b=ax.bar(x+offset,base[f'{tech}_Discharge_over_Demand_pct'],.38,color=PALETTE[tech],
                 label='BESS discharge' if tech=='BESS' else 'PSHP discharge')
        ax.bar_label(b,fmt='%.2f%%',padding=3,fontsize=11)
    ax.set_ylim(0,max(1,base[['BESS_Discharge_over_Demand_pct','PSH_Discharge_over_Demand_pct']].max().max())*1.45)
    ax.legend(fontsize=11)
    ax.set_ylabel('Storage discharge / demand [%]')
    ax.set_title('(c) Storage contribution to annual supply',fontsize=15)
    ax=axes[1,1]
    for offset,metric,label,color in [(-.2,'Import_over_Demand_pct','Import / demand',PALETTE['Import']),
                                     (.2,'Export_over_Domestic_Generation_pct','Export / primary generation','#164e63')]:
        b=ax.bar(x+offset,base[metric],.38,label=label,color=color)
        ax.bar_label(b,fmt='%.1f%%',padding=3,fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(0,max(1,base[['Import_over_Demand_pct','Export_over_Domestic_Generation_pct']].max().max())*1.4)
    ax.set_title('(d) Cross-border trade exposure',fontsize=15)
    ax.set_ylabel('Ratio [%], denominators as labelled')
    for ax in axes.flat:
        ax.set_xticks(x,labels);_clean(ax)
    fig.suptitle('Comparison of scenarios 2025, 2030 and 2035',fontsize=18)
    fig.supxlabel('Grid injections exclude PV charging BESS and include storage discharge. Pumping is a grid withdrawal; storage is not primary generation.',fontsize=10)
    save(fig,path)


def plot_storage_period(year, d, folder, a):
    m=d.resample('MS').sum(); x=np.arange(len(m))
    fig,axes=plt.subplots(2,1,figsize=(12,8.5),layout='constrained')
    for offset,tech,charge,discharge in [(-.2,'BESS','BESS_Charge_MW','BESS_Discharge_MW'),
                                       (.2,'PSH','PSH_Pump_MW','PSH_Discharge_MW')]:
        label='BESS' if tech=='BESS' else 'PSHP'
        axes[0].bar(x+offset,m[discharge]/1000,.38,color=PALETTE[tech],label=label+' discharge')
        axes[0].bar(x+offset,-m[charge]/1000,.38,color=PALETTE[tech],alpha=.4,hatch='//',label=label+' charging / pumping (-)')
    axes[0].axhline(0,color='black',lw=.6)
    axes[0].set_xticks(x,[calendar.month_abbr[t.month] for t in m.index])
    axes[0].set_ylabel('Monthly energy [GWh]');axes[0].legend(ncol=2,fontsize=11)
    axes[0].margins(y=.3)
    if d[['BESS_Discharge_MW','PSH_Discharge_MW']].sum().sum()==0:
        axes[0].text(.5,.5,'No storage installed in Scenario 2025',ha='center',transform=axes[0].transAxes)
    fixed=storage_fixed_costs(year,a).groupby('Technology').sum(numeric_only=True).reindex(['BESS','PSH'])
    b=axes[1].bar(['BESS','PSHP'],fixed.Annualized_investment_EUR/1e6,color='#245b8f',label='Annualized investment')
    axes[1].bar(['BESS','PSHP'],fixed.Fixed_OM_EUR/1e6,bottom=fixed.Annualized_investment_EUR/1e6,
                color='#d47826',label='Fixed O&M')
    for i,value in enumerate(fixed.Annual_fixed_cost_EUR/1e6):
        axes[1].text(i,value,f'{value:.3f}',ha='center',va='bottom',fontsize=12)
    axes[1].set_ylabel('Annual fixed cost [million EUR]');axes[1].legend(fontsize=11)
    axes[1].set_ylim(0,max(1,float(fixed.Annual_fixed_cost_EUR.max()/1e6))*1.35)
    for ax in axes:_clean(ax)
    fig.suptitle(f'Scenario {year}: battery and pumped-storage economics',fontsize=18)
    fig.supxlabel('Fixed, lossless schedules retained. Charging electricity is already counted in generation/import costs. Real discount rate: 7%.',fontsize=10)
    save(fig,Path(folder)/'04_storage_energy_and_fixed_costs')


def plot_storage_cost_comparison(base, folder, a):
    if a is None:
        from .economics import read_assumptions
        a=read_assumptions()
    x=np.arange(len(base));labels=base.Scenario.astype(str)
    fig,axes=plt.subplots(1,2,figsize=(14,5.8),layout='constrained')
    bottom=np.zeros(len(base))
    for key,label,color in [('Net_Variable_Cost_MEUR','Net operating cost','#245b8f'),
                            ('BESS_Annual_fixed_cost_MEUR','BESS annual fixed cost',PALETTE['BESS']),
                            ('PSH_Annual_fixed_cost_MEUR','PSHP annual fixed cost',PALETTE['PSH'])]:
        v=base[key].to_numpy();axes[0].bar(x,v,bottom=bottom,label=label,color=color);bottom+=v
    for i,v in enumerate(bottom):axes[0].text(i,v,f'{v:.2f}',ha='center',va='bottom',fontsize=12)
    axes[0].set_ylim(0,max(1,float(max(bottom)))*1.3)
    axes[0].set_ylabel('Annual cost [million EUR]');axes[0].legend(fontsize=10)
    axes[0].set_title('(a) Operating cost plus storage fixed cost',fontsize=14)
    for rate in a['storage_discount_rate_sensitivity']:
        fixed=[storage_fixed_costs(int(y),a,rate).Annual_fixed_cost_EUR.sum()/1e6 for y in base.Scenario]
        axes[1].plot(x,fixed,'o-',label=f'{rate:.0%} real discount rate')
    axes[1].set_ylabel('Storage annual fixed cost [million EUR]')
    axes[1].legend(fontsize=10);axes[1].set_title('(b) Storage financing sensitivity',fontsize=14)
    for ax in axes:ax.set_xticks(x,labels);_clean(ax)
    fig.supxlabel('2025 cost benchmarks held constant. Other generation CAPEX/FOM is excluded; these bars are not total system cost or LCOE.',fontsize=10)
    save(fig,Path(folder)/'05_storage_economics_comparison')
    fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
    for offset,tech in [(-.25,'Wind'),(0,'Solar'),(.25,'Hydro')]:
        values=base[f'{tech}_Curtailment_pct'].to_numpy()
        b=ax.bar(x+offset,np.nan_to_num(values),.24,color=PALETTE[tech],label=tech)
        for bar,v in zip(b,values):
            ax.annotate(f'{v:.2f}%' if np.isfinite(v) else 'N/A',(bar.get_x()+bar.get_width()/2,bar.get_height()),
                        xytext=(0,4),textcoords='offset points',ha='center',fontsize=10)
    ax.set_xticks(x,labels);ax.legend(ncol=3)
    vmax=base[['Wind_Curtailment_pct','Solar_Curtailment_pct','Hydro_Curtailment_pct']].max().max()
    ax.set_ylim(0,max(1,float(vmax))*1.35)
    ax.set_ylabel('Curtailed / available energy [%]');ax.set_title('Renewable curtailment by scenario')
    _clean(ax);save(fig,Path(folder)/'06_renewable_curtailment_comparison')


def plot_trade_comparison(base, folder):
    x=np.arange(len(base));labels=base.Scenario.astype(str)
    fig,axes=plt.subplots(1,2,figsize=(13,5.8),layout='constrained')
    for ax,tech in zip(axes,['Import','Export']):
        reference=np.array([monthly_benchmark(int(y))[f'{tech}_benchmark_MWh'].sum()/1000 for y in base.Scenario])
        actual=base[f'{tech}_GWh'].to_numpy()
        for offset,values,label,color in [(-.2,reference,'ERO reference / demand-scaled projection','#c5cbd3'),
                                          (.2,actual,'Optimized dispatch','#245b8f' if tech=='Import' else '#277945')]:
            b=ax.bar(x+offset,values,.38,label=label,color=color)
            ax.bar_label(b,fmt='%.1f',padding=3,fontsize=10)
        ax.set_xticks(x,labels);ax.set_ylabel(f'Annual {tech.lower()} [GWh]');ax.set_title(tech)
        ax.set_ylim(0,max(max(reference),max(actual),1)*1.35);ax.legend(fontsize=9);_clean(ax)
    fig.suptitle('Trade comparison against the ERO 2025 benchmark')
    fig.supxlabel('2025 is observed; 2030 and 2035 references scale by 1.02 and 1.06. Imports are endogenous; exports have monthly energy allowances.',fontsize=10)
    save(fig,Path(folder)/'07_ero_trade_benchmark_comparison')
