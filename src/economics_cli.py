"""Reproducible optional economic run with isolated outputs."""
from __future__ import annotations
import argparse
import hashlib
import json
import logging
import shutil
from pathlib import Path
import platform
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import pypsa
import highspy
from .config import ROOT, SCENARIO_YEARS, LOAD_MULTIPLIERS
from .data_io import read_all
from .profiles import build_scenario_profiles, select_week
from .scenarios import SCENARIOS
from .results import extract_storage_soc
from .tables import scenario_capacity_table
from .economics import (DEFAULT_ASSUMPTIONS, read_assumptions, marginal_costs,
                        build_economic_network, solve_with_priority, solve_annual_by_month,
                        extract_economic_dispatch, summary_row, percentage_comparison, solver_gap_metrics)
from .economic_plots import plot_period, plot_comparisons
from .trade_benchmark import monthly_benchmark, trade_comparison
from .storage_economics import storage_fixed_costs
from .plotting import plot_thermal_dispatch_limits


def build_parser():
    p=argparse.ArgumentParser(description="Fixed-capacity economic analysis; original outputs are untouched.")
    p.add_argument("--years", nargs="+",type=int,choices=SCENARIO_YEARS,default=list(SCENARIO_YEARS))
    p.add_argument("--periods",nargs="+",choices=("annual","winter_week","summer_week"),
                   default=["annual","winter_week","summer_week"])
    p.add_argument("--assumptions",type=Path,default=DEFAULT_ASSUMPTIONS)
    p.add_argument("--export-capacity-mw",type=float,default=None,
                   help="economic export interface; default 1000 MW is an assumption, not measured NTC")
    p.add_argument("--output",type=Path,default=None,
                   help="default outputs/economics; subsequent runs get a timestamped folder")
    p.add_argument("--sensitivity",action="store_true",help="also solve annual no-export and cost-only cases")
    p.add_argument("--cost-gap",type=float,default=0.0001,help="Cost MIP relative gap, default 0.01%%; priority target remains 0.0001%%")
    p.add_argument("--no-plots",action="store_true")
    p.add_argument("--tables-only",action="store_true",help="write assumptions/capacity tables, without solving")
    p.add_argument("--resume",action="store_true",help="resume an interrupted run with identical inputs and options")
    p.add_argument("--sensitivity-cost-gap",type=float,default=0.001,
                   help="relative MIP tolerance for the optional no-export case (default 0.1%%); base remains 0.0001%%")
    return p


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    args=build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING,format="%(levelname)s: %(message)s")
    a=read_assumptions(args.assumptions)
    if args.export_capacity_mw is not None:
        if not np.isfinite(args.export_capacity_mw) or args.export_capacity_mw<0:
            raise ValueError("Export capacity must be non-negative.")
        a["export_capacity_mw"]=args.export_capacity_mw
    output=(args.output or ROOT/"outputs"/"economics").resolve()
    if args.output is None and not args.resume and (output/"run_manifest.json").exists():
        output=ROOT/"outputs"/f"economics_run_{datetime.now():%Y%m%d_%H%M%S}"
    protected=[ROOT/"data",ROOT/"src",ROOT/"graphical abstract",ROOT/"outputs"/"reproducibility"]
    protected += [ROOT/"outputs"/f"scenario_{y}" for y in SCENARIO_YEARS]
    protected += [ROOT/"outputs"/"comparison_2025_2030_2035"]
    if output==ROOT or output==ROOT/"outputs" or any(output==p or p in output.parents for p in protected):
        raise ValueError("Economic output must not overwrite original data, code or output folders.")
    output.mkdir(parents=True,exist_ok=True)
    # Explicitly refuse mixing new partial runs with old results.
    manifest=output/"run_manifest.json"
    if not 0 <= args.sensitivity_cost_gap <= 0.001:
        raise ValueError("Sensitivity cost gap must be between 0 and 0.001.")
    if manifest.exists() and not args.resume:
        raise FileExistsError(f"Existing economic run at {output}. Choose a new --output folder.")
    provenance={"command":sys.argv, "python":platform.python_version(),"pypsa":pypsa.__version__,
                "highs":highspy.Highs().version(), "cost_gap":args.cost_gap, "assumptions":a,"years":args.years,"periods":args.periods,
                "input_sha256":{str(p.relative_to(ROOT)):_hash(p) for p in (ROOT/"data"/"raw").iterdir() if p.is_file()},
                "status":"tables_only" if args.tables_only else "running"}
    provenance['load_multipliers']={str(y):factor for y,factor in LOAD_MULTIPLIERS.items()}
    provenance['economic_input_sha256']={str(p.relative_to(ROOT)):_hash(p) for p in
        (ROOT/'data/economics/assumptions.json', ROOT/'data/economics/ero_2025_monthly_trade.csv',
         ROOT/'data/economics/technology_data_2025_source.csv')}
    if args.resume and manifest.exists():
        prior=json.loads(manifest.read_text(encoding="utf-8"))
        for key in ("assumptions","years","periods","input_sha256","load_multipliers","economic_input_sha256"):
            if prior[key]!=provenance[key]:
                raise ValueError(f"Cannot resume: {key} differs from the saved run.")
    provenance["sensitivity"]=args.sensitivity
    provenance["sensitivity_cost_gap"]=args.sensitivity_cost_gap
    manifest.write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    (output/"assumptions_used.json").write_text(json.dumps(a,indent=2),encoding="utf-8")
    scenario_capacity_table().to_csv(output/"unchanged_capacity_summary.csv",index=False)
    rate_rows=[{"carrier":k,"marginal_cost_EUR_per_MWh":v} for k,v in marginal_costs(a).items()]
    rate_rows += [{"carrier":"BESS_discharge","marginal_cost_EUR_per_MWh":a["bess_vom_eur_per_mwh_discharge"]},
                  {"carrier":"PSHP_discharge","marginal_cost_EUR_per_MWh":a["psh_vom_eur_per_mwh_discharge"]}]
    pd.DataFrame(rate_rows).to_csv(
        output/"marginal_costs_used.csv",index=False)
    pd.concat([monthly_benchmark(y).reset_index() for y in args.years]).to_csv(output/"ero_trade_benchmarks.csv",index=False)
    pd.concat([storage_fixed_costs(y,a) for y in args.years]).to_csv(output/"storage_fixed_costs.csv",index=False)
    pd.concat([storage_fixed_costs(y,a,rate) for y in args.years for rate in a['storage_discount_rate_sensitivity']]).to_csv(output/"storage_discount_rate_sensitivity.csv",index=False)
    if args.tables_only:
        return 0
    source=read_all()
    profiles={y:build_scenario_profiles(source,y) for y in args.years}
    rows=[]
    def run_one(year, profile, period, case, settings, priority, cost_gap=1e-6):
        dest=output/case/f"scenario_{year}"/period
        if args.resume and (dest/"validation.json").exists() and (dest/"solved_network.nc").exists():
            n=pypsa.Network(dest/"solved_network.nc")
            if n.meta.get("economics_assumptions")!=settings:
                raise ValueError(f"Saved case assumptions differ: {dest}")
            audit=json.loads((dest/"solver_audit.json").read_text(encoding="utf-8"))
            if audit["renewable_priority"] != priority or any(r["termination"]!="optimal" for r in audit["stages"]):
                raise ValueError(f"Saved optimization was not completed: {dest}")
            d,checks,compliance=extract_economic_dispatch(n,year,profile,settings)
            rows.append(dict(summary_row(year,d,case=case,period=period,assumptions=settings), **solver_gap_metrics(audit)))
            if not args.no_plots and case=="base":
                plot_period(year,d,dest/"figures",period,settings)
                if period != "annual":
                    plot_thermal_dispatch_limits(year,d,period.replace("_week",""),dest/"figures/03_thermal_operating_limits.png")
            print(f"Revalidated saved {case} {year} {period}",flush=True)
            return
        print(f"Solving {case}: {year} {period} ({len(profile)} hours)",flush=True)
        n=build_economic_network(year,profile,settings,force_thermal_online=period=="summer_week")
        solver = solve_annual_by_month if period == "annual" else solve_with_priority
        audit=solver(n,dest,priority=priority,cost_mip_gap=cost_gap)
        d,checks,compliance=extract_economic_dispatch(n,year,profile,settings)
        d.to_csv(dest/"hourly_dispatch_and_cost.csv",float_format="%.9f")
        extract_storage_soc(n).to_csv(dest/"storage_soc.csv",float_format="%.9f")
        compliance.to_csv(dest/"thermal_compliance.csv",index=False)
        (dest/"validation.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
        n.export_to_netcdf(dest/"solved_network.nc")
        if period=="annual":
            trade_comparison(year,d,settings).to_csv(dest/"trade_benchmark_comparison.csv")
            d.resample("MS").sum().to_csv(dest/"monthly_energy_and_cost.csv")
        rows.append(dict(summary_row(year,d,case=case,period=period,assumptions=settings), **solver_gap_metrics(audit)))
        if not args.no_plots and case=="base":
            plot_period(year,d,dest/"figures",period,settings)
            if period != "annual":
                plot_thermal_dispatch_limits(year,d,period.replace("_week",""),dest/"figures/03_thermal_operating_limits.png")
        pd.DataFrame(rows).to_csv(output/"all_period_summary.csv",index=False)
        print(f"Validated {case} {year} {period}: net cost {n.objective/1e6:.3f} million EUR",flush=True)
    for year,profile in profiles.items():
        for period in args.periods:
            part=profile if period=="annual" else select_week(profile,month=1 if period=="winter_week" else 7)
            run_one(year,part,period,"base",a,True,args.cost_gap)
    if args.sensitivity and "annual" in args.periods:
        for year,profile in profiles.items():
            no_export=dict(a,export_capacity_mw=0.0)
            run_one(year,profile,"annual","no_export",no_export,True,args.sensitivity_cost_gap)
            run_one(year,profile,"annual","cost_only",a,False,args.sensitivity_cost_gap)
    summary=pd.DataFrame(rows)
    summary.to_csv(output/"all_period_summary.csv",index=False)
    annual=summary[summary.Period.eq("annual")]
    if not annual.empty:
        annual.to_csv(output/"annual_comparison.csv",index=False)
        changes=percentage_comparison(annual)
        changes.to_csv(output/"changes_vs_2025.csv",index=False)
        if args.sensitivity:
            base=annual[annual.Case.eq("base")].set_index("Scenario")
            sensitivity=[]
            for _,r in annual[annual.Case.ne("base")].iterrows():
                b=base.loc[r.Scenario]
                overlap = max(r.Monetary_Lower_Bound_MEUR,b.Monetary_Lower_Bound_MEUR) <= min(r.Net_Variable_Cost_MEUR,b.Net_Variable_Cost_MEUR)+1e-6
                sensitivity.append({"Scenario":r.Scenario,"Case":r.Case,
                    "Cost_optimality_intervals_overlap":bool(overlap),
                    "Interpretation":"Cost difference is within solver bounds; not an established policy effect" if overlap else "Cost intervals are separated under the stated assumptions",
                    "Net_cost_change_vs_base_MEUR":r.Net_Variable_Cost_MEUR-b.Net_Variable_Cost_MEUR,
                    "Renewable_change_vs_base_GWh":r.Renewable_GWh-b.Renewable_GWh,
                    "CO2_change_vs_base_pct":100*(r.Direct_CO2_Mt-b.Direct_CO2_Mt)/b.Direct_CO2_Mt})
            pd.DataFrame(sensitivity).to_csv(output/"sensitivity_vs_same_year_base.csv",index=False)
        if not args.no_plots:
            plot_comparisons(annual,changes,output/"comparison_figures",a)
            for year in args.years:
                dest=output/"base"/f"scenario_{year}"/"annual"/"figures"
                dest.mkdir(parents=True,exist_ok=True)
                for extension in ('png','svg'):
                    shutil.copy2(output/"comparison_figures"/f"03_energy_and_trade_percentages.{extension}",
                                 dest/f"02_generation_and_curtailment_percent.{extension}")
    provenance["figure_export"]={"png_dpi":600,"compression":"lossless","vector_format":"SVG"}
    provenance["status"]="completed"
    provenance["solved_periods"]=len(rows)
    manifest.write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    print(f"Completed. New results: {output}",flush=True)
    return 0
