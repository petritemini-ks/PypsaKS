"""Additive fixed-capacity economics with two-stage renewable priority.

The original network builder and all its physical assumptions are reused.
ERO-based monthly export-energy budgets constrain market access; capacities remain fixed.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

from .config import ROOT
from .numerics import MIP_FEASIBILITY_TOLERANCE, PRIMAL_FEASIBILITY_TOLERANCE
from .reporting_precision import unserved_hours
from .operation import read_operation, configure_operation, add_operation_constraints, storage_loss_expression, storage_loss_value, validate_storage
from .pypsa_compat import release_solver_model, assemble_monthly_results
from .network_builder import build_network
from .results import extract_dispatch, thermal_limit_compliance
from .trade_benchmark import add_trade_constraints, trade_comparison
from .storage_economics import storage_metrics
from .ev import read_ev_config, add_evs, add_ev_constraints, ev_loss_expression, extract_ev

DEFAULT_ASSUMPTIONS = ROOT / "data" / "economics" / "assumptions.json"
RENEWABLES = ("wind", "solar", "hydro")
PRIORITY_TOL_MWH = 0.001


def read_assumptions(path=DEFAULT_ASSUMPTIONS) -> dict:
    a = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = ("lignite_fuel_eur_per_mwh_th", "lignite_vom_eur_per_mwh",
            "wind_vom_eur_per_mwh", "solar_vom_eur_per_mwh",
            "hydro_vom_eur_per_mwh", "bess_vom_eur_per_mwh_discharge",
            "psh_vom_eur_per_mwh_discharge", "carbon_price_eur_per_t",
            "import_eur_per_mwh", "export_eur_per_mwh", "export_capacity_mw",
            "unserved_demand_penalty_eur_per_mwh")
    for key in keys:
        if not np.isfinite(a[key]) or a[key] < 0:
            raise ValueError(f"Invalid non-negative cost/limit: {key}")
    if not 0 < a["lignite_cost_efficiency"] <= 1:
        raise ValueError("Cost-calculation efficiency must be in (0,1].")
    if a["import_eur_per_mwh"] <= a["export_eur_per_mwh"]:
        raise ValueError("Import price must exceed export price to preclude buy/sell arbitrage.")
    if a.get("export_energy_policy") not in ("ero_monthly_scaled", "unbounded"):
        raise ValueError("Unknown export energy policy")
    for key in ("storage_discount_rate", "trade_budget_multiplier"):
        if not np.isfinite(a[key]) or a[key] < 0:
            raise ValueError(f"Invalid assumption: {key}")
    if a.get("main_objective", "renewable_priority") not in ("adequacy_then_cost", "renewable_priority"):
        raise ValueError("main_objective must be adequacy_then_cost or renewable_priority")
    for price in a.get("carbon_price_scenarios_eur_per_t", []):
        if not np.isfinite(price) or price < 0:
            raise ValueError("Carbon-price scenarios must be non-negative")
    a["operation"] = read_operation()
    return a


def renewable_priority(a: dict) -> bool:
    """True when the main cases keep the earlier renewable-use stage before cost."""
    return a.get("main_objective", "renewable_priority") == "renewable_priority"


def marginal_costs(a: dict) -> dict:
    return {
        "lignite": a["lignite_fuel_eur_per_mwh_th"] / a["lignite_cost_efficiency"]
                   + a["lignite_vom_eur_per_mwh"],
        "wind": a["wind_vom_eur_per_mwh"],
        "solar": a["solar_vom_eur_per_mwh"],
        "hydro": a["hydro_vom_eur_per_mwh"],
        "import": a["import_eur_per_mwh"],
        "export": -a["export_eur_per_mwh"],
    }


def build_economic_network(year: int, profile: pd.DataFrame, a: dict,
                           *, force_thermal_online=False, ev_config=None):
    operation = a.get("operation", read_operation())
    force_thermal_online = force_thermal_online and operation["force_thermal_online_summer"]
    n = build_network(year, profile, unit_commitment=not force_thermal_online,
                      force_thermal_online=force_thermal_online)
    for carrier, cost in marginal_costs(a).items():
        n.generators.loc[n.generators.carrier == carrier, "marginal_cost"] = cost
    coal = n.generators.carrier.eq("lignite")
    n.generators.loc[coal, "marginal_cost"] += (
        n.generators.loc[coal, "emission_factor_t_per_mwh"] * a["carbon_price_eur_per_t"]
    )
    n.generators.loc[n.generators.carrier.eq('unserved_demand'), 'marginal_cost'] = a['unserved_demand_penalty_eur_per_mwh']
    for name in n.links.index:
        if name.endswith(" Discharge") and "BESS" in name:
            n.links.loc[name, "marginal_cost"] = a["bess_vom_eur_per_mwh_discharge"]
        elif name == "PSHP Turbine":
            n.links.loc[name, "marginal_cost"] = a["psh_vom_eur_per_mwh_discharge"]
    if a["export_capacity_mw"] > 0:
        n.add("Carrier", "export")
        n.add("Generator", "Export", bus="Kosovo", carrier="export", sign=-1,
              p_nom=a["export_capacity_mw"], marginal_cost=-a["export_eur_per_mwh"])
    n.meta.update(economics_assumptions=a,
                  economic_method=("maximize renewable MWh, then minimize net variable operating cost" if renewable_priority(a)
                                   else "minimize unserved demand, then net variable operating cost"))
    configure_operation(n, operation, a)
    add_evs(n, year, read_ev_config() if ev_config is None else ev_config)
    return n


def _solver_record(n, stage, status):
    if tuple(status) != ("ok", "optimal"):
        raise RuntimeError(f"{stage} was not optimal: {status}; no results published.")
    info = n.model.solver_model.getInfo()
    is_mip = bool(n.generators.committable.any() or bool(n.meta.get("storage_pairs")) or any(g["discharges"] for g in n.meta.get("ev_cohorts",[])))
    return {"stage": stage, "status": status[0], "termination": status[1],
            "objective": float(n.objective),
            "mip_gap": float(info.mip_gap) if is_mip and np.isfinite(info.mip_gap) else None,
            "dual_bound": float(info.mip_dual_bound) if is_mip else None,
            "problem_type": "MIP" if is_mip else "LP"}


def _solve_stage(n, directory, log_name, options, attempts):
    """Retry a numerical presolve failure once, without changing the model.

    HiGHS can reject a feasible lexicographic MIP during presolve after an
    earlier optimum becomes a tight constraint. An independent solve with
    presolve disabled must still terminate optimally and pass all audits.
    Never relax physical constraints, priority bounds or solver tolerances.
    """
    history = attempts.setdefault(log_name, [])
    # The previous lexicographic solution is feasible for the next stage's
    # newly added optimum bound (within the existing tolerance). Offer it as
    # a MIP start; never fix decisions or change the feasible region.
    warmstart = None
    native = getattr(getattr(n, 'model', None), 'solver_model', None)
    if native is not None and hasattr(native, 'writeSolution'):
        try:
            import highspy
            if native.getModelStatus() == highspy.HighsModelStatus.kOptimal:
                path = directory / log_name.replace('.log', '_start.sol')
                if native.writeSolution(str(path), 0) == highspy.HighsStatus.kOk:
                    warmstart = path
        except Exception as error:
            print(f'[SOLVER] Starting without a saved incumbent: {error}', flush=True)
    for retry in (False, True):
        settings = dict(options)
        if warmstart is not None: settings['warmstart_fn'] = warmstart
        if retry:
            settings['presolve'] = 'off'
        log = directory / (log_name.replace('.log', '_presolve_off.log') if retry else log_name)
        status = n.optimize.solve_model(**settings, log_file=str(log))
        history.append(dict(status=list(status), presolve=settings.get('presolve', 'on'),
                            log_file=log.name, warmstart_file=warmstart.name if warmstart else None))
        (directory/'solver_attempts.json').write_text(
            json.dumps(attempts, indent=2), encoding='utf-8')
        if tuple(status) == ('ok', 'optimal'):
            return status
        if retry or tuple(status) not in {
            ('warning', 'infeasible'), ('error', 'internal_solver_error')
        }:
            return status
        print(f'[SOLVER RETRY] {log_name}: {status[1]}; retrying the identical model '
              'with presolve disabled.', flush=True)
    return status


TRADE_NETTING_TOLERANCE_MW = 1e-4  # the tolerance of the validation check on the same quantity


def net_simultaneous_trade(n):
    """Cancel import against export where the solver left both in one hour.

    Importing and exporting in the same hour only loses the buy/sell spread,
    so an exact optimum never contains it. A solution accepted within the
    relative cost gap can: in a period with a large cost (a week of maximum
    imports) a 0.1 % gap is several thousand EUR, enough to leave hundreds of
    MWh of such trade. Reducing both flows by their common part keeps every
    constraint satisfied (same net exchange, less export against the monthly
    budget, less import against the interface limit) and lowers the cost, so
    the result is a feasible solution at least as good as the solver's.
    Solutions without simultaneous trade are returned unchanged.
    """
    p = n.generators_t.p
    record = dict(netted_import_export_MWh=0., netting_saving_EUR=0.)
    if 'Import' not in p.columns or 'Export' not in p.columns:
        return record
    both = np.minimum(p['Import'], p['Export']).clip(lower=0.)
    if float(both.max()) <= TRADE_NETTING_TOLERANCE_MW:
        return record
    cost = n.get_switchable_as_dense('Generator', 'marginal_cost')
    spread = cost['Import'] + cost['Export']  # export carries its price as a negative cost
    if float(spread.min()) <= 0:
        raise RuntimeError('Import price must exceed export price; simultaneous trade cannot be netted.')
    weights = n.snapshot_weightings.objective
    saving = float((both*spread*weights).sum())
    p['Import'] = p['Import'] - both
    p['Export'] = p['Export'] - both
    from .pypsa_compat import set_objective
    set_objective(n, float(n.objective) - saving)
    record.update(netted_import_export_MWh=float((both*weights).sum()), netting_saving_EUR=saving)
    return record


def solve_with_priority(n, directory: Path, *, priority=True, cost_mip_gap=1e-6,
                        priority_tolerance=PRIORITY_TOL_MWH):
    """Lexicographic optimization: no arbitrary negative renewable subsidy.

    Renewable MWh includes direct generation, not storage discharge. The
    numerical tolerance is one kWh over the entire solved period.
    """
    directory.mkdir(parents=True, exist_ok=True)
    n.optimize.create_model()
    m = n.model
    add_trade_constraints(n)
    add_ev_constraints(n)
    add_operation_constraints(n)
    monetary_objective = m.objective.expression
    names = n.generators.index[n.generators.carrier.isin(RENEWABLES)]
    p = m.variables["Generator-p"]
    name_dim = next(d for d in p.dims if d != "snapshot")
    weights = xr.DataArray(n.snapshot_weightings.objective.to_numpy(),
                           coords={"snapshot": n.snapshots}, dims="snapshot")
    renewable_energy = (p.sel({name_dim: names}) * weights).sum()
    # Deduct EV conversion losses from the renewable-priority score so losses
    # cannot be rewarded as useful renewable uptake.
    priority_energy = renewable_energy - ev_loss_expression(n) - storage_loss_expression(n)
    records = []
    attempts = {}
    optimum = None
    if not 0 <= cost_mip_gap <= 0.002:
        raise ValueError("Cost MIP gap must be between 0 and 0.002 (0.2%).")
    # Use HiGHS' standard feasibility tolerances. The old 1e-8 override caused
    # an internal solve error in annual MIPs despite an acceptable cost gap.
    # Independent dispatch, SOC, adequacy and renewable-floor checks still apply.
    from parallel_runtime import solver_thread_count
    threads = solver_thread_count()
    common = dict(solver_name="highs", io_api="direct", parallel="on", threads=threads, mip_rel_gap=1e-6,
                  mip_abs_gap=1e-5, mip_feasibility_tolerance=MIP_FEASIBILITY_TOLERANCE,
                  primal_feasibility_tolerance=PRIMAL_FEASIBILITY_TOLERANCE, log_to_console=False)
    renewable_gap = float(n.meta.get('operation', {}).get('renewable_mip_gap', 1e-6))
    if not np.isfinite(renewable_gap) or not 0 <= renewable_gap <= .001:
        raise ValueError('Renewable relative MIP gap must be between 0 and 0.001')
    time_limit = n.meta.get('operation', {}).get('solver_time_limit_seconds')
    if time_limit is not None:
        common['time_limit'] = float(time_limit)
    reliability_optimum = None; unserved_penalty = 0.
    if 'Unserved Demand' in n.generators.index:
        hourly_unserved = p.sel({name_dim:'Unserved Demand'})*weights
        unserved = hourly_unserved.sum()
        # Rolling horizon: hours after `kept_hours` are look-ahead only and are
        # solved again in the next window. Their end-of-window storage targets
        # can create a shortage that never materializes, so unserved energy in
        # the kept hours is minimized first and look-ahead shortage is never
        # allowed to displace it.
        kept_hours = int(n.meta.get('kept_hours') or len(n.snapshots))
        if 0 < kept_hours < len(n.snapshots):
            kept_unserved = hourly_unserved.sel(snapshot=n.snapshots[:kept_hours]).sum()
            later_unserved = hourly_unserved.sel(snapshot=n.snapshots[kept_hours:]).sum()
            m.add_objective(kept_unserved + 1e-3*later_unserved, overwrite=True)
        else:
            kept_unserved = later_unserved = None
            m.add_objective(unserved, overwrite=True)
        status=_solve_stage(n, directory, '00_adequacy_solver.log', common, attempts)
        records.append(_solver_record(n,'minimum_domestic_unserved_MWh',status))
        solved_unserved = n.generators_t.p['Unserved Demand']
        reliability_optimum=float(solved_unserved.sum())
        records[-1]['objective'] = reliability_optimum  # MWh in the whole solved period
        if kept_unserved is not None:
            kept_optimum = float(solved_unserved.iloc[:kept_hours].sum())
            records[-1]['kept_hours_unserved_MWh'] = kept_optimum
            m.add_constraints(kept_unserved<=kept_optimum+1e-6,name='EV-adequacy-ceiling-kept')
        m.add_constraints(unserved<=reliability_optimum+1e-6,name='EV-adequacy-ceiling')
        # Unserved energy is now fixed, so its penalty is a constant of the cost
        # stage. Left in the objective it inflates the relative gap in every
        # period with a shortage (10,000 EUR/MWh): a 0.1 % gap then tolerates
        # thousands of EUR of avoidable cost, such as importing and exporting
        # in the same hour. The cost stage therefore minimizes operating cost
        # alone and the penalty is added back to the reported objective.
        penalty = float(n.generators.loc['Unserved Demand', 'marginal_cost'])
        if penalty > 0:
            monetary_objective = monetary_objective - penalty*unserved
            unserved_penalty = penalty
    if priority:
        # Adequacy above retains 1e-6; only the renewable objective gap changes.
        common['mip_rel_gap'] = renewable_gap
        m.add_objective(-priority_energy, overwrite=True)
        status = _solve_stage(n, directory, '01_priority_solver.log', common, attempts)
        records.append(_solver_record(n, "renewable_priority_MWh", status))
        optimum = float(n.generators_t.p[names].sum(axis=1).mul(
            n.snapshot_weightings.objective).sum())
        optimum -= float(extract_ev(n)[0].EV_Loss_MW.sum()) + storage_loss_value(n)
        m.add_constraints(priority_energy >= optimum - priority_tolerance,
                          name="Renewable-priority-energy-floor")
        m.add_objective(monetary_objective, overwrite=True)
    m.add_objective(monetary_objective, overwrite=True)
    common["mip_rel_gap"] = cost_mip_gap
    status = _solve_stage(n, directory, '02_cost_solver.log', common, attempts)
    records.append(_solver_record(n, "net_variable_cost_EUR", status))
    records[-1].update(net_simultaneous_trade(n))
    if unserved_penalty:
        from .pypsa_compat import set_objective
        set_objective(n, float(n.objective)+unserved_penalty*float(
            n.generators_t.p['Unserved Demand'].mul(n.snapshot_weightings.objective).sum()))
    actual = float(n.generators_t.p[names].sum(axis=1).mul(n.snapshot_weightings.objective).sum())
    gross_actual = actual
    actual -= float(extract_ev(n)[0].EV_Loss_MW.sum()) + storage_loss_value(n)
    if optimum is not None and actual < optimum - priority_tolerance - 1e-5:
        raise RuntimeError("Renewable priority floor violated.")
    if reliability_optimum is not None and n.generators_t.p['Unserved Demand'].sum()>reliability_optimum+1e-4:
        raise RuntimeError('Domestic adequacy floor violated.')
    report = {"priority_metric": "renewable generation minus EV and stationary storage losses",
              "solver_threads_per_worker": threads, "solver_io_api": "direct", "solver_parallel": "on",
              "gross_renewable_MWh":gross_actual,"minimum_domestic_unserved_MWh":reliability_optimum,
              "renewable_priority": priority, "optimal_renewable_MWh": optimum,
              "final_renewable_MWh": actual, "priority_tolerance_MWh": priority_tolerance,
              "adequacy_solver_relative_gap_target": 1e-6,
              "priority_solver_relative_gap_target": renewable_gap,
              "cost_solver_relative_gap_target": cost_mip_gap,
              "mip_feasibility_tolerance": MIP_FEASIBILITY_TOLERANCE,
              "primal_feasibility_tolerance": PRIMAL_FEASIBILITY_TOLERANCE,
              "solver_attempts": attempts, "stages": records}
    (directory / "solver_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def solve_annual_by_month(n, directory, *, priority=True, cost_mip_gap=0.0001):
    """Exact temporal decomposition for this model's prescribed daily storage.

    There is no ramping, start-up cost, minimum up/down duration, reservoir
    optimization, or inter-month trade budget. Fixed lossless storage schedules
    balance daily. Thus each calendar month is an independent feasible set;
    summing its renewable optimum and monetary optimum yields the annual
    lexicographic solution (within the recorded summed tolerances). Refuse
    decomposition if those conditions cease to hold.
    """
    op=n.meta.get('operation',{})
    if n.meta.get('storage_pairs') or n.meta.get('ev_cohorts') or op.get('import_energy_cap_mwh') is not None or op.get('emissions_cap_t') is not None:
        # Chronological operating constraints and flexible EV SOC couples months: use one chronological annual problem.
        return solve_with_priority(n, Path(directory), priority=priority, cost_mip_gap=cost_mip_gap)
    if not np.allclose(n.snapshot_weightings.objective, 1):
        raise ValueError('Monthly decomposition requires unit hourly weights.')
    for field in ('min_up_time', 'min_down_time', 'start_up_cost', 'shut_down_cost'):
        if n.generators[field].fillna(0).ne(0).any():
            raise ValueError(f'Monthly decomposition is invalid with {field}.')
    for field in ('ramp_limit_up', 'ramp_limit_down'):
        if n.generators[field].notna().any():
            raise ValueError('Monthly decomposition is invalid with ramp limits.')
    if not n.links.empty:
        if not (n.links.efficiency == 1).all():
            raise ValueError('Decomposition requires the existing lossless links.')
        for link in n.links.index[n.links.carrier.isin(['battery','psh'])]:
            if not np.allclose(n.links_t.p_min_pu[link], n.links_t.p_max_pu[link]):
                raise ValueError('Flexible storage requires a chronological full-year solve.')
    if not n.stores.empty and n.stores.standing_loss.ne(0).any():
        raise ValueError('Storage standing losses require a full-year solve.')
    months = sorted(set(n.snapshots.month))
    parts, audits = [], []
    for month in months:
        snapshots = n.snapshots[n.snapshots.month == month]
        part = n.copy(snapshots=snapshots)
        print(f'  Annual subproblem: month {month:02d} ({len(snapshots)} hours)', flush=True)
        audit = solve_with_priority(part, Path(directory)/f'month_{month:02d}',
                                    priority=priority, cost_mip_gap=cost_mip_gap,
                                    priority_tolerance=PRIORITY_TOL_MWH/len(months))
        # Release the native solver and Linopy arrays before the next month.
        # All solved PyPSA time series and the scalar objective are retained.
        release_solver_model(part)
        parts.append(part); audits.append(audit)
    assemble_monthly_results(n, parts)
    # Fix the arbitrary cyclic BESS energy offset at zero; verify feasibility
    # across every month boundary without changing any power flow.
    for name, store in n.stores.iterrows():
        power = n.stores_t.p[name]
        if power.groupby(power.index.date).sum().abs().max() > 1e-5:
            raise RuntimeError('Storage no longer balances daily: monthly decomposition invalid.')
        energy = float(store.e_initial) - power.cumsum()
        if energy.min() < -1e-5 or energy.max() > store.e_nom + 1e-5:
            raise RuntimeError('Assembled annual storage trajectory violates energy bounds.')
        n.stores_t.e[name] = energy.clip(lower=0.)
    report = dict(renewable_priority=priority,
                  decomposition='independent calendar months; fixed daily-balanced storage; no thermal intertemporal constraints',
                  optimal_renewable_MWh=sum(a['optimal_renewable_MWh'] for a in audits) if priority else None,
                  final_renewable_MWh=sum(a['final_renewable_MWh'] for a in audits),
                  priority_tolerance_MWh=PRIORITY_TOL_MWH,
                  adequacy_solver_relative_gap_target=1e-6,
                  priority_solver_relative_gap_target=op.get('renewable_mip_gap', 1e-6),
                  cost_solver_relative_gap_target=cost_mip_gap,
                  stages=[dict(stage,month=month) for month,a in zip(months,audits) for stage in a['stages']])
    Path(directory,'solver_audit.json').write_text(json.dumps(report,indent=2))
    return report


def extract_economic_dispatch(n, year, profile, a):
    d = extract_dispatch(n, year, profile)
    d["Export_MW"] = n.generators_t.p["Export"] if "Export" in n.generators.index else 0.0
    ev, ev_checks = extract_ev(n)
    d = pd.concat([d, ev], axis=1)
    d['Base_Load_MW']=d.Load_MW
    d['Grid_Withdrawal_Load_MW']=d.Load_MW+d.EV_Charge_MW
    d['Net_EV_Grid_Load_MW']=d.EV_Charge_MW-d.EV_Discharge_MW
    d["Net_Supply_MW"] += d.EV_Discharge_MW-d.EV_Charge_MW
    d["Net_Supply_MW"] -= d["Export_MW"]
    d["Balance_Error_MW"] = d["Net_Supply_MW"] - d["Served_Load_MW"]
    d["Hydro_Potential_MW"] = profile["Hydro_Potential_MW"]
    d["Hydro_Curtailment_MW"] = (d.Hydro_Potential_MW - d.Hydro_MW).clip(lower=0)
    mc = marginal_costs(a)
    for carrier in ("Lignite", "Wind", "Solar", "Hydro", "Import"):
        d[f"{carrier}_Cost_EUR"] = d[f"{carrier}_MW"] * mc[carrier.lower()]
    d["BESS_Cost_EUR"] = d.BESS_Discharge_MW * a["bess_vom_eur_per_mwh_discharge"]
    d["PSH_Cost_EUR"] = d.PSH_Discharge_MW * a["psh_vom_eur_per_mwh_discharge"]
    d["Unserved_Cost_EUR"] = d.Unserved_Demand_MW * a["unserved_demand_penalty_eur_per_mwh"]
    d["Carbon_Cost_EUR"] = d.CO2_t * a["carbon_price_eur_per_t"]
    d["Export_Revenue_EUR"] = d.Export_MW * a["export_eur_per_mwh"]
    for key, field in [('Start_Up','start_up'), ('Shut_Down','shut_down')]:
        table = getattr(n.generators_t, field, pd.DataFrame(index=n.snapshots))
        rates = n.generators[field+'_cost']
        d[key+'_Cost_EUR'] = table.mul(rates.reindex(table.columns),axis=1).sum(axis=1) if not table.empty else 0.
    from .operation import load_following_cost_series
    d['Load_Following_Cost_EUR'] = load_following_cost_series(n).to_numpy()
    for tech in ('battery','psh'):
        label = 'BESS' if tech=='battery' else 'PSH'
        stores = n.stores.index[n.stores.carrier.eq(tech)]
        d[label+'_SOC_MWh'] = n.stores_t.e[stores].sum(axis=1) if len(stores) else 0.
        links = n.links.index[n.links.carrier.eq(tech)]
        d[label+'_Loss_MW'] = (n.links_t.p0[links]+n.links_t.p1[links]).sum(axis=1) if len(links) else 0.
        for store in stores:
            previous=n.stores_t.e[store].shift(1); previous.iloc[0]=n.stores.loc[store,'e_initial']
            d[label+'_Loss_MW'] += previous*n.stores.loc[store,'standing_loss']
    cost_cols = [c for c in d if c.endswith("_Cost_EUR")]
    d["Gross_Variable_Cost_EUR"] = d[cost_cols].sum(axis=1)
    d["Net_Variable_Cost_EUR"] = d.Gross_Variable_Cost_EUR - d.Export_Revenue_EUR
    # The inherited model uses consecutive, unit-weight hourly snapshots.
    if not np.allclose(n.snapshot_weightings.objective, 1):
        raise ValueError("Economic reporting currently requires unit-weight hourly snapshots.")
    if n.meta.get('rolling_horizon'):
        # Window objectives include discarded look-ahead hours, so the annual
        # objective is defined as the cost of the kept dispatch itself.
        from .pypsa_compat import set_objective
        set_objective(n, float(d.Net_Variable_Cost_EUR.sum()))
    error = abs(d.Net_Variable_Cost_EUR.sum() - n.objective)
    if error > max(0.1, abs(n.objective)*1e-8):
        raise RuntimeError(f"Reported costs do not reconcile to solver objective: {error} EUR")
    checks = {
        "max_balance_error_MW": float(d.Balance_Error_MW.abs().max()),
        "max_simultaneous_import_export_MW": float(np.minimum(d.Import_MW, d.Export_MW).max()),
        "max_bess_charge_error_MW": float(d.BESS_Charge_Schedule_Error_MW.abs().max()),
        "max_bess_discharge_error_MW": float(d.BESS_Discharge_Schedule_Error_MW.abs().max()),
        "max_bess_non_solar_source_MW": float(d.BESS_Solar_Source_Violation_MW.max()),
        "max_psh_pump_schedule_error_MW": float((d.PSH_Pump_MW-profile.PSH_Pump_MW).abs().max()),
        "max_psh_discharge_schedule_error_MW": float((d.PSH_Discharge_MW-profile.PSH_Discharge_MW).abs().max()),
        "objective_reconciliation_EUR": float(error),
    }
    op = n.meta.get('operation', {})
    if op.get('storage_mode') != 'scheduled' or op.get('disabled_storage'):
        for key in list(checks):
            if 'schedule_error' in key or key in ('max_bess_charge_error_MW','max_bess_discharge_error_MW'):
                del checks[key]
    if op.get('battery', {}).get('charging_source') == 'grid':
        checks.pop('max_bess_non_solar_source_MW', None)
    checks.update(validate_storage(n))
    checks.update(ev_checks)
    for key, value in checks.items():
        if key.endswith("_MW") and value > 1e-4:
            raise RuntimeError(f"Economic result validation failed: {key}={value}")
    if a.get("export_energy_policy") == "ero_monthly_scaled":
        comparison = trade_comparison(year, d, a)
        violation = float(comparison.Export_budget_violation_MWh.max())
        checks["max_export_budget_violation_MWh"] = violation
        if violation > 0.01:
            raise RuntimeError(f"ERO export budget violated by {violation} MWh")
    compliance = thermal_limit_compliance(year, d, required_online_hours=(
        len(d) if n.meta["force_thermal_online"] and not n.meta.get("sampled_thermal_availability") else None))
    if not compliance.Compliant.all():
        raise RuntimeError("Thermal minimum/maximum constraint violation: "+compliance.loc[~compliance.Compliant].to_json(orient="records"))
    if "Full_Period_Online" in compliance and not compliance.Full_Period_Online.all():
        raise RuntimeError("Summer all-online rule violated.")
    return d, checks, compliance


def summary_row(year, d, *, case="base", period="annual", assumptions=None):
    primary = {c: float(d[f"{c}_MW"].sum()) for c in ("Lignite", "Wind", "Solar", "Hydro")}
    demand = float(d.Load_MW.sum())
    generated = sum(primary.values())
    renewable = sum(primary[c] for c in ("Wind", "Solar", "Hydro"))
    potential = float(d[[f"{c}_Potential_MW" for c in ("Wind", "Solar", "Hydro")]].sum().sum())
    row = {"Scenario": year, "Case": case, "Period": period, "Hours": len(d),
           "Demand_GWh": demand/1000, "Domestic_Generation_GWh": generated/1000,
           "Import_GWh": d.Import_MW.sum()/1000, "Export_GWh": d.Export_MW.sum()/1000,
           "Net_Imports_GWh": (d.Import_MW.sum()-d.Export_MW.sum())/1000,
           "Renewable_GWh": renewable/1000,
           "Renewable_Share_Domestic_pct": 100*renewable/generated if generated else np.nan,
           "Import_over_Demand_pct": 100*d.Import_MW.sum()/demand,
           "Export_over_Domestic_Generation_pct": 100*d.Export_MW.sum()/generated,
           "Renewable_Curtailment_pct": 100*max(0,potential-renewable)/potential if potential else np.nan,
           "Direct_CO2_Mt": d.CO2_t.sum()/1e6,
           "Domestic_CO2_Intensity_kg_per_MWh": d.CO2_t.sum()*1000/generated,
           "Gross_Variable_Cost_MEUR": d.Gross_Variable_Cost_EUR.sum()/1e6,
           "Export_Revenue_MEUR": d.Export_Revenue_EUR.sum()/1e6,
           "Net_Variable_Cost_MEUR": d.Net_Variable_Cost_EUR.sum()/1e6,
           "Net_Cost_per_Demand_EUR_per_MWh": d.Net_Variable_Cost_EUR.sum()/demand}
    for c, energy in primary.items():
        row[f"{c}_GWh"] = energy/1000
        row[f"{c}_Share_Domestic_pct"] = 100*energy/generated if generated else np.nan
    for c in ("Wind", "Solar", "Hydro"):
        p = d[f"{c}_Potential_MW"].sum()
        row[f"{c}_Curtailment_pct"] = 100*max(0,p-primary[c])/p if p > 0 else np.nan
    for c in ("Lignite", "Wind", "Solar", "Hydro", "Import", "BESS", "PSH", "Carbon", "Unserved", "Start_Up", "Shut_Down"):
        row[f"{c}_Cost_MEUR"] = d[f"{c}_Cost_EUR"].sum()/1e6
    for label in ('BESS', 'PSH'):
        row[label+'_Loss_GWh'] = float(d.get(label+'_Loss_MW',pd.Series([0.])).sum())/1000
    row['Load_Following_Cost_MEUR'] = float(d.get('Load_Following_Cost_EUR',pd.Series([0.])).sum())/1e6
    row['Thermal_Transition_Cost_MEUR'] = float(d.get('Start_Up_Cost_EUR',pd.Series([0.])).sum()+d.get('Shut_Down_Cost_EUR',pd.Series([0.])).sum())/1e6
    row['Unserved_Energy_MWh'] = float(d.Unserved_Demand_MW.sum())
    row['Unserved_Hours'] = unserved_hours(d.Unserved_Demand_MW)
    row['Max_Unserved_Demand_MW'] = float(d.Unserved_Demand_MW.max())
    for key in ('Charge','Discharge','Driving','Loss'):
        row[f'EV_{key}_GWh']=float(d.get(f'EV_{key}_MW',pd.Series([0.])).sum())/1000
    row['EV_Degradation_Cost_MEUR']=float(d.get('EV_Degradation_Cost_EUR',pd.Series([0.])).sum())/1e6
    row['Base_Demand_GWh']=demand/1000
    row['Grid_Withdrawal_Including_EV_GWh']=(demand+row['EV_Charge_GWh']*1000)/1000
    row['Net_EV_Grid_Load_GWh']=row['EV_Charge_GWh']-row['EV_Discharge_GWh']
    row['Import_over_Grid_Withdrawal_pct']=100*row['Import_GWh']/row['Grid_Withdrawal_Including_EV_GWh']
    assumptions = assumptions or read_assumptions()
    row.update(storage_metrics(year, d, assumptions))
    from .system_cost import system_cost_metrics
    row['Carbon_Price_EUR_per_t'] = float(assumptions['carbon_price_eur_per_t'])
    row.update(system_cost_metrics(year, row, assumptions, len(d)))
    # Gross domestic grid injections are a separate denominator from primary
    # generation. PV directed into batteries does not enter the grid directly.
    injections = dict(primary)
    injections['Solar'] -= float(d.get('BESS_Charge_From_Solar_MW',d.BESS_Charge_MW).sum())
    injections['BESS'] = float(d.BESS_Discharge_MW.sum())
    injections['PSH'] = float(d.PSH_Discharge_MW.sum())
    injections['EV_V2G']=float(d.get('EV_Discharge_MW',pd.Series([0.])).sum())
    total = sum(injections.values())
    row['Gross_Domestic_Grid_Injection_GWh'] = total / 1000
    for tech, value in injections.items():
        row[f'{tech}_Grid_Injection_Share_pct'] = 100*value/total if total else np.nan
    return row


def percentage_comparison(summary):
    """Percent change for amounts; percentage-point change for percentage shares."""
    rows = []
    for case, subset in summary.groupby("Case"):
        if 2025 not in subset.Scenario.values:
            continue
        base = subset.set_index("Scenario").loc[2025]
        for _, row in subset.iterrows():
            for metric in subset.select_dtypes(include="number").columns:
                if metric in ("Scenario", "Hours"):
                    continue
                b, v = float(base[metric]), float(row[metric])
                is_share = metric.endswith("_pct")
                change = v-b if is_share else 100*(v-b)/abs(b) if abs(b) > 1e-9 else np.nan
                rows.append({"Case": case, "Scenario": int(row.Scenario), "Metric": metric,
                             "Reference_2025": b, "Value": v, "Change": change,
                             "Change_Unit": "percentage points" if is_share else "%",
                             "Definition": "value minus 2025" if is_share else
                             "100*(value-2025)/abs(2025); blank if 2025=0"})
    return pd.DataFrame(rows)


def solver_gap_metrics(audit):
    """Aggregate valid lower bounds; do not mistake MIP tolerance for a CI."""
    stages = [s for s in audit['stages'] if s['stage'] == 'net_variable_cost_EUR']
    objective = sum(s['objective'] for s in stages)
    bound = sum(s['dual_bound'] if s['dual_bound'] is not None else s['objective'] for s in stages)
    return {'Monetary_Lower_Bound_MEUR': bound/1e6,
            'Monetary_Solver_Gap_pct': 100*max(0,objective-bound)/max(1e-9,abs(objective))}
