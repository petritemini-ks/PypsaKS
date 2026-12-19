"""Pre-solve adequacy diagnostics for each optimized case."""
from __future__ import annotations
import pandas as pd
from .config import IMPORT_CAPACITY_MW
from .scenarios import SCENARIOS

def pre_solve_feasibility(year: int, profile: pd.DataFrame,
                          *, force_thermal_online: bool = False) -> pd.DataFrame:
    s = SCENARIOS[year]
    grid_demand = profile["Load_MW"] + profile["PSH_Pump_MW"]
    storage_discharge = profile["BESS_Discharge_MW"] + profile["PSH_Discharge_MW"]
    solar_export_upper_bound = (
        profile["Solar_Potential_MW"] - profile["BESS_Charge_MW"]
    ).clip(lower=0.0)
    max_supply = (
        s.coal_mw + profile["Wind_Potential_MW"] + solar_export_upper_bound
        + profile["Hydro_Potential_MW"] + storage_discharge + IMPORT_CAPACITY_MW
    )
    margin = max_supply - grid_demand
    minimum_thermal = sum(u.p_min_mw for u in s.thermal_units) if force_thermal_online else 0.0
    minimum_dispatch_margin = grid_demand - minimum_thermal
    solar_charge_margin = profile["Solar_Potential_MW"] - profile["BESS_Charge_MW"]
    return pd.DataFrame({
        "Load_MW": profile["Load_MW"],
        "BESS_Charge_MW": profile["BESS_Charge_MW"],
        "BESS_Discharge_MW": profile["BESS_Discharge_MW"],
        "PSH_Pump_MW": profile["PSH_Pump_MW"],
        "Storage_Discharge_MW": storage_discharge,
        "Solar_Export_Upper_Bound_MW": solar_export_upper_bound,
        "Theoretical_Max_Supply_MW": max_supply,
        "Demand_Including_Fixed_Pumping_MW": grid_demand,
        "Adequacy_Margin_MW": margin,
        "Potential_Shortfall": margin < -1e-6,
        "Forced_Online_Thermal_Minimum_MW": minimum_thermal,
        "Load_Minus_Forced_Thermal_Minimum_MW": minimum_dispatch_margin,
        "Forced_Thermal_Minimum_Infeasible": minimum_dispatch_margin < -1e-6,
        "Solar_Available_For_BESS_MW": profile["Solar_Potential_MW"],
        "Solar_Minus_BESS_Charge_MW": solar_charge_margin,
        "Solar_Charging_Violation": solar_charge_margin < -1e-6,
    }, index=profile.index)
