"""Extract dispatch, storage and KPI results from solved PyPSA networks."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .scenarios import SCENARIOS
from .numerics import MIP_FEASIBILITY_TOLERANCE

def _generator_sum(network, carrier: str) -> pd.Series:
    names = network.generators.index[network.generators.carrier == carrier]
    if len(names) == 0:
        return pd.Series(0.0, index=network.snapshots)
    return network.generators_t.p[names].sum(axis=1)

def _link_grid_injection(network, names: list[str]) -> pd.Series:
    if not names:
        return pd.Series(0.0, index=network.snapshots)
    # p1 is negative when the link injects into bus1; negate for delivered MW.
    return -network.links_t.p1[names].sum(axis=1)

def extract_dispatch(network, year: int, profile: pd.DataFrame) -> pd.DataFrame:
    idx = network.snapshots
    out = pd.DataFrame(index=idx)
    out["Load_MW"] = profile.loc[idx, "Load_MW"]

    status_table = getattr(network.generators_t, "status", pd.DataFrame(index=idx))
    for unit in ("Kosova A3", "Kosova A4", "Kosova A5", "Kosova B1", "Kosova B2"):
        out[unit.replace(" ", "_") + "_MW"] = (
            network.generators_t.p[unit] if unit in network.generators.index else 0.0
        )
        status_col = unit.replace(" ", "_") + "_Status"
        if unit in network.generators.index:
            if network.meta.get("sampled_thermal_availability") and network.meta.get("force_thermal_online"):
                out[status_col] = network.generators_t.p_max_pu[unit]
            else:
                out[status_col] = status_table[unit] if unit in status_table.columns else 1.0
        else:
            out[status_col] = 0.0

    out["Lignite_MW"] = _generator_sum(network, "lignite")
    out["Wind_MW"] = _generator_sum(network, "wind")
    out["Solar_MW"] = _generator_sum(network, "solar")
    out["Hydro_MW"] = _generator_sum(network, "hydro")
    out["Import_MW"] = _generator_sum(network, "import")
    out["Unserved_Demand_MW"] = _generator_sum(network, "unserved_demand")
    out["Served_Load_MW"] = out.Load_MW - out.Unserved_Demand_MW

    bess_charge_names = [n for n in network.links.index if n.endswith(" Charge") and "BESS" in n]
    bess_discharge_names = [n for n in network.links.index if n.endswith(" Discharge") and "BESS" in n]
    out["BESS_Charge_MW"] = network.links_t.p0[bess_charge_names].sum(axis=1) if bess_charge_names else 0.0
    out["BESS_Discharge_MW"] = _link_grid_injection(network, bess_discharge_names)
    solar_charges=[name for name in bess_charge_names if network.links.loc[name,"bus0"]=="Solar Collection"]
    out["BESS_Charge_From_Solar_MW"]=network.links_t.p0[solar_charges].sum(axis=1) if solar_charges else 0.
    out["BESS_Charge_Schedule_Error_MW"] = (
        out["BESS_Charge_MW"] - profile.loc[idx, "BESS_Charge_MW"]
    )
    out["BESS_Discharge_Schedule_Error_MW"] = (
        out["BESS_Discharge_MW"] - profile.loc[idx, "BESS_Discharge_MW"]
    )

    if "PSHP Pump" in network.links.index:
        out["PSH_Pump_MW"] = network.links_t.p0["PSHP Pump"]
    else:
        out["PSH_Pump_MW"] = 0.0
    if "PSHP Turbine" in network.links.index:
        out["PSH_Discharge_MW"] = -network.links_t.p1["PSHP Turbine"]
    else:
        out["PSH_Discharge_MW"] = 0.0

    out["Wind_Potential_MW"] = profile.loc[idx, "Wind_Potential_MW"]
    out["Solar_Potential_MW"] = profile.loc[idx, "Solar_Potential_MW"]
    out["Wind_Curtailment_MW"] = (out["Wind_Potential_MW"] - out["Wind_MW"]).clip(lower=0.0)
    out["Solar_Curtailment_MW"] = (out["Solar_Potential_MW"] - out["Solar_MW"]).clip(lower=0.0)
    # The dedicated solar collection bus enforces this relationship physically;
    # retain an explicit numerical audit column for reproducibility.
    out["BESS_Solar_Source_Violation_MW"] = (
        out["BESS_Charge_From_Solar_MW"] - out["Solar_MW"]
    ).clip(lower=0.0)

    out["Net_Supply_MW"] = (
        out["Lignite_MW"] + out["Wind_MW"] + out["Solar_MW"] + out["Hydro_MW"] + out["Import_MW"]
        + out["BESS_Discharge_MW"] + out["PSH_Discharge_MW"]
        - out["BESS_Charge_MW"] - out["PSH_Pump_MW"]
    )
    out["Balance_Error_MW"] = out["Net_Supply_MW"] - out["Served_Load_MW"]

    co2 = pd.Series(0.0, index=idx)
    for u in SCENARIOS[year].thermal_units:
        col = u.name.replace(" ", "_") + "_MW"
        co2 = co2 + out[col] * u.emission_factor_t_per_mwh
    out["CO2_t"] = co2
    out.index.name = "snapshot"
    return out


def thermal_limit_compliance(
    year: int,
    dispatch: pd.DataFrame,
    *,
    required_online_hours: int | None = None,
    serialized_decimal_places: int | None = None,
) -> pd.DataFrame:
    """Audit raw commitment constraints before classifying online/offline hours.

    A binary status may differ from its integer by the solver's integrality
    tolerance. Comparing power to a rounded status with a fixed 10 W tolerance
    incorrectly rejected e.g. 50 MW * 0.999999136. Preserve raw dispatch and
    check integrality, actual conditional bounds and rounded-limit envelopes.
    """
    rows = []
    for unit in SCENARIOS[year].thermal_units:
        base = unit.name.replace(" ", "_")
        power = dispatch[f"{base}_MW"]
        raw_status = dispatch[f"{base}_Status"]
        if not np.isfinite(power).all() or not np.isfinite(raw_status).all():
            raise ValueError(f'Non-finite thermal power or commitment: {unit.name}')
        tol = MIP_FEASIBILITY_TOLERANCE
        # Saved CSVs round both MW and dimensionless status. Propagate only
        # that known quantization error when rechecking saved results.
        quantization = 0. if serialized_decimal_places is None else .5 * 10.**(-serialized_decimal_places)
        status_tol = tol + quantization + 1e-12
        lower_row_tol = tol + quantization * (1 + unit.p_min_mw) + 1e-10
        upper_row_tol = tol + quantization * (1 + unit.p_max_mw) + 1e-10
        # MW row feasibility plus the power change permitted by integer precision.
        lower_allowance = lower_row_tol + unit.p_min_mw * status_tol
        upper_allowance = upper_row_tol + unit.p_max_mw * status_tol
        integer_error = (raw_status - raw_status.round()).abs()
        invalid_status = (integer_error > status_tol) | (raw_status < -status_tol) | (raw_status > 1 + status_tol)
        lower_residual = (unit.p_min_mw * raw_status - power).clip(lower=0.)
        upper_residual = (power - unit.p_max_mw * raw_status).clip(lower=0.)
        conditional_violation = (lower_residual > lower_row_tol) | (upper_residual > upper_row_tol)
        status = raw_status > 0.5
        online_power = power.loc[status]
        below = status & (power < unit.p_min_mw - lower_allowance)
        above = power > unit.p_max_mw + upper_allowance
        rows.append({
            "Unit": unit.short_name,
            "Minimum_Limit_MW": unit.p_min_mw,
            "Maximum_Limit_MW": unit.p_max_mw,
            "Online_Hours": int(status.sum()),
            "Offline_Hours": int((~status).sum()),
            "Minimum_Observed_Online_MW": float(online_power.min()) if len(online_power) else np.nan,
            "Maximum_Observed_MW": float(power.max()),
            "Below_Minimum_Violation_Hours": int(below.sum()),
            "Maximum_Below_Minimum_MW": float(max(0, (unit.p_min_mw-online_power).max())) if len(online_power) else 0.,
            "Maximum_Above_Maximum_MW": float(max(0, (power-unit.p_max_mw).max())),
            "Above_Maximum_Violation_Hours": int(above.sum()),
            "Status_Integrality_Tolerance": tol,
            "Power_Row_Tolerance_MW": tol,
            "CSV_Quantization_Allowance": quantization,
            "Conditional_Lower_Tolerance_MW": lower_row_tol,
            "Conditional_Upper_Tolerance_MW": upper_row_tol,
            "Minimum_Rounding_Allowance_MW": lower_allowance,
            "Maximum_Rounding_Allowance_MW": upper_allowance,
            "Maximum_Status_Integrality_Error": float(integer_error.max()),
            "Status_Violation_Hours": int(invalid_status.sum()),
            "Maximum_Conditional_Lower_Residual_MW": float(lower_residual.max()),
            "Maximum_Conditional_Upper_Residual_MW": float(upper_residual.max()),
            "Conditional_Limit_Violation_Hours": int(conditional_violation.sum()),
            "Compliant": not bool(below.any() or above.any() or
                                  invalid_status.any() or conditional_violation.any()),
        })
    result = pd.DataFrame(rows)
    if required_online_hours is not None:
        result["Required_Online_Hours"] = int(required_online_hours)
        result["Full_Period_Online"] = (
            result["Online_Hours"] == result["Required_Online_Hours"]
        )
    return result

def extract_storage_soc(network) -> pd.DataFrame:
    out = pd.DataFrame(index=network.snapshots)
    if not network.stores.empty:
        for name in network.stores.index:
            if name in network.stores_t.e.columns:
                out[name + "_MWh"] = network.stores_t.e[name]
    out.index.name = "snapshot"
    return out

def build_kpi_row(year: int, dispatch: pd.DataFrame, objective=None) -> dict:
    demand = float(dispatch["Load_MW"].sum())
    renewable = float((dispatch["Wind_MW"] + dispatch["Solar_MW"] + dispatch["Hydro_MW"]).sum())
    bess_charge = float(dispatch["BESS_Charge_MW"].sum())
    bess_discharge = float(dispatch["BESS_Discharge_MW"].sum())
    return {
        "Scenario": year,
        "Demand_GWh": demand / 1000.0,
        "Unserved_Energy_MWh": float(dispatch.get("Unserved_Demand_MW", pd.Series([0.])).sum()),
        "Peak_Load_MW": float(dispatch["Load_MW"].max()),
        "Lignite_GWh": float(dispatch["Lignite_MW"].sum()) / 1000.0,
        "Wind_GWh": float(dispatch["Wind_MW"].sum()) / 1000.0,
        "Solar_GWh": float(dispatch["Solar_MW"].sum()) / 1000.0,
        "Hydro_GWh": float(dispatch["Hydro_MW"].sum()) / 1000.0,
        "Import_GWh": float(dispatch["Import_MW"].sum()) / 1000.0,
        "BESS_Charge_GWh": bess_charge / 1000.0,
        "BESS_Discharge_GWh": bess_discharge / 1000.0,
        "BESS_Conversion_Losses_GWh": (bess_charge - bess_discharge) / 1000.0,
        "BESS_Output_Input_Ratio": bess_discharge / bess_charge if bess_charge > 0 else np.nan,
        "Max_BESS_Solar_Source_Violation_MW": float(
            dispatch["BESS_Solar_Source_Violation_MW"].max()
        ),
        "Max_Abs_BESS_Charge_Schedule_Error_MW": float(
            dispatch["BESS_Charge_Schedule_Error_MW"].abs().max()
        ),
        "Max_Abs_BESS_Discharge_Schedule_Error_MW": float(
            dispatch["BESS_Discharge_Schedule_Error_MW"].abs().max()
        ),
        "PSH_Pump_GWh": float(dispatch["PSH_Pump_MW"].sum()) / 1000.0,
        "PSH_Discharge_GWh": float(dispatch["PSH_Discharge_MW"].sum()) / 1000.0,
        "Wind_Curtailment_GWh": float(dispatch["Wind_Curtailment_MW"].sum()) / 1000.0,
        "Solar_Curtailment_GWh": float(dispatch["Solar_Curtailment_MW"].sum()) / 1000.0,
        "Renewable_Generation_GWh": renewable / 1000.0,
        "Renewable_Share_of_Demand": renewable / demand if demand > 0 else np.nan,
        "Import_Share_of_Demand": float(dispatch["Import_MW"].sum()) / demand if demand > 0 else np.nan,
        "CO2_Mt": float(dispatch["CO2_t"].sum()) / 1_000_000.0,
        "Max_Abs_Balance_Error_MW": float(dispatch["Balance_Error_MW"].abs().max()),
        "Objective_EUR": float(objective) if objective is not None else np.nan,
    }
