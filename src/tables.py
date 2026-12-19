"""Publication and reproducibility tables for the three scenarios."""
from __future__ import annotations
import pandas as pd
from .config import (
    BESS_SOLAR_CHARGE_HOURS, BESS_DISCHARGE_HOURS,
    BESS_ENERGY_MWH,
    BESS_CHARGE_TARGET_MW, BESS_DISCHARGE_TARGET_MW,
    PSH_PUMP_HOURS, PSH_DISCHARGE_HOURS, PSH_PUMP_TOTAL_MW, PSH_DISCHARGE_TOTAL_MW,
    PSH_RATED_POWER_MW, PSH_WORKING_ENERGY_MWH,
)
from .scenarios import SCENARIOS


def scenario_capacity_table() -> pd.DataFrame:
    rows = []
    all_units = ("A3", "A4", "A5", "B1", "B2")
    for year, s in SCENARIOS.items():
        active = {u.short_name: u.capacity_mw for u in s.thermal_units}
        row = {
            "Scenario": year,
            "Thermal_Max_Total_MW": s.coal_mw,
            "Wind_MW": s.wind_mw,
            "Solar_PV_MW": s.solar_mw,
            "Hydro_Installed_MW": s.hydro_mw,
            "BESS_MW": s.bess_mw,
            "BESS_MWh": s.bess_mwh,
            "Pumped_Storage_Installed_MW": s.psh_mw,
        }
        for unit in all_units:
            active_unit = next((u for u in s.thermal_units if u.short_name == unit), None)
            row[f"{unit}_Min_MW"] = active_unit.p_min_mw if active_unit else 0.0
            row[f"{unit}_Max_MW"] = active.get(unit, 0.0)
        row["Thermal_Units_In_Service"] = ", ".join(x.short_name for x in s.thermal_units)
        rows.append(row)
    return pd.DataFrame(rows)


def project_portfolio_table() -> pd.DataFrame:
    rows = []
    for year, s in SCENARIOS.items():
        for u in s.thermal_units:
            rows.append({"Scenario": year, "Technology": "thermal", "Project": u.short_name,
                         "Power_MW": u.p_max_mw, "Min_Power_MW": u.p_min_mw,
                         "Max_Power_MW": u.p_max_mw, "Energy_MWh": None, "Map_Site": u.site,
                         "Spatial_Status": "verified", "Connection_Note": "Existing thermal unit."})
        for projects in (s.wind_projects, s.solar_projects, s.hydro_projects, s.bess_projects, s.psh_projects):
            for p in projects:
                rows.append({"Scenario": year, "Technology": p.carrier, "Project": p.name,
                             "Power_MW": p.capacity_mw, "Min_Power_MW": None,
                             "Max_Power_MW": p.capacity_mw, "Energy_MWh": p.energy_mwh,
                             "Map_Site": p.map_site, "Spatial_Status": p.spatial_status,
                             "Connection_Note": p.connection_note})
    return pd.DataFrame(rows)


def operating_policy_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"Asset": "BESS portfolio", "Scenarios": "2030, 2035", "Installed_Power_MW": 170.0,
         "Energy_MWh": BESS_ENERGY_MWH,
         "Charging_Hours": ", ".join(map(str, BESS_SOLAR_CHARGE_HOURS)),
         "Charging_MW": BESS_CHARGE_TARGET_MW,
         "Discharging_Hours": ", ".join(map(str, BESS_DISCHARGE_HOURS)),
         "Discharging_MW": f"{BESS_DISCHARGE_TARGET_MW:g}, {BESS_DISCHARGE_TARGET_MW:g}, energy-capped final hour",
         "Comment": (
             "Fixed, lossless and daily energy-balanced PyPSA schedule. Charging is physically "
             "connected to the PV bus and capped by contemporaneous PV production. With adequate "
             "PV, aggregate discharge is 115, 115 and 110 MW at 19:00-21:00. "
             "No conversion-efficiency losses are represented."
         )},
        {"Asset": "PSHP", "Scenarios": "2035", "Installed_Power_MW": PSH_RATED_POWER_MW,
         "Energy_MWh": PSH_WORKING_ENERGY_MWH,
         "Charging_Hours": ", ".join(map(str, PSH_PUMP_HOURS)),
         "Charging_MW": PSH_PUMP_TOTAL_MW,
         "Discharging_Hours": ", ".join(map(str, PSH_DISCHARGE_HOURS)),
         "Discharging_MW": PSH_DISCHARGE_TOTAL_MW,
         "Comment": "250 MW installed PSHP; 20% rated-power night pumping. Working energy is derived from the daily policy, not claimed reservoir capacity."},
    ])


def load_summary_table(profiles: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for year, p in profiles.items():
        rows.append({"Scenario": year,
                     "Annual_Demand_GWh": float(p["Load_MW"].sum()) / 1000.0,
                     "Peak_Load_MW": float(p["Load_MW"].max()),
                     "Minimum_Load_MW": float(p["Load_MW"].min()),
                     "Average_Load_MW": float(p["Load_MW"].mean())})
    return pd.DataFrame(rows)
