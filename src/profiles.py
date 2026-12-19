"""Create scenario-specific load, renewable, BESS and PSH profiles."""
from __future__ import annotations
import pandas as pd
from .config import (
    LOAD_MULTIPLIERS,
    BESS_SOLAR_CHARGE_HOURS, BESS_DISCHARGE_HOURS,
    BESS_POWER_MW, BESS_ENERGY_MWH,
    BESS_CHARGE_TARGET_MW, BESS_DISCHARGE_TARGET_MW,
    SOLAR_PROFILE_NOISE_FLOOR_PU,
    PSH_PUMP_HOURS, PSH_DISCHARGE_HOURS,
    PSH_PUMP_TOTAL_MW, PSH_DISCHARGE_TOTAL_MW,
)
from .data_io import scenario_index
from .scenarios import SCENARIOS
from .validation import validate_scenario_profile

EXISTING_WIND_CAPACITY_MW = 135.8


def _build_lossless_bess_schedule(
    index: pd.DatetimeIndex,
    solar_potential: pd.Series,
    installed_power_mw: float,
) -> tuple[pd.Series, pd.Series]:
    """Return an energy-balanced daily PV-charge/evening-discharge schedule.

    Charging follows the requested 85 MW target at 11:00-14:00 but is capped
    by contemporaneous PV generation. Discharge follows 115 MW at 19:00-21:00
    and the last active hour is capped so daily discharged energy equals daily
    charged energy. With adequate PV this gives 115, 115 and 110 MW.
    """
    charge = pd.Series(0.0, index=index, dtype=float)
    discharge = pd.Series(0.0, index=index, dtype=float)
    charge_rating = min(BESS_CHARGE_TARGET_MW, BESS_POWER_MW, installed_power_mw)
    discharge_rating = min(BESS_DISCHARGE_TARGET_MW, BESS_POWER_MW, installed_power_mw)

    for _, positions in pd.Series(range(len(index)), index=index).groupby(index.normalize()):
        day_index = index[positions.to_numpy()]
        charge_index = day_index[day_index.hour.isin(BESS_SOLAR_CHARGE_HOURS)]
        if len(charge_index):
            daily_charge = solar_potential.loc[charge_index].clip(lower=0.0, upper=charge_rating)
            # The Store cannot accept more than its 340 MWh usable energy.
            remaining_capacity = BESS_ENERGY_MWH
            for snapshot, value in daily_charge.items():
                accepted = min(float(value), remaining_capacity)
                charge.loc[snapshot] = accepted
                remaining_capacity -= accepted

        remaining_energy = float(charge.loc[day_index].sum())
        for snapshot in day_index[day_index.hour.isin(BESS_DISCHARGE_HOURS)]:
            delivered = min(discharge_rating, remaining_energy)
            discharge.loc[snapshot] = delivered
            remaining_energy -= delivered

    return charge, discharge


def build_scenario_profiles(source: pd.DataFrame, year: int) -> pd.DataFrame:
    s = SCENARIOS[year]
    idx = scenario_index(year)

    base_load = pd.Series(source["Load_2025_MW"].to_numpy(), index=idx, dtype=float)
    wind_source = pd.Series(source["Wind_Source_MW"].to_numpy(), index=idx, dtype=float)
    solar_pu = pd.Series(
        source["Solar_Availability_Source_pu"].to_numpy(), index=idx, dtype=float
    )
    hydro_source = pd.Series(source["Hydro_Source_MW"].to_numpy(), index=idx, dtype=float)
    coal_reference = pd.Series(source["Coal_Historical_MW"].to_numpy(), index=idx, dtype=float)

    load = base_load * LOAD_MULTIPLIERS[year]

    wind_pu = (wind_source / EXISTING_WIND_CAPACITY_MW).clip(0.0, 1.0)
    wind_potential = wind_pu * s.wind_mw

    if float(solar_pu.max()) <= 0:
        raise ValueError("Solar per-unit availability profile has zero maximum.")
    solar_pu = solar_pu.clip(0.0, 1.0)
    solar_pu = solar_pu.where(solar_pu >= SOLAR_PROFILE_NOISE_FLOOR_PU, 0.0)
    # Scenario 2025 has no PV capacity; the supplied profile is used only as
    # the weather basis for the 2030 and 2035 installed portfolios.
    solar_potential = solar_pu * s.solar_mw

    hydro_max = float(hydro_source.max())
    hydro_pu = (hydro_source / hydro_max).clip(0.0, 1.0) if hydro_max > 0 else hydro_source * 0.0

    out = pd.DataFrame({
        "Load_MW": load,
        "Wind_Availability_pu": wind_pu,
        "Wind_Potential_MW": wind_potential,
        "Solar_Availability_pu": solar_pu,
        "Solar_Potential_MW": solar_potential,
        "Hydro_Availability_pu": hydro_pu,
        "Hydro_Potential_MW": hydro_source,
        "Coal_Historical_Reference_MW": coal_reference,
        "BESS_Charge_MW": 0.0,
        "BESS_Discharge_MW": 0.0,
        "PSH_Pump_MW": 0.0,
        "PSH_Discharge_MW": 0.0,
    }, index=idx)

    if s.bess_mw > 0:
        charge, discharge = _build_lossless_bess_schedule(idx, solar_potential, s.bess_mw)
        out["BESS_Charge_MW"] = charge
        out["BESS_Discharge_MW"] = discharge

    if s.psh_mw > 0:
        out.loc[idx.hour.isin(PSH_PUMP_HOURS), "PSH_Pump_MW"] = PSH_PUMP_TOTAL_MW
        out.loc[idx.hour.isin(PSH_DISCHARGE_HOURS), "PSH_Discharge_MW"] = PSH_DISCHARGE_TOTAL_MW

    out.index.name = "snapshot"
    validate_scenario_profile(year, out)
    return out


def select_week(profile: pd.DataFrame, month: int, start_day: int = 1, days: int = 7) -> pd.DataFrame:
    year = int(profile.index[0].year)
    start = pd.Timestamp(year=year, month=month, day=start_day, hour=0)
    end = start + pd.Timedelta(days=days) - pd.Timedelta(hours=1)
    out = profile.loc[start:end].copy()
    if len(out) != 24 * days:
        raise RuntimeError(f"Seasonal-week slice has {len(out)} hours instead of {24 * days}.")
    return out
