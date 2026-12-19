"""Fail-fast scientific validation of deterministic scenario inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BESS_SOLAR_CHARGE_HOURS, BESS_DISCHARGE_HOURS
from .scenarios import SCENARIOS


class ScenarioValidationError(ValueError):
    """Raised when a scenario assumption would create an invalid model."""


def validate_scenario_profile(year: int, profile: pd.DataFrame) -> None:
    """Validate chronology, capacities and daily storage conservation."""
    scenario = SCENARIOS[year]
    if len(profile) != 8760:
        raise ScenarioValidationError(f"Scenario {year}: expected 8760 snapshots, got {len(profile)}.")
    if not profile.index.is_monotonic_increasing or profile.index.has_duplicates:
        raise ScenarioValidationError(f"Scenario {year}: snapshots must be unique and chronological.")

    numeric = profile.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy()).all():
        raise ScenarioValidationError(f"Scenario {year}: profile contains NaN or infinite values.")
    nonnegative = [c for c in profile.columns if c.endswith("_MW")]
    if bool((profile[nonnegative] < -1e-9).any().any()):
        raise ScenarioValidationError(f"Scenario {year}: negative power value detected.")

    if scenario.solar_mw == 0 and float(profile["Solar_Potential_MW"].abs().max()) > 1e-9:
        raise ScenarioValidationError(f"Scenario {year}: solar generation exists without solar capacity.")
    if bool((profile["BESS_Charge_MW"] > profile["Solar_Potential_MW"] + 1e-9).any()):
        raise ScenarioValidationError(f"Scenario {year}: BESS charging exceeds PV production.")
    if float(profile["BESS_Charge_MW"].max()) > scenario.bess_mw + 1e-9:
        raise ScenarioValidationError(f"Scenario {year}: BESS charging exceeds installed power.")
    if float(profile["BESS_Discharge_MW"].max()) > scenario.bess_mw + 1e-9:
        raise ScenarioValidationError(f"Scenario {year}: BESS discharge exceeds installed power.")

    charge_hours = set(profile.index[profile.BESS_Charge_MW > 1e-9].hour)
    discharge_hours = set(profile.index[profile.BESS_Discharge_MW > 1e-9].hour)
    if not charge_hours.issubset(BESS_SOLAR_CHARGE_HOURS):
        raise ScenarioValidationError(f"Scenario {year}: BESS charge outside scheduled hours.")
    if not discharge_hours.issubset(BESS_DISCHARGE_HOURS):
        raise ScenarioValidationError(f"Scenario {year}: BESS discharge outside scheduled hours.")

    daily = profile[["BESS_Charge_MW", "BESS_Discharge_MW"]].resample("D").sum()
    imbalance = (daily.BESS_Charge_MW - daily.BESS_Discharge_MW).abs()
    if float(imbalance.max()) > 1e-9:
        raise ScenarioValidationError(
            f"Scenario {year}: lossless BESS daily energy imbalance is {imbalance.max():g} MWh."
        )
    if float(daily.BESS_Charge_MW.max()) > scenario.bess_mwh + 1e-9:
        raise ScenarioValidationError(f"Scenario {year}: daily BESS charge exceeds energy capacity.")
