"""Build one optimized copper-plate PyPSA network for each scenario and period."""
from __future__ import annotations
import logging
import pandas as pd
from .config import (
    WIND_MARGINAL_COST, SOLAR_MARGINAL_COST, HYDRO_MARGINAL_COST,
    LIGNITE_MARGINAL_COST, THERMAL_CO2_TIE_BREAK_EUR_PER_TCO2,
    IMPORT_MARGINAL_COST, IMPORT_CAPACITY_MW,
    BESS_CYCLING_COST_EUR_PER_MWH,
    PSH_RATED_POWER_MW, PSH_PUMP_TOTAL_MW, PSH_WORKING_ENERGY_MWH,
)
from .scenarios import SCENARIOS

logger = logging.getLogger("PyPSA-Kosovo")
try:
    import pypsa
except ImportError:
    pypsa = None


def require_pypsa() -> None:
    if pypsa is None:
        raise ImportError(
            "PyPSA is required for optimization. Activate pypsa_env39 and install requirements.txt."
        )


def build_network(year: int, profile: pd.DataFrame, *, unit_commitment: bool = True,
                  force_thermal_online: bool = False):
    require_pypsa()
    s = SCENARIOS[year]
    n = pypsa.Network()
    n.name = f"PyPSA-Kosovo Scenario {year}"
    n.set_snapshots(profile.index)

    for carrier in ("AC", "lignite", "wind", "solar", "hydro", "battery", "psh", "import"):
        if carrier not in n.carriers.index:
            n.add("Carrier", carrier)

    n.add("Bus", "Kosovo", carrier="AC", v_nom=110.0)
    n.add("Load", "Kosovo Load", bus="Kosovo", p_set=profile["Load_MW"])

    # Thermal units are explicit generators so A3/A4/A5/B1/B2 remain visible
    # independently in dispatch results and publication figures.
    for u in s.thermal_units:
        kwargs = dict(
            bus="Kosovo", carrier="lignite", p_nom=float(u.p_max_mw),
            p_min_pu=float(u.p_min_mw / u.p_max_mw), p_max_pu=1.0,
            marginal_cost=LIGNITE_MARGINAL_COST + u.emission_factor_t_per_mwh * THERMAL_CO2_TIE_BREAK_EUR_PER_TCO2,
        )
        if force_thermal_online:
            kwargs.update(committable=False)
        elif unit_commitment:
            kwargs.update(committable=True)
        else:
            kwargs.update(committable=False)
        n.add("Generator", u.name, **kwargs)
        n.generators.loc[u.name, "emission_factor_t_per_mwh"] = u.emission_factor_t_per_mwh
        n.generators.loc[u.name, "physical_site"] = u.site

    for p in s.wind_projects:
        n.add("Generator", p.name, bus="Kosovo", carrier="wind",
              p_nom=float(p.capacity_mw), p_max_pu=profile["Wind_Availability_pu"],
              marginal_cost=WIND_MARGINAL_COST)

    # A dedicated solar collection bus makes the source of BESS charging
    # explicit: PV can either export to the Kosovo grid or charge the BESS.
    solar_bus = None
    if s.solar_mw > 0:
        solar_bus = "Solar Collection"
        n.add("Bus", solar_bus, carrier="solar")
        for p in s.solar_projects:
            n.add("Generator", p.name, bus=solar_bus, carrier="solar",
                  p_nom=float(p.capacity_mw), p_max_pu=profile["Solar_Availability_pu"],
                  marginal_cost=SOLAR_MARGINAL_COST)
        n.add("Link", "Solar Export", bus0=solar_bus, bus1="Kosovo",
              carrier="solar", p_nom=float(s.solar_mw), efficiency=1.0)

    hydro_nom = float(profile["Hydro_Potential_MW"].max())
    n.add("Generator", "Hydro Aggregate", bus="Kosovo", carrier="hydro",
          p_nom=hydro_nom, p_max_pu=profile["Hydro_Potential_MW"] / hydro_nom if hydro_nom > 0 else 0.0,
          marginal_cost=HYDRO_MARGINAL_COST)

    # BESS charge/discharge is a prescribed, lossless and daily energy-balanced
    # schedule. The charging link originates at the solar collection bus, so
    # the scheduled charging energy is physically supplied only by PV.
    if s.bess_mw > 0:
        if solar_bus is None:
            raise ValueError(f"Scenario {year} has BESS capacity but no solar generation bus.")
        for p in s.bess_projects:
            e_bus = f"{p.name} Energy Bus"
            n.add("Bus", e_bus, carrier="battery")
            n.add("Store", f"{p.name} Store", bus=e_bus, carrier="battery",
                  e_nom=float(p.energy_mwh), e_initial=0.0, e_cyclic=True)

            charge_pu = profile["BESS_Charge_MW"] / s.bess_mw
            discharge_pu = profile["BESS_Discharge_MW"] / s.bess_mw

            n.add("Link", f"{p.name} Charge", bus0=solar_bus, bus1=e_bus,
                  carrier="battery", p_nom=float(p.capacity_mw),
                  p_min_pu=charge_pu, p_max_pu=charge_pu)
            n.add("Link", f"{p.name} Discharge", bus0=e_bus, bus1="Kosovo",
                  carrier="battery", p_nom=float(p.capacity_mw),
                  p_min_pu=discharge_pu, p_max_pu=discharge_pu,
                  marginal_cost=BESS_CYCLING_COST_EUR_PER_MWH)

    # PSHP in Scenario 2035: 250 MW installed; 50 MW pumping for six
    # night hours; 100 MW generation during 19:00, 20:00, 21:00.
    if s.psh_mw > 0:
        e_bus = "PSHP Water Energy Bus"
        n.add("Bus", e_bus, carrier="psh")
        n.add("Store", "PSHP Store", bus=e_bus, carrier="psh",
              e_nom=PSH_WORKING_ENERGY_MWH, e_initial=0.0, e_cyclic=False)

        pump_pu = profile["PSH_Pump_MW"] / PSH_PUMP_TOTAL_MW
        discharge_pu = profile["PSH_Discharge_MW"] / PSH_RATED_POWER_MW
        n.add("Link", "PSHP Pump", bus0="Kosovo", bus1=e_bus,
              carrier="psh", p_nom=PSH_PUMP_TOTAL_MW,
              p_min_pu=pump_pu, p_max_pu=pump_pu)
        n.add("Link", "PSHP Turbine", bus0=e_bus, bus1="Kosovo",
              carrier="psh", p_nom=PSH_RATED_POWER_MW,
              p_min_pu=discharge_pu, p_max_pu=discharge_pu)

    n.add("Generator", "Import", bus="Kosovo", carrier="import",
          p_nom=IMPORT_CAPACITY_MW, marginal_cost=IMPORT_MARGINAL_COST)

    # +6% demand reveals two physically unavoidable deficit hours in 2035.
    # Expose only this adequacy gap; do not add fictitious plant/import capacity.
    maximum_supply = (s.coal_mw + profile.Wind_Potential_MW + profile.Hydro_Potential_MW
                      + profile.Solar_Potential_MW - profile.BESS_Charge_MW
                      + profile.BESS_Discharge_MW + profile.PSH_Discharge_MW
                      + IMPORT_CAPACITY_MW - profile.PSH_Pump_MW)
    deficit = (profile.Load_MW - maximum_supply).clip(lower=0.0)
    if deficit.max() > 1e-7:
        n.add("Carrier", "unserved_demand")
        n.add("Generator", "Unserved Demand", bus="Kosovo", carrier="unserved_demand",
              p_nom=float(deficit.max()), p_max_pu=deficit/deficit.max(), marginal_cost=10000.0)
        logger.warning("Scenario %s: theoretical adequacy gap %.6f MWh in %s hours. "
                       "Explicit unserved-demand slack uses a 10000 EUR/MWh study penalty.",
                       year, deficit.sum(), (deficit > 1e-7).sum())

    n.meta = {
        "scenario_year": year,
        "unit_commitment": bool(unit_commitment),
        "force_thermal_online": bool(force_thermal_online),
        "model_boundary": "Single-node/copper-plate economic dispatch; geographic transmission is used for scenario maps.",
        "solar_2025": "No Solar PV capacity or generation is represented in Scenario 2025.",
        "thermal_limits": "; ".join(
            f"{u.short_name}={u.p_min_mw:g}-{u.p_max_mw:g} MW" for u in s.thermal_units
        ),
        "bess_policy": (
            "2030/2035 fixed PV-only charge target 85 MW at 11-14 and discharge target "
            "115 MW at 19-21, with the final hour energy-capped; 170 MW / 340 MWh; lossless."
        ),
        "psh_policy": "2035 fixed policy: 50 MW pump at 00-05; 100 MW generate at 19-21; installed rating 250 MW.",
    }
    return n
