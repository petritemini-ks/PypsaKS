"""Scenario definitions and project-level capacity portfolios."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ThermalUnit:
    name: str
    p_min_mw: float
    p_max_mw: float
    site: str
    emission_factor_t_per_mwh: float

    @property
    def capacity_mw(self) -> float:
        """Maximum active-power limit used as the PyPSA nominal capacity."""
        return self.p_max_mw

    @property
    def short_name(self) -> str:
        return self.name.replace("Kosova ", "")


@dataclass(frozen=True)
class Project:
    name: str
    carrier: str
    capacity_mw: Optional[float]
    map_site: Optional[str] = None
    longitude: Optional[float] = None
    latitude: Optional[float] = None
    connection_note: str = ""
    spatial_status: str = "verified"
    energy_mwh: Optional[float] = None


@dataclass(frozen=True)
class Scenario:
    year: int
    title: str
    thermal_units: tuple[ThermalUnit, ...]
    wind_projects: tuple[Project, ...]
    solar_projects: tuple[Project, ...]
    hydro_projects: tuple[Project, ...]
    bess_projects: tuple[Project, ...]
    psh_projects: tuple[Project, ...]

    @property
    def coal_mw(self) -> float:
        return sum(x.capacity_mw for x in self.thermal_units)

    @property
    def wind_mw(self) -> float:
        return sum(float(x.capacity_mw or 0.0) for x in self.wind_projects)

    @property
    def solar_mw(self) -> float:
        return sum(float(x.capacity_mw or 0.0) for x in self.solar_projects)

    @property
    def hydro_mw(self) -> float:
        return sum(float(x.capacity_mw or 0.0) for x in self.hydro_projects)

    @property
    def bess_mw(self) -> float:
        return sum(float(x.capacity_mw or 0.0) for x in self.bess_projects)

    @property
    def bess_mwh(self) -> float:
        return sum(float(x.energy_mwh or 0.0) for x in self.bess_projects)

    @property
    def psh_mw(self) -> float:
        return sum(float(x.capacity_mw or 0.0) for x in self.psh_projects)


# Scenario-available maximum capacities reproduce the user-specified lignite
# totals exactly: 825 MW (2025), 715 MW (2030), and 605 MW (2035).
# Minimum stable outputs are explicit study assumptions retained from the
# earlier model version and are applied conditionally through unit commitment.
A3 = ThermalUnit("Kosova A3", 50.0, 110.0, "TC Kosova A", 1.5)
A4 = ThermalUnit("Kosova A4", 50.0, 110.0, "TC Kosova A", 1.5)
A5 = ThermalUnit("Kosova A5", 50.0, 115.0, "TC Kosova A", 1.5)
B1 = ThermalUnit("Kosova B1", 80.0, 230.0, "TC Kosova B", 1.4)
B2 = ThermalUnit("Kosova B2", 80.0, 260.0, "TC Kosova B", 1.4)

KITKA = Project("Kitka Wind Park", "wind", 32.4, map_site="Berivojce",
                connection_note="Existing wind park connected at 110 kV.")
SELAC = Project("Selac Wind Park", "wind", 103.4, map_site="Vushtrri 1",
                connection_note="Existing wind park connected through Vushtrri 1 110 kV.")
ZATRIQ = Project("Zatriq Wind Park", "wind", 70.0, map_site="Rahovec",
                 connection_note="70 MW portfolio via Zatriq 110/33 kV and 8.7 km 110 kV line to Rahovec.")
WIND_2030_PORTFOLIO = Project(
    "Future Wind Portfolio 2030", "wind", 531.2, map_site="Rahovec",
    connection_note=(
        "Scenario-only aggregate represented at the established Rahovec wind corridor; "
        "this is a study proxy, not a confirmed project connection."
    ),
    spatial_status="scenario_proxy",
)
WIND_2035_EXPANSION = Project(
    "Additional Wind Portfolio 2035", "wind", 463.0, map_site="Berivojce",
    connection_note=(
        "Scenario-only aggregate represented at the established Berivojce wind corridor; "
        "this is a study proxy, not a confirmed project connection."
    ),
    spatial_status="scenario_proxy",
)

KRAMOVIK = Project(
    "Kramovik Solar", "solar", 100.0, map_site="Gjakova 1",
    connection_note=(
        "100 MW AC on the Klina-Gjakova 1 110 kV corridor; Gjakova 1 is the "
        "nearest corridor-endpoint coordinate used for the scenario map."
    ),
    spatial_status="corridor_endpoint_proxy",
)
SEGE = Project("SEGE Solar", "solar", 136.0, map_site="Gjakova 1",
               connection_note="136 MW AC (150 MWp DC); 110 kV connection to Gjakova 1.")
SOLARISS = Project(
    "Solariss Kosuriq", "solar", 99.0, map_site="Klina",
    connection_note=(
        "Klina is the nearest listed substation to the project coordinate; "
        "the final KOSTT connection is not confirmed."
    ),
    spatial_status="nearest_substation_proxy",
)
SOLAR4KOSOVO = Project("Solar4Kosovo", "solar", 100.0, map_site="TC Kosova A",
                       connection_note="100 MW project represented at Kosova A 110 kV area.")
AKG_CLUSTER = Project("AKG Solar Cluster", "solar", 188.0, map_site="Peja 3",
                      connection_note="Tuçep + Kërrninë 1 + Kërrninë 2 + Veriq portfolio at Peja 3.")
TRESTENIK = Project(
    "Trestenik Solar", "solar", 84.0, map_site="Peja 1",
    connection_note=(
        "Peja 1 is the nearest listed substation to the project coordinate; "
        "the final KOSTT connection is not confirmed."
    ),
    spatial_status="nearest_substation_proxy",
)
SOLAR_2030_PORTFOLIO = Project(
    "Additional Distributed/Future PV 2030", "solar", 275.0, map_site="Peja 3",
    connection_note=(
        "User-defined 710 MW 2030 PV target: additional 275 MW aggregate at Peja 3 "
        "is a scenario mapping proxy, not a confirmed project or grid-connection study."
    ),
    spatial_status="scenario_proxy",
)
SOLAR_2035_PORTFOLIO = Project(
    "Additional Distributed/Future PV 2035", "solar", 218.0, map_site="Peja 3",
    connection_note=(
        "Scenario-only PV aggregate represented at Peja 3; this is a study "
        "proxy, not a confirmed project connection."
    ),
    spatial_status="scenario_proxy",
)
# Existing hydro shown on the geographic maps. The first two entries represent
# all 68.17 MW connected to the transmission system in KOSTT Table 4-2; the
# distribution-connected aggregate is reported in the map summary because its
# individual connection points are not available in the source package.
UJMANI = Project("HPP Ujmani", "hydro", 35.0, map_site="HC Ujmani",
                 connection_note="2 x 17.5 MW, connected to the 110 kV transmission system.")
KELKOS_CASCADE = Project("Kelkos/Lumbardhi Hydro Cascade", "hydro", 33.17,
                         map_site="Decani",
                         connection_note="Map aggregate for Lumbardhi 1, Lumbardhi 2, Belaja and Decani HPPs.",
                         spatial_status="connection_area")
DISTRIBUTED_HYDRO = Project(
    "Distribution-connected Hydro", "hydro", 67.73, map_site="Decani",
    connection_note=(
        "KOSTT Table 4-4 distribution aggregate represented at Decani as a "
        "study proxy; individual plants remain geographically distributed."
    ),
    spatial_status="aggregate_proxy",
)

BESS1 = Project("BESS-1", "bess", 45.0, map_site="Ferizaj 2", energy_mwh=90.0,
                connection_note="45 MW / 90 MWh at Ferizaj 2 110 kV.")
BESS23 = Project("BESS-2&3", "bess", 125.0, map_site="Peja 3", energy_mwh=250.0,
                 connection_note="2 x 62.5 MW / 250 MWh aggregate at Peja 3 110 kV.")
PSHP = Project("PSHP", "psh", 250.0, map_site="Prizreni 2",
               connection_note="250 MW pumped-storage hydropower represented at Prizreni 2 / Nashec.")

SCENARIOS = {
    2025: Scenario(
        2025, "Scenario 2025 - Existing-state benchmark",
        (A3, A4, A5, B1, B2),
        (KITKA, SELAC),
        (),
        (UJMANI, KELKOS_CASCADE, DISTRIBUTED_HYDRO), (), (),
    ),
    2030: Scenario(
        2030, "Scenario 2030 - Renewable expansion and BESS",
        (A4, A5, B1, B2),
        (KITKA, SELAC, ZATRIQ, WIND_2030_PORTFOLIO),
        (KRAMOVIK, SEGE, SOLARISS, SOLAR4KOSOVO, SOLAR_2030_PORTFOLIO),
        (UJMANI, KELKOS_CASCADE, DISTRIBUTED_HYDRO),
        (BESS1, BESS23), (),
    ),
    2035: Scenario(
        2035, "Scenario 2035 - High-RES and enhanced flexibility",
        (A5, B1, B2),
        (KITKA, SELAC, ZATRIQ, WIND_2030_PORTFOLIO, WIND_2035_EXPANSION),
        (KRAMOVIK, SEGE, SOLARISS, SOLAR4KOSOVO, SOLAR_2030_PORTFOLIO, AKG_CLUSTER, TRESTENIK, SOLAR_2035_PORTFOLIO),
        (UJMANI, KELKOS_CASCADE, DISTRIBUTED_HYDRO),
        (BESS1, BESS23), (PSHP,),
    ),
}
