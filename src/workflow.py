"""End-to-end PyPSA-Kosovo workflow with separate scenario output folders."""
from __future__ import annotations
from dataclasses import dataclass
import logging
import shutil
import pandas as pd
from .config import (
    OUTPUT_DIR, COMPARISON_DIR, REPRODUCIBILITY_DIR,
    GRAPHICAL_ABSTRACT_DIR, RUN_ANNUAL_OPTIMIZATION, RUN_SEASONAL_WEEKS,
    scenario_dir, scenario_figure_dir, scenario_period_dir,
    comparison_figure_dir, comparison_table_dir,
)
from .data_io import read_all
from .profiles import build_scenario_profiles, select_week
from .scenarios import SCENARIOS
from .tables import scenario_capacity_table, project_portfolio_table, operating_policy_table, load_summary_table
from .plotting import (
    plot_input_figures, plot_dispatch_week, plot_annual_energy_kpis,
    plot_monthly_generation, plot_storage_soc, plot_thermal_dispatch_limits,
)
from .spatial_map import plot_all_maps, plot_annual_dispatch_map
from .network_builder import build_network, require_pypsa
from .diagnostics import pre_solve_feasibility
from .optimization import optimize_network
from .results import (
    extract_dispatch, extract_storage_soc, build_kpi_row, thermal_limit_compliance,
)

logger = logging.getLogger("PyPSA-Kosovo")


@dataclass(frozen=True)
class StudyOptions:
    """Immutable run controls supplied by the CLI or programmatic caller."""

    run_annual: bool = RUN_ANNUAL_OPTIMIZATION
    run_seasonal_weeks: bool = RUN_SEASONAL_WEEKS
    log_level: str = "INFO"


def _logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level.upper()),
                        format="%(asctime)s | %(levelname)-8s | %(message)s",
                        datefmt="%H:%M:%S", force=True)


def _dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for year in SCENARIOS:
        scenario_figure_dir(year).mkdir(parents=True, exist_ok=True)
        for period in ("annual", "winter_week", "summer_week"):
            scenario_period_dir(year, period).mkdir(parents=True, exist_ok=True)
    comparison_figure_dir().mkdir(parents=True, exist_ok=True)
    comparison_table_dir().mkdir(parents=True, exist_ok=True)
    REPRODUCIBILITY_DIR.mkdir(parents=True, exist_ok=True)


def _save_reproducibility(profiles) -> None:
    scenario_capacity_table().to_csv(REPRODUCIBILITY_DIR / "scenario_capacity_summary.csv", index=False)
    project_portfolio_table().to_csv(REPRODUCIBILITY_DIR / "scenario_project_portfolio.csv", index=False)
    operating_policy_table().to_csv(REPRODUCIBILITY_DIR / "storage_operating_policy.csv", index=False)
    load_summary_table(profiles).to_csv(REPRODUCIBILITY_DIR / "scenario_load_summary.csv", index=False)
    for year, profile in profiles.items():
        profile.to_csv(REPRODUCIBILITY_DIR / f"hourly_input_profiles_{year}.csv")

    provenance = OUTPUT_DIR.parent / "data" / "provenance.csv"
    if provenance.exists():
        shutil.copy2(provenance, REPRODUCIBILITY_DIR / "provenance.csv")


def _save_graphical_abstract_assets() -> None:
    """Collect the requested 2035 map and winter-week panel in one folder."""
    GRAPHICAL_ABSTRACT_DIR.mkdir(parents=True, exist_ok=True)
    assets = {
        scenario_figure_dir(2035) / "01_transmission_map.png":
            GRAPHICAL_ABSTRACT_DIR / "01_Scenario_2035_PyPSA_Kosovo_map.png",
        scenario_figure_dir(2035) / "04_renewable_winter.png":
            GRAPHICAL_ABSTRACT_DIR / "02_Scenario_2035_winter_week.png",
    }
    for source, destination in assets.items():
        if not source.exists():
            raise FileNotFoundError(f"Graphical-abstract source was not generated: {source}")
        shutil.copy2(source, destination)


def _solve_annual(year: int, profile: pd.DataFrame):
    out = scenario_period_dir(year, "annual")
    diag = pre_solve_feasibility(year, profile)
    diag.to_csv(out / "pre_solve_feasibility.csv")
    if bool(diag["Potential_Shortfall"].any()):
        logger.warning("Scenario %s has theoretical pre-solve shortfall hours.", year)

    # Unit commitment is required so a thermal unit may be off during low-load
    # hours while respecting its minimum and maximum output whenever online.
    n = build_network(year, profile, unit_commitment=True)
    optimize_network(n, label=f"Scenario {year} annual 8760 h")
    dispatch = extract_dispatch(n, year, profile)
    soc = extract_storage_soc(n)
    dispatch.to_csv(out / "annual_dispatch.csv")
    soc.to_csv(out / "annual_storage_soc.csv")
    compliance = thermal_limit_compliance(year, dispatch)
    compliance.to_csv(out / "thermal_limit_compliance.csv", index=False)
    if not bool(compliance["Compliant"].all()):
        raise RuntimeError(f"Scenario {year} annual: thermal operating-limit violation detected.")
    n.export_to_netcdf(out / f"PyPSA_Kosovo_Scenario_{year}_annual.nc")

    plot_monthly_generation(year, dispatch)
    plot_annual_dispatch_map(year, n)
    plot_storage_soc(year, soc, "annual", scenario_figure_dir(year) / "03_annual_storage_soc.png")
    return dispatch, soc, n


def _solve_week(year: int, profile: pd.DataFrame, season: str, month: int) -> None:
    period_name = f"{season}_week"
    out = scenario_period_dir(year, period_name)
    week = select_week(profile, month=month, start_day=1, days=7)
    force_thermal_online = season.lower() == "summer"
    diag = pre_solve_feasibility(year, week, force_thermal_online=force_thermal_online)
    diag.to_csv(out / "pre_solve_feasibility.csv")
    if bool(diag["Forced_Thermal_Minimum_Infeasible"].any()):
        raise RuntimeError(
            f"Scenario {year} {season}: forced thermal minimum exceeds load in at least one hour."
        )

    n = build_network(
        year, week, unit_commitment=not force_thermal_online,
        force_thermal_online=force_thermal_online,
    )
    optimize_network(n, label=f"Scenario {year} {season} week")
    dispatch = extract_dispatch(n, year, week)
    soc = extract_storage_soc(n)
    dispatch.to_csv(out / "dispatch.csv")
    soc.to_csv(out / "storage_soc.csv")
    compliance = thermal_limit_compliance(
        year,
        dispatch,
        required_online_hours=len(dispatch) if force_thermal_online else None,
    )
    compliance.to_csv(out / "thermal_limit_compliance.csv", index=False)
    if not bool(compliance["Compliant"].all()):
        raise RuntimeError(f"Scenario {year} {season}: thermal operating-limit violation detected.")
    if force_thermal_online and not bool(compliance["Full_Period_Online"].all()):
        incomplete = compliance.loc[
            ~compliance["Full_Period_Online"], ["Unit", "Online_Hours"]
        ].to_dict("records")
        raise RuntimeError(
            f"Scenario {year} {season}: every in-service thermal unit must be "
            f"online for all {len(dispatch)} hours; observed {incomplete}."
        )
    n.export_to_netcdf(out / f"PyPSA_Kosovo_Scenario_{year}_{period_name}.nc")

    plot_dispatch_week(year, dispatch, season, out / "01_dispatch_stack.png")
    plot_storage_soc(year, soc, f"{season} week", out / "02_storage_soc.png")
    plot_thermal_dispatch_limits(year, dispatch, season, out / "03_thermal_operating_limits.png")


class KosovoScenarioStudy:
    """Application service coordinating preparation, solving and reporting."""

    def __init__(self, options: StudyOptions | None = None) -> None:
        self.options = options or StudyOptions()

    def prepare(self) -> dict[int, pd.DataFrame]:
        """Validate source data and create all deterministic study inputs."""
        _dirs()
        source = read_all()
        profiles = {year: build_scenario_profiles(source, year) for year in SCENARIOS}
        _save_reproducibility(profiles)
        logger.info("Creating comparison figures...")
        plot_input_figures(profiles)
        logger.info("Creating PyPSA-style scenario transmission maps...")
        plot_all_maps()
        _save_graphical_abstract_assets()
        return profiles

    def solve(self, profiles: dict[int, pd.DataFrame]) -> None:
        """Solve enabled horizons and write dispatch, networks and KPIs."""
        if not self.options.run_annual and not self.options.run_seasonal_weeks:
            logger.warning(
                "Optimization disabled; profiles, maps and reproducibility outputs were generated."
            )
            return

        require_pypsa()
        kpi_rows = []
        for year, profile in profiles.items():
            print(f"\n{'-' * 82}\nSCENARIO {year}\n{'-' * 82}")
            if self.options.run_annual:
                dispatch, _, network = _solve_annual(year, profile)
                kpi_rows.append(build_kpi_row(
                    year, dispatch, objective=getattr(network, "objective", None)
                ))
            if self.options.run_seasonal_weeks:
                _solve_week(year, profile, "winter", month=1)
                _solve_week(year, profile, "summer", month=7)

        if kpi_rows:
            kpis = pd.DataFrame(kpi_rows)
            kpis.to_csv(comparison_table_dir() / "annual_optimization_kpis.csv", index=False)
            plot_annual_energy_kpis(kpis)

    def run(self) -> None:
        _logging(self.options.log_level)
        print("=" * 82)
        print("PYPSA-KOSOVO — SCENARIOS 2025 / 2030 / 2035")
        print("=" * 82)
        profiles = self.prepare()
        self.solve(profiles)
        print(f"\n{'=' * 82}\nCOMPLETED\n{'=' * 82}")
        for year in SCENARIOS:
            print(f"Scenario {year}: {scenario_dir(year)}")
        print(f"Comparison   : {COMPARISON_DIR}")
        print(f"Reproducible : {REPRODUCIBILITY_DIR}")


def run_all(options: StudyOptions | None = None) -> None:
    """Backward-compatible programmatic entry point."""
    KosovoScenarioStudy(options).run()
