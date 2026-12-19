"""Publication-quality scenario and comparison figures."""
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import gc
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from .config import (
    DPI, FIGSIZE_WIDE, FIGSIZE_WEEK, COLORS,
    FONT_SERIF, FONT_SIZE, TITLE_FONT_SIZE, AXIS_LABEL_SIZE,
    TICK_LABEL_SIZE, LEGEND_FONT_SIZE, LEGEND_TITLE_SIZE,
    comparison_figure_dir, scenario_figure_dir,
)
from .scenarios import SCENARIOS

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": DPI,
    "font.family": "serif", "font.serif": list(FONT_SERIF), "font.size": FONT_SIZE,
    "axes.titlesize": TITLE_FONT_SIZE, "axes.labelsize": AXIS_LABEL_SIZE,
    "xtick.labelsize": TICK_LABEL_SIZE, "ytick.labelsize": TICK_LABEL_SIZE,
    "legend.fontsize": LEGEND_FONT_SIZE, "legend.title_fontsize": LEGEND_TITLE_SIZE,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.8,
    "grid.linewidth": 0.45, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})

THERMAL_COLS = {
    "A3": "Kosova_A3_MW",
    "A4": "Kosova_A4_MW",
    "A5": "Kosova_A5_MW",
    "B1": "Kosova_B1_MW",
    "B2": "Kosova_B2_MW",
}


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    temporary = path.with_name(path.name + ".part")
    fig.savefig(temporary, format=path.suffix.lstrip("."), dpi=DPI,
                facecolor="white", bbox_inches="tight",
                pil_kwargs={"optimize": True, "compress_level": 9})
    with Image.open(temporary) as check:
        check.verify()
    temporary.replace(path)
    plt.close(fig)
    fig.clear()
    gc.collect()


def _common_plot_index() -> pd.DatetimeIndex:
    return pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h")


def _month_axis(
    ax: plt.Axes,
    index: pd.DatetimeIndex | None = None,
    *,
    show_axis_label: bool = True,
) -> None:
    idx = _common_plot_index() if index is None else pd.DatetimeIndex(index)
    ax.set_xlim(idx[0], idx[-1])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlabel("Month" if show_axis_label else "")
    ax.margins(x=0)
    ax.tick_params(axis="x", rotation=0)


def plot_reference_generation_profiles(
    year: int,
    profile: pd.DataFrame,
) -> None:
    """Plot annual reference hydro and lignite series with month-only ticks."""
    specifications = (
        (
            "Hydro_Potential_MW",
            "Annual hourly hydropower-generation profile "
            f"in the {year} reference state",
            "Hydropower generation [MW]",
            COLORS["hydro"],
            "05_annual_hourly_hydropower_profile.png",
        ),
        (
            "Coal_Historical_Reference_MW",
            "Annual hourly lignite-generation profile "
            f"in the {year} reference state",
            "Lignite generation [MW]",
            COLORS["B2"],
            "06_annual_hourly_lignite_profile.png",
        ),
    )
    for column, title, ylabel, color, filename in specifications:
        fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
        ax.plot(profile.index, profile[column], color=color, linewidth=0.85)
        _month_axis(ax, profile.index, show_axis_label=False)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.20)
        _save(fig, scenario_figure_dir(year) / filename)


def plot_load_comparison(profiles: dict[int, pd.DataFrame]) -> None:
    x = _common_plot_index()
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    for year, key in ((2025, "load_2025"), (2030, "load_2030"), (2035, "load_2035")):
        ax.plot(x, profiles[year]["Load_MW"].to_numpy(), label=str(year), linewidth=0.85, color=COLORS[key])
    _month_axis(ax)
    ax.set_title("Kosovo annual hourly load profiles")
    ax.set_ylabel("Load [MW]")
    ax.grid(True, alpha=0.20)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    _save(fig, comparison_figure_dir() / "01_load_scenarios.png")


def plot_resource_comparison(
    profiles,
    column,
    title,
    filename,
    *,
    include_zero_scenarios: bool = False,
):
    """Plot scenario resource potentials with every retained curve visible.

    Larger curves are drawn first so a lower-capacity scenario is not hidden
    by coincident hourly ramps.  A zero-capacity reference scenario can be
    retained explicitly, which is required for the 2025 Solar PV comparison.
    """
    x = _common_plot_index()
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    styles = {
        2025: {"color": "#2f6db0", "linestyle": "--", "linewidth": 1.15, "alpha": 0.98},
        2030: {"color": "#e67e22", "linestyle": "-", "linewidth": 0.82, "alpha": 0.90},
        2035: {"color": "#2ca25f", "linestyle": "-", "linewidth": 0.70, "alpha": 0.62},
    }
    values_by_year = {
        year: profiles[year][column].to_numpy()
        for year in (2025, 2030, 2035)
    }
    retained = [
        year for year, values in values_by_year.items()
        if include_zero_scenarios or float(np.max(np.abs(values))) > 1e-12
    ]
    # Draw the largest profile first; smaller curves then remain visible on top.
    draw_order = sorted(
        retained,
        key=lambda year: float(np.max(np.abs(values_by_year[year]))),
        reverse=True,
    )
    lines = {}
    for zorder, year in enumerate(draw_order, start=2):
        lines[year], = ax.plot(
            x,
            values_by_year[year],
            label=str(year),
            zorder=zorder,
            **styles[year],
        )
    _month_axis(ax)
    ax.set_title(title)
    ax.set_ylabel("Power [MW]")
    ax.grid(True, alpha=0.20)
    ax.legend(
        [lines[year] for year in retained],
        [str(year) for year in retained],
        frameon=False,
        ncol=3,
        loc="upper center",
    )
    _save(fig, comparison_figure_dir() / filename)


def plot_capacity_evolution() -> None:
    years = [2025, 2030, 2035]
    series = [
        ("Thermal", [SCENARIOS[y].coal_mw for y in years], COLORS["B2"]),
        ("Wind", [SCENARIOS[y].wind_mw for y in years], COLORS["wind"]),
        ("Solar PV", [SCENARIOS[y].solar_mw for y in years], COLORS["solar"]),
        ("BESS", [SCENARIOS[y].bess_mw for y in years], COLORS["bess"]),
        ("Pumped storage", [SCENARIOS[y].psh_mw for y in years], COLORS["psh"]),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(years)); width = 0.15
    for off, (label, values, color) in zip(np.linspace(-2, 2, len(series))*width, series):
        ax.bar(x + off, values, width=width, label=label, color=color)
    ax.set_xticks(x, [str(y) for y in years])
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Installed power [MW]")
    ax.set_title("Scenario technology capacities")
    ax.grid(True, axis="y", alpha=0.20)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    _save(fig, comparison_figure_dir() / "04_scenario_capacity_evolution.png")


def plot_renewable_bess_alignment(year: int, profile: pd.DataFrame, season: str) -> None:
    """Show a representative summer or winter renewable-operation week."""
    season = season.lower()
    if season not in {"summer", "winter"}:
        raise ValueError("season must be 'summer' or 'winter'.")
    month = 7 if season == "summer" else 1
    start = pd.Timestamp(year=year, month=month, day=1, hour=0)
    end = start + pd.Timedelta(days=7)
    week = profile.loc[start:end - pd.Timedelta(hours=1)]
    s = SCENARIOS[year]

    labels, arrays, colors = [], [], []
    for label, column, color in (
        ("Wind", "Wind_Potential_MW", COLORS["wind"]),
        ("Solar PV", "Solar_Potential_MW", COLORS["solar"]),
        ("Hydro", "Hydro_Potential_MW", COLORS["hydro"]),
    ):
        if float(week[column].max()) > 1e-9:
            labels.append(label); arrays.append(week[column]); colors.append(color)

    fig, ax = plt.subplots(figsize=FIGSIZE_WEEK)
    ax.stackplot(week.index, *arrays, labels=labels, colors=colors, alpha=0.78)
    if s.bess_mw > 0:
        ax.fill_between(
            week.index, 0.0, -week["BESS_Charge_MW"],
            color=COLORS["charge"], alpha=0.85,
            label="BESS charging (−)",
        )
        ax.plot(
            week.index, week["BESS_Discharge_MW"], color=COLORS["bess"],
            linewidth=1.4, label="BESS discharging (+)",
        )

    ax.axhline(0.0, linewidth=0.7, color="0.25")
    ax.set_xlim(start, end); ax.margins(x=0)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylabel("Power [MW]")
    title = f"Scenario {year} — {season} renewable availability"
    if s.bess_mw > 0:
        title += " and lossless BESS schedule"
    ax.set_title(title)
    ax.grid(True, alpha=0.18)
    ax.legend(title="Technology / operation", frameon=False, ncol=3, loc="upper center")
    _save(fig, scenario_figure_dir(year) / f"04_renewable_{season}.png")


def _dispatch_primary_columns(year: int) -> list[tuple[str, str, str]]:
    """Return label, dispatch column, color for technologies actually present."""
    s = SCENARIOS[year]
    items: list[tuple[str, str, str]] = [("Wind", "Wind_MW", COLORS["wind"])]
    if s.solar_mw > 0:
        items.append(("Solar", "Solar_MW", COLORS["solar"]))
    items.append(("Hydro", "Hydro_MW", COLORS["hydro"]))
    for unit in s.thermal_units:
        short = unit.short_name
        items.append((short, THERMAL_COLS[short], COLORS[short]))
    items.append(("Import", "Import_MW", COLORS["import"]))
    return items


def _allocate_storage_charging(year: int, dispatch: pd.DataFrame) -> pd.DataFrame:
    """Remove charging demand from positive generation only for visualization.

    BESS charging is physically supplied by the solar collection bus in the
    network model, so Solar is the first allocation in this display helper.
    """
    items = _dispatch_primary_columns(year)
    adjusted = dispatch[[col for _, col, _ in items]].copy()
    charge = (dispatch["BESS_Charge_MW"] + dispatch["PSH_Pump_MW"]).copy()

    # Renewable-first display allocation, then hydro/import and finally thermal units.
    priority = []
    for candidate in ("Solar_MW", "Wind_MW", "Hydro_MW", "Import_MW",
                      "Kosova_A3_MW", "Kosova_A4_MW", "Kosova_A5_MW", "Kosova_B1_MW", "Kosova_B2_MW"):
        if candidate in adjusted.columns:
            priority.append(candidate)
    for col in priority:
        used = np.minimum(adjusted[col].to_numpy(), charge.to_numpy())
        adjusted[col] = adjusted[col] - used
        charge = charge - used

    residual = charge.clip(lower=0.0)
    if float(residual.max()) > 1e-6:
        total = adjusted.sum(axis=1).replace(0.0, np.nan)
        for col in adjusted.columns:
            adjusted[col] = (adjusted[col] - residual * adjusted[col] / total).clip(lower=0.0)
    return adjusted


def _week_title(year: int, season: str) -> str:
    if season.lower() == "winter":
        return f"Winter week — 1–7 January {year}"
    return f"Summer week — 1–7 July {year} (all in-service thermal units online)"


def plot_dispatch_week(year: int, dispatch: pd.DataFrame, season: str, output_path: Path) -> None:
    adjusted = _allocate_storage_charging(year, dispatch)
    s = SCENARIOS[year]
    fig, ax = plt.subplots(figsize=FIGSIZE_WEEK)

    labels, arrays, colors = [], [], []
    # Renewables + hydro first.
    for label, col, color in _dispatch_primary_columns(year):
        if label in {"A3", "A4", "A5", "B1", "B2", "Import"}:
            continue
        if float(adjusted[col].max()) > 1e-9:
            labels.append(label); arrays.append(adjusted[col]); colors.append(color)

    # Storage discharge appears only when present/non-zero.
    if s.bess_mw > 0 and float(dispatch["BESS_Discharge_MW"].max()) > 1e-9:
        labels.append("BESS discharge (+)"); arrays.append(dispatch["BESS_Discharge_MW"]); colors.append(COLORS["bess"])
    if s.psh_mw > 0 and float(dispatch["PSH_Discharge_MW"].max()) > 1e-9:
        labels.append("PSH discharge (+)"); arrays.append(dispatch["PSH_Discharge_MW"]); colors.append(COLORS["psh"])

    # Individual thermal units in the requested A3/A4/A5/B1/B2 style.
    for label, col, color in _dispatch_primary_columns(year):
        if label in {"A3", "A4", "A5", "B1", "B2"} and float(adjusted[col].max()) > 1e-9:
            labels.append(label); arrays.append(adjusted[col]); colors.append(color)

    if float(adjusted["Import_MW"].max()) > 1e-9:
        labels.append("Import"); arrays.append(adjusted["Import_MW"]); colors.append(COLORS["import"])

    ax.stackplot(dispatch.index, *arrays, labels=labels, colors=colors, alpha=0.90)

    if s.bess_mw > 0 and float(dispatch["BESS_Charge_MW"].max()) > 1e-9:
        ax.fill_between(dispatch.index, 0, -dispatch["BESS_Charge_MW"],
                        color=COLORS["charge"], alpha=0.78, label="BESS charging (−)")
    if s.psh_mw > 0 and float(dispatch["PSH_Pump_MW"].max()) > 1e-9:
        lower = -dispatch["BESS_Charge_MW"]
        upper = lower - dispatch["PSH_Pump_MW"]
        ax.fill_between(dispatch.index, lower, upper,
                        color=COLORS["psh_pump"], alpha=0.78, label="PSH pumping (−)")

    ax.plot(dispatch.index, dispatch["Load_MW"], color=COLORS["load"], linewidth=1.7,
            label="Load", zorder=10)

    start = dispatch.index[0].normalize()
    end = start + pd.Timedelta(days=7)
    ax.set_xlim(start, end); ax.margins(x=0)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.tick_params(axis="x", rotation=0)
    ax.set_ylabel("Power [MW]")
    ax.set_xlabel("")
    ax.set_title(_week_title(year, season))
    ax.grid(True, alpha=0.18)
    ax.axhline(0.0, linewidth=0.7, color="0.25")
    ax.legend(title="Technology", frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _save(fig, output_path)


def plot_thermal_dispatch_limits(year: int, dispatch: pd.DataFrame,
                                 season: str, output_path: Path) -> None:
    """Plot unit dispatch against conditional minimum and maximum limits."""
    units = SCENARIOS[year].thermal_units
    fig, axes = plt.subplots(3, 2, figsize=(14.2, 10.5), sharex=True)
    axes = np.asarray(axes).ravel()
    for ax, unit in zip(axes, units):
        base = unit.name.replace(" ", "_")
        power = dispatch[f"{base}_MW"]
        status = dispatch[f"{base}_Status"] > 0.5
        ax.axhspan(unit.p_min_mw, unit.p_max_mw, color=COLORS[unit.short_name], alpha=0.12)
        ax.axhline(unit.p_min_mw, color="0.35", linestyle="--", linewidth=0.9,
                   label=f"Minimum {unit.p_min_mw:g} MW")
        ax.axhline(unit.p_max_mw, color="0.15", linestyle=":", linewidth=0.9,
                   label=f"Maximum {unit.p_max_mw:g} MW")
        ax.plot(dispatch.index, power, color=COLORS[unit.short_name], linewidth=1.25,
                label=f"{unit.short_name} dispatch")
        if bool((~status).any()):
            ax.fill_between(dispatch.index, 0.0, unit.p_max_mw, where=~status,
                            color="0.8", alpha=0.25, label="Offline")
        # Keep panel titles concise for publication; online-hour compliance is
        # reported in the accompanying CSV rather than repeated in the figure.
        ax.set_title(unit.name)
        ax.set_ylabel("Power [MW]")
        ax.set_ylim(0.0, unit.p_max_mw * 1.15)
        ax.grid(True, alpha=0.18)
        ax.legend(frameon=False, fontsize=LEGEND_FONT_SIZE - 1, loc="upper right")

    for ax in axes[len(units):]:
        ax.set_visible(False)
    for ax in axes[:len(units)]:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.tick_params(axis="x", labelbottom=True, labelsize=12)
        ax.set_xlim(dispatch.index[0], dispatch.index[-1])
        ax.set_xlabel("Date")
    fig.suptitle(f"Scenario {year} — {season} thermal-unit dispatch and operating limits", y=1.01)
    _save(fig, output_path)


def plot_monthly_generation(year: int, dispatch: pd.DataFrame) -> None:
    """Scenario-specific monthly energy mix with thermal units separated."""
    s = SCENARIOS[year]
    monthly = dispatch.resample("MS").sum() / 1000.0
    labels, cols, colors = [], [], []
    for label, col, color in _dispatch_primary_columns(year):
        if label == "Import":
            continue
        if col in monthly and float(monthly[col].sum()) > 1e-9:
            labels.append(label); cols.append(col); colors.append(color)
    if float(monthly["BESS_Discharge_MW"].sum()) > 1e-9:
        labels.append("BESS discharge"); cols.append("BESS_Discharge_MW"); colors.append(COLORS["bess"])
    if float(monthly["PSH_Discharge_MW"].sum()) > 1e-9:
        labels.append("PSH discharge"); cols.append("PSH_Discharge_MW"); colors.append(COLORS["psh"])
    if float(monthly["Import_MW"].sum()) > 1e-9:
        labels.append("Import"); cols.append("Import_MW"); colors.append(COLORS["import"])

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    bottom = np.zeros(len(monthly))
    x = np.arange(12)
    for label, col, color in zip(labels, cols, colors):
        vals = monthly[col].to_numpy()
        ax.bar(x, vals, bottom=bottom, label=label, color=color, width=0.78)
        bottom += vals
    ax.set_xticks(x, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Energy [GWh/month]")
    ax.set_xlabel("Month")
    ax.set_title(f"Scenario {year} — optimized monthly generation")
    ax.grid(True, axis="y", alpha=0.18)
    ax.legend(title="Technology", frameon=False, ncol=3, loc="upper center")
    _save(fig, scenario_figure_dir(year) / "02_annual_monthly_generation.png")


def plot_storage_soc(year: int, soc: pd.DataFrame, period_label: str, output_path: Path) -> None:
    if soc.empty or len(soc.columns) == 0:
        return
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    for col in soc.columns:
        ax.plot(soc.index, soc[col], linewidth=1.0, label=col.replace("_MWh", ""))
    ax.set_ylabel("Stored energy [MWh]")
    ax.set_title(f"Scenario {year} — {period_label} storage state of charge")
    ax.grid(True, alpha=0.20)
    ax.legend(frameon=False, loc="upper right")
    _save(fig, output_path)


def plot_annual_energy_kpis(kpis: pd.DataFrame) -> None:
    years = kpis["Scenario"].astype(int).tolist()
    categories = ["Lignite_GWh", "Wind_GWh", "Solar_GWh", "Hydro_GWh", "Import_GWh"]
    labels = ["Thermal", "Wind", "Solar PV", "Hydro", "Import"]
    colors = [COLORS["B2"], COLORS["wind"], COLORS["solar"], COLORS["hydro"], COLORS["import"]]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(years)); width = 0.15
    for off, col, label, color in zip(np.linspace(-2, 2, 5)*width, categories, labels, colors):
        ax.bar(x + off, kpis[col], width=width, label=label, color=color)
    ax.set_xticks(x, [str(y) for y in years])
    ax.set_ylabel("Annual energy [GWh]")
    ax.set_xlabel("Scenario")
    ax.set_title("Optimized annual generation by technology")
    ax.grid(True, axis="y", alpha=0.20)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    _save(fig, comparison_figure_dir() / "05_annual_generation_by_scenario.png")

    fig, ax = plt.subplots(figsize=(8.8, 5.3))
    ax.bar([str(y) for y in years], kpis["CO2_Mt"].to_numpy(), color=COLORS["B2"])
    ax.set_xlabel("Scenario"); ax.set_ylabel("CO$_2$ emissions [Mt/year]")
    ax.set_title("Optimized annual power-sector CO$_2$ emissions")
    ax.grid(True, axis="y", alpha=0.20)
    _save(fig, comparison_figure_dir() / "06_annual_co2_by_scenario.png")


def plot_input_figures(profiles: dict[int, pd.DataFrame]) -> None:
    plot_load_comparison(profiles)
    plot_resource_comparison(profiles, "Wind_Potential_MW", "Wind generation potential by scenario", "02_wind_potential_scenarios.png")
    plot_resource_comparison(
        profiles,
        "Solar_Potential_MW",
        "Solar PV generation potential by scenario",
        "03_solar_potential_scenarios.png",
        include_zero_scenarios=True,
    )
    plot_capacity_evolution()
    reference_year = min(profiles)
    plot_reference_generation_profiles(reference_year, profiles[reference_year])
    for year, profile in profiles.items():
        for season in ("summer", "winter"):
            plot_renewable_bess_alignment(year, profile, season)
