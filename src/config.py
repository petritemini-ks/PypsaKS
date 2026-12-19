"""Central settings and output-path helpers for the PyPSA-Kosovo study."""
from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"
COMPARISON_DIR = OUTPUT_DIR / "comparison_2025_2030_2035"
REPRODUCIBILITY_DIR = OUTPUT_DIR / "reproducibility"
GRAPHICAL_ABSTRACT_DIR = ROOT / "graphical abstract"

SCENARIO_YEARS = (2025, 2030, 2035)

# Demand scaling is an internal scenario assumption. Figure legends show only years.
LOAD_MULTIPLIERS = {2025: 1.00, 2030: 1.02, 2035: 1.06}

# Publication output. 600 dpi preserves journal-quality line work while
# substantially reducing raster-image and package sizes.
DPI = 600
FIGSIZE_WIDE = (14.0, 5.8)
FIGSIZE_WEEK = (14.0, 6.2)
FIGSIZE_MAP = (11.5, 10.2)

# Journal typography. Times New Roman is used when installed (standard on
# Windows); metrically compatible serif fallbacks keep automated builds
# reproducible on systems where the Microsoft font is unavailable.
FONT_SERIF = ("Times New Roman", "Times New Roman PS MT", "Liberation Serif", "DejaVu Serif")
FONT_SIZE = 13
TITLE_FONT_SIZE = 16
AXIS_LABEL_SIZE = 15
TICK_LABEL_SIZE = 13
LEGEND_FONT_SIZE = 12
LEGEND_TITLE_SIZE = 13

# Default solver workflow. Command-line flags in src/cli.py may override these
# values without requiring source-code edits.
SOLVER_NAME = "highs"
RUN_ANNUAL_OPTIMIZATION = True
RUN_SEASONAL_WEEKS = True

# Economic dispatch assumptions [EUR/MWh].
WIND_MARGINAL_COST = 0.0
SOLAR_MARGINAL_COST = 0.0
HYDRO_MARGINAL_COST = 1.0
LIGNITE_MARGINAL_COST = 30.0
THERMAL_CO2_TIE_BREAK_EUR_PER_TCO2 = 0.001
IMPORT_MARGINAL_COST = 80.0
IMPORT_CAPACITY_MW = 1000.0

# Lossless scheduled BESS policy for 2030/2035. Hour labels denote hourly
# snapshots. The final evening snapshot is energy-limited so each daily cycle
# discharges exactly the energy charged from PV.
BESS_SOLAR_CHARGE_HOURS = (11, 12, 13, 14)
BESS_DISCHARGE_HOURS = (19, 20, 21)
BESS_POWER_MW = 170.0
BESS_ENERGY_MWH = 340.0
BESS_CHARGE_TARGET_MW = 85.0
BESS_DISCHARGE_TARGET_MW = 115.0
BESS_CYCLING_COST_EUR_PER_MWH = 0.0

# Remove very small non-zero night-time values caused by source-data noise.
SOLAR_PROFILE_NOISE_FLOOR_PU = 0.001

# PSHP policy for 2035.
PSH_RATED_POWER_MW = 250.0
PSH_PUMP_FRACTION_OF_RATING = 0.20
PSH_PUMP_TOTAL_MW = PSH_RATED_POWER_MW * PSH_PUMP_FRACTION_OF_RATING  # 50 MW
PSH_PUMP_HOURS = (0, 1, 2, 3, 4, 5)
PSH_DISCHARGE_HOURS = (19, 20, 21)
PSH_DAILY_PUMP_ENERGY_MWH = PSH_PUMP_TOTAL_MW * len(PSH_PUMP_HOURS)  # 300 MWh
PSH_DISCHARGE_TOTAL_MW = PSH_DAILY_PUMP_ENERGY_MWH / len(PSH_DISCHARGE_HOURS)  # 100 MW
# This is the working energy envelope implied by the prescribed daily schedule.
# It is not presented as a physical reservoir energy-capacity estimate.
PSH_WORKING_ENERGY_MWH = PSH_DAILY_PUMP_ENERGY_MWH

# Full Kosovo boundary with modest geographic padding.
MAP_XLIM = (20.00, 21.84)
MAP_YLIM = (41.80, 43.32)

COLORS = {
    "load_2025": "#1f77b4", "load_2030": "#ff7f0e", "load_2035": "#2ca02c",
    "wind": "#3db7ad", "solar": "#f2ca52", "hydro": "#4a98cf",
    "A3": "#f4a261", "A4": "#ea7856", "A5": "#d65367",
    "B1": "#a97959", "B2": "#815826",
    "bess": "#a05ce6", "psh": "#006d2c", "import": "#96a3ad",
    "substation": "#6f6f6f", "line_110": "#8a8a8a", "line_220": "#4c78a8",
    "line_400": "#d62728", "load": "#ef3340", "charge": "#9aa6b2",
    "psh_pump": "#6c8ebf",
}


def scenario_dir(year: int) -> Path:
    return OUTPUT_DIR / f"scenario_{year}"


def scenario_figure_dir(year: int) -> Path:
    return scenario_dir(year) / "figures"


def scenario_period_dir(year: int, period: str) -> Path:
    return scenario_dir(year) / period


def comparison_figure_dir() -> Path:
    return COMPARISON_DIR / "figures"


def comparison_table_dir() -> Path:
    return COMPARISON_DIR / "tables"
