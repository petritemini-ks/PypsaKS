"""Read and validate the source time series used by all three scenarios."""
from __future__ import annotations
import logging
from pathlib import Path
import pandas as pd
from .config import DATA_DIR

logger = logging.getLogger("PyPSA-Kosovo")
LOAD_FILE = DATA_DIR / "Load 2025.csv"
WIND_FILE = DATA_DIR / "Generation Wind Park.xlsx"
SOLAR_FILE = DATA_DIR / "Generation Solar PV.xlsx"
HYDRO_FILE = DATA_DIR / "Generation Hydro.xlsx"
COAL_FILE = DATA_DIR / "Generation Coal.xlsx"
# PypsaKS: single consolidated input workbook. When present it replaces the
# five separate source files above; when absent the original files are read.
INPUT_WORKBOOK = DATA_DIR / "Kosovo_inputs_2025.xlsx"
INPUT_SHEET = "Hourly_2025"

def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")

def base_index() -> pd.DatetimeIndex:
    idx = pd.date_range("2025-01-01 00:00:00", "2025-12-31 23:00:00", freq="h")
    if len(idx) != 8760:
        raise RuntimeError("Base index must contain exactly 8760 hours.")
    return idx

def scenario_index(year: int) -> pd.DatetimeIndex:
    idx = pd.date_range(f"{year}-01-01 00:00:00", f"{year}-12-31 23:00:00", freq="h")
    if len(idx) != 8760:
        raise RuntimeError(f"Scenario {year} must contain exactly 8760 hours.")
    return idx

def _numeric(series: pd.Series, label: str) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    if out.isna().any():
        raise ValueError(f"{label}: {int(out.isna().sum())} invalid values.")
    return out.astype(float)

def _drop_leap_day(frame: pd.DataFrame, date_col: str) -> pd.DataFrame:
    dates = pd.to_datetime(frame[date_col], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"Invalid dates in column {date_col}.")
    keep = ~((dates.dt.month == 2) & (dates.dt.day == 29))
    return frame.loc[keep].reset_index(drop=True)

def _finish(series: pd.Series, name: str) -> pd.Series:
    if len(series) != 8760:
        raise ValueError(f"{name} contains {len(series)} records, expected 8760.")
    series = series.clip(lower=0.0).reset_index(drop=True)
    series.index = base_index()
    series.name = name
    return series

def read_load() -> pd.Series:
    require(LOAD_FILE)
    df = pd.read_csv(LOAD_FILE)
    df.columns = [str(c).strip() for c in df.columns]
    if "Load (MW)" not in df.columns:
        raise KeyError(f"'Load (MW)' not found in {LOAD_FILE.name}.")
    return _finish(_numeric(df["Load (MW)"], "Load"), "Load_2025_MW")

def read_wind() -> pd.Series:
    require(WIND_FILE)
    df = pd.read_excel(WIND_FILE, sheet_name="Ore_Ore")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[df["DATA"].notna() & df["WP [MWh]"].notna()].copy()
    if len(df) != 8760:
        df = _drop_leap_day(df, "DATA")
    return _finish(_numeric(df["WP [MWh]"], "Wind"), "Wind_Source_MW")

def read_solar() -> pd.Series:
    """Read the user-supplied hourly PV availability in per-unit.

    The workbook keeps its historical column label ``Solar PV [MWh]`` for
    file compatibility, but the replacement dataset contains dimensionless
    per-unit availability. Values are therefore validated and used directly;
    they are not renormalized to their annual maximum.
    """
    require(SOLAR_FILE)
    df = pd.read_excel(SOLAR_FILE, sheet_name="Ore_Ore")
    df.columns = [str(c).strip() for c in df.columns]
    required = {"DATE", "Solar PV [MWh]"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"{SOLAR_FILE.name} is missing columns: {sorted(missing)}")
    df = df.loc[df["DATE"].notna() & df["Solar PV [MWh]"].notna()].copy()
    if len(df) != 8760:
        df = _drop_leap_day(df, "DATE")
    solar_pu = _numeric(df["Solar PV [MWh]"], "Solar PV per-unit availability")
    if bool(((solar_pu < 0.0) | (solar_pu > 1.0)).any()):
        observed_min = float(solar_pu.min())
        observed_max = float(solar_pu.max())
        raise ValueError(
            f"Solar PV per-unit profile must be within [0, 1]; observed "
            f"range is [{observed_min:.6f}, {observed_max:.6f}]."
        )
    return _finish(solar_pu, "Solar_Availability_Source_pu")

def read_hydro() -> pd.Series:
    require(HYDRO_FILE)
    sheets = pd.ExcelFile(HYDRO_FILE).sheet_names
    sheet = "Sheet1" if "Sheet1" in sheets else sheets[0]
    df = pd.read_excel(HYDRO_FILE, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]
    if "DATA" not in df.columns or "Hydro [MW]" not in df.columns:
        raise KeyError(f"Expected DATA and Hydro [MW] in {HYDRO_FILE.name}.")
    df = df.loc[df["DATA"].notna() & df["Hydro [MW]"].notna()].copy()
    if len(df) != 8760:
        df = _drop_leap_day(df, "DATA")
    return _finish(_numeric(df["Hydro [MW]"], "Hydro"), "Hydro_Source_MW")

def read_coal() -> pd.Series:
    require(COAL_FILE)
    df = pd.read_excel(COAL_FILE, sheet_name="TPP")
    df.columns = [str(c).strip() for c in df.columns]
    if "DATA" not in df.columns or "COAL [MW]" not in df.columns:
        raise KeyError(f"Expected DATA and COAL [MW] in {COAL_FILE.name}.")
    df = df.loc[df["DATA"].notna() & df["COAL [MW]"].notna()].copy()
    if len(df) != 8760:
        df = _drop_leap_day(df, "DATA")
    return _finish(_numeric(df["COAL [MW]"], "Coal"), "Coal_Historical_MW")

def read_workbook() -> pd.DataFrame:
    """Read all hourly inputs from the consolidated PypsaKS workbook.

    Load and lignite are 2025 ENTSO-E measurements. Wind, hydro and solar are
    the previous-year source series with the leap day removed and dated 2025 (see
    the workbook's Sources sheet). Lignite is a reference series only; it does
    not constrain dispatch.
    """
    df = pd.read_excel(INPUT_WORKBOOK, sheet_name=INPUT_SHEET)
    df.columns = [str(c).strip() for c in df.columns]
    mapping = {"Load_MW": "Load_2025_MW", "Wind_MW": "Wind_Source_MW",
               "Solar_pu": "Solar_Availability_Source_pu",
               "Hydro_MW": "Hydro_Source_MW", "Lignite_MW": "Coal_Historical_MW"}
    missing = set(mapping).difference(df.columns)
    if missing:
        raise KeyError(f"{INPUT_WORKBOOK.name} is missing columns: {sorted(missing)}")
    solar = _numeric(df["Solar_pu"], "Solar PV per-unit availability")
    if bool(((solar < 0.0) | (solar > 1.0)).any()):
        raise ValueError("Solar PV per-unit profile must be within [0, 1].")
    out = pd.concat([_finish(_numeric(df[c], c), name) for c, name in mapping.items()], axis=1)
    if out.isna().any().any():
        raise RuntimeError("Missing values remain after source-data validation.")
    return out

def read_all() -> pd.DataFrame:
    logger.info("Reading and validating all 8760-hour input profiles...")
    if INPUT_WORKBOOK.exists():
        return read_workbook()
    out = pd.concat([read_load(), read_wind(), read_solar(), read_hydro(), read_coal()], axis=1)
    if out.isna().any().any():
        raise RuntimeError("Missing values remain after source-data validation.")
    return out
