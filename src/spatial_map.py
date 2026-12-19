"""Static paper-quality KOSTT transmission maps for all scenarios."""
from __future__ import annotations

import json
import math
import logging
import re
import unicodedata

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon, Wedge
import numpy as np
import pandas as pd

from .config import (
    DATA_DIR, DPI, FIGSIZE_MAP, MAP_XLIM, MAP_YLIM, COLORS,
    FONT_SERIF, FONT_SIZE, TITLE_FONT_SIZE, AXIS_LABEL_SIZE,
    TICK_LABEL_SIZE, LEGEND_FONT_SIZE, LEGEND_TITLE_SIZE,
    scenario_figure_dir, comparison_figure_dir,
)
from .scenarios import SCENARIOS, Project

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": list(FONT_SERIF),
    "font.size": FONT_SIZE,
    "axes.titlesize": TITLE_FONT_SIZE,
    "axes.labelsize": AXIS_LABEL_SIZE,
    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,
    "legend.fontsize": LEGEND_FONT_SIZE,
    "legend.title_fontsize": LEGEND_TITLE_SIZE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

logger = logging.getLogger("PyPSA-Kosovo")
try:
    import pypsa
except ImportError:
    pypsa = None

try:  # Optional static basemap used by the official PyPSA plotting workflow.
    import cartopy.crs as ccrs
except ImportError:  # pragma: no cover - optional geographic dependency
    ccrs = None

try:  # Optional interactive GeoJsonLayer used by PyPSA ``Network.explore``.
    import pydeck as pdk
except ImportError:  # pragma: no cover - optional geographic dependency
    pdk = None

COORD_FILE = DATA_DIR / "Substation coordinates.xlsx"
LINE_FILE = DATA_DIR / "Line.xlsx"
KOSOVO_BORDER_FILE = DATA_DIR / "Kosovo_boundary.geojson"

# PyPSA-Korea-style map palette: node pies encode the technology mix and
# their area is proportional to installed power or mean dispatch.
MAP_TECH_ORDER = ("lignite", "wind", "solar", "hydro", "bess", "psh")
MAP_TECH_LABELS = {
    "lignite": "Lignite",
    "wind": "Wind",
    "solar": "Solar PV",
    "hydro": "Hydro",
    "bess": "BESS",
    "psh": "Pumped storage (PSHP)",
}
MAP_TECH_COLORS = {
    "lignite": "#6f6f6f",
    "wind": "#2b65b1",
    "solar": "#f2c500",
    "hydro": "#45c7bd",
    "bess": "#d83bd2",
    # Dark green gives PSHP a clearly visible, colour-blind-friendly legend
    # symbol distinct from hydro, wind, solar PV and BESS.
    "psh": "#006d2c",
}

# PyPSA interprets bus-size values as geographic areas.  The previous value
# (7.0) was several orders of magnitude too large for Kosovo and could cover
# the whole axes with a grey bus patch.  These factors keep substations small
# and make generator-pie area proportional to MW, as documented by PyPSA.
PYPSA_SUBSTATION_BUS_SIZE = 0.00055
PYPSA_GENERATION_SIZE_FACTOR_MW = 35000.0

SITE_ALIASES = {
    "besiana": "Podujeva", "podujeva": "Podujeva",
    "decani": "Decani",
    "ferizaji": "Ferizaj 1", "ferizaj 1": "Ferizaj 1",
    "ferizaji 2": "Ferizaj 2", "ferizaj 2": "Ferizaj 2",
    "feronikeli": "Feronikl", "feronikl": "Feronikl",
    "gjakova1": "Gjakova 1", "gjakova 1": "Gjakova 1",
    "gjakova2": "Gjakova 2", "gjakova 2": "Gjakova 2",
    "gjilan": "Gjilani 1", "gjilani 1": "Gjilani 1", "gjilani 5": "Gjilani 5",
    "hc ujmani": "HC Ujmani", "klina": "Klina",
    "kosova a": "TC Kosova A", "tc kosova a": "TC Kosova A",
    "kosova b": "TC Kosova B", "tc kosova b": "TC Kosova B",
    "lipjan": "Lipjan", "palaj": "Palaj",
    "peja1": "Peja 1", "peja 1": "Peja 1",
    "peja2": "Peja 2", "peja 2": "Peja 2", "peja 3": "Peja 3",
    "prishtina1": "Prishtina 1", "prishtina 1": "Prishtina 1",
    "prishtina2": "Prishtina 2", "prishtina 2": "Prishtina 2",
    "prishtina3": "Prishtina 3", "prishtina 3": "Prishtina 3",
    "prishtina4": "Prishtina 4", "prishtina 4": "Prishtina 4",
    "prishtina5": "Prishtina 5", "prishtina 5": "Prishtina 5",
    "prishtina7": "Prishtina 7", "prishtina 7": "Prishtina 7",
    "prizreni1": "Prizreni 1", "prizreni 1": "Prizreni 1",
    "prizreni2": "Prizreni 2", "prizreni 2": "Prizreni 2",
    "prizreni3": "Prizreni 3", "prizreni 3": "Prizreni 3",
    "rahoveci": "Rahovec", "rahovec": "Rahovec",
    "s.sh. drenas 1": "Drenasi", "s.sh. drenas1": "Drenasi", "drenasi": "Drenasi",
    "sharri": "Sharri",
    "skenderaj1": "Skenderaj", "skenderaj2": "Skenderaj", "skenderaj": "Skenderaj",
    "theranda": "Therande", "therande": "Therande",
    "trepca": "Trepca", "vallac": "Vallaq", "vallaq": "Vallaq",
    "viti": "Vitia", "vitia": "Vitia",
    "vushtrria1": "Vushtrri 1", "vushtrri 1": "Vushtrri 1",
    "vushtrria2": "Vushtrri 2", "vushtrri 2": "Vushtrri 2",
    "berivojce": "Berivojce",
    "kitka": "Berivojce", "selac": "Vushtrri 1",
    "burimi": "Istogu", "istogu": "Istogu",
    "krushevc": "XPO_KR21", "skopje 5": "XSK_UR11", "nish 3": "XKB_NI11",
    "bus ribarevina": "XRI_PE11", "terminal": "XFI_PR21",
    # The supplied coordinate workbook has no Komani endpoint.  A boundary
    # proxy is used solely to retain and show the documented 400 kV link.
    "komani": "XAL_KO40",
}

# Six cross-border links represented in ``Line.xlsx``.  The first five
# endpoints are supplied in the substation workbook.  ``XAL_KO40`` is a
# labelled Kosovo–Albania boundary proxy for the Kosova B–Komani 400 kV line;
# it is not asserted to be the geographic coordinate of Komani substation.
EXTERNAL_BOUNDARY_PROXY_COORDS = {
    "XAL_KO40": (20.1450, 42.3650),
}
INTERCONNECTOR_LABELS = {
    "XAL_KO40": "Albania — Komani 400 kV",
    "XFI_PR21": "Albania — Fierza 220 kV",
    "XPO_KR21": "Serbia — Krushevc 220 kV",
    "XKB_NI11": "Serbia — Niš 400 kV",
    "XRI_PE11": "Montenegro — Ribarevina 400 kV",
    "XSK_UR11": "North Macedonia — Skopje 5 400 kV",
}
INTERCONNECTOR_LABEL_OFFSETS = {
    "XAL_KO40": (-28, -13), "XFI_PR21": (-30, 8),
    "XPO_KR21": (8, 12), "XKB_NI11": (8, -8),
    "XRI_PE11": (-58, 3), "XSK_UR11": (8, -10),
}

def _clean(value) -> str:
    return "" if pd.isna(value) else str(value).strip()

def _norm(value) -> str:
    t = unicodedata.normalize("NFKD", _clean(value))
    t = t.encode("ascii", "ignore").decode("ascii").lower().strip()
    t = t.replace("kosovaa", "kosova a").replace("kosovab", "kosova b")
    return re.sub(r"\s+", " ", t)

def _terminal_key(value) -> str:
    t = re.sub(r"\([^)]*\)", "", _norm(value))
    # Workbooks use several voltage-bay suffixes, e.g. ``220kV-1`` and
    # ``220/1``.  Removing either form maps every line endpoint for which a
    # supplied substation coordinate exists.
    t = re.sub(r"\b(400|220|110)\s*(?:kv)?(?:\s*[-/]\s*\d+)?\b.*$", "", t)
    return re.sub(r"\s+", " ", t.strip(" -_"))

def _site_for_endpoint(value) -> str | None:
    raw = _clean(value)
    exact = {
        "Terminal(39)": "XFI_PR21",
        "Bus Ribarevina": "XRI_PE11",
        "Krushevc 220kV": "XPO_KR21",
        "Skopje 5": "XSK_UR11",
        "Nish 3": "XKB_NI11",
    }
    if raw in exact:
        return exact[raw]
    return SITE_ALIASES.get(_terminal_key(raw))

def read_coords() -> dict[str, tuple[float, float]]:
    raw = pd.read_excel(COORD_FILE, sheet_name="KS_GC", header=None)
    coords = {}
    for _, row in raw.iloc[3:].iterrows():
        desc = _clean(row.iloc[0])
        if not desc:
            continue
        parts = [p.strip() for p in desc.split(";")]
        site = parts[2] if len(parts) > 2 and parts[2] else parts[0]
        try:
            x = float(_clean(row.iloc[2]).replace("°", ""))
            y = float(_clean(row.iloc[3]).replace("°", ""))
        except ValueError:
            continue
        coords.setdefault(site, (x, y))
    # Keep the documented Kosova B–Komani interconnector in the spatial model
    # despite the missing external terminal coordinate in the supplied file.
    coords.update({site: xy for site, xy in EXTERNAL_BOUNDARY_PROXY_COORDS.items()
                   if site not in coords})
    return coords


def read_kosovo_border() -> list[list[tuple[float, float]]]:
    """Read the full-resolution WGS84 Kosovo outline bundled with the package."""
    with KOSOVO_BORDER_FILE.open("r", encoding="utf-8") as handle:
        document = json.load(handle)

    features = document.get("features", [document])
    polygons: list[list[tuple[float, float]]] = []
    for feature in features:
        geometry = feature.get("geometry", {})
        coordinates = geometry.get("coordinates", [])
        if geometry.get("type") == "Polygon":
            outer_rings = coordinates[:1]
        elif geometry.get("type") == "MultiPolygon":
            outer_rings = [polygon[0] for polygon in coordinates if polygon]
        else:
            continue
        for ring in outer_rings:
            polygons.append([(float(x), float(y)) for x, y in ring])
    vertex_count = sum(len(polygon) for polygon in polygons)
    if vertex_count < 5000:
        raise ValueError(
            f"Kosovo boundary contains only {vertex_count} vertices; "
            "the full-resolution ADM0 geometry is required."
        )
    return polygons


def _plot_kosovo_border(ax) -> None:
    """Draw Kosovo's geographic boundary below the PyPSA network."""
    try:
        polygons = read_kosovo_border()
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        logger.warning("Kosovo boundary could not be drawn: %s", exc)
        return

    for polygon in polygons:
        patch_kwargs = {}
        if ccrs is not None and hasattr(ax, "projection"):
            patch_kwargs["transform"] = ccrs.PlateCarree()
        ax.add_patch(Polygon(
            polygon,
            closed=True,
            facecolor="#ffffff",
            edgecolor="#666666",
            linewidth=0.95,
            zorder=0,
            **patch_kwargs,
        ))

def read_lines(coords: dict[str, tuple[float, float]]) -> pd.DataFrame:
    df = pd.read_excel(LINE_FILE, sheet_name="Sheet1", header=0)
    df = df.loc[pd.to_numeric(df["No."], errors="coerce").notna()].copy()
    rows = []
    for _, r in df.iterrows():
        s0 = _site_for_endpoint(r["Terminal i"])
        s1 = _site_for_endpoint(r["Terminal j"])
        if s0 not in coords or s1 not in coords:
            continue
        text = " ".join(_clean(r.get(c)) for c in ("Name", "Type", "Terminal i", "Terminal j"))
        m = re.search(r"(?<!\d)(400|220|110)\s*k?v?", text, flags=re.I)
        if not m:
            continue
        v = int(m.group(1))
        current = pd.to_numeric(pd.Series([r.get("Inom")]), errors="coerce").iloc[0]
        s_nom = math.sqrt(3) * v * float(current) if pd.notna(current) and current > 0 else np.nan
        rows.append({
            "site0": s0, "site1": s1, "voltage_kv": v, "s_nom_mva": s_nom,
            "source_name": _clean(r.get("Name")),
            "cross_border": bool(s0.startswith("X") or s1.startswith("X")),
        })
    return pd.DataFrame(rows)

def _project_xy(p: Project, coords: dict[str, tuple[float, float]]):
    if p.longitude is not None and p.latitude is not None:
        return float(p.longitude), float(p.latitude)
    if p.map_site and p.map_site in coords:
        return coords[p.map_site]
    return None

def _marker_size(capacity: float | None) -> float:
    if capacity is None or capacity <= 0:
        return 45.0
    return 32.0 + 5.3 * math.sqrt(capacity)


def _pypsa_bus_pies(site_mix) -> pd.Series:
    """Return PyPSA's documented ``(bus, carrier)`` pie-size Series."""
    values = {
        (site, carrier): float(value_mw) / PYPSA_GENERATION_SIZE_FACTOR_MW
        for site, carrier_mix in site_mix.items()
        for carrier, value_mw in carrier_mix.items()
        if float(value_mw) > 1e-9
    }
    if not values:
        return pd.Series(dtype=float)
    series = pd.Series(values, dtype=float)
    series.index = pd.MultiIndex.from_tuples(series.index, names=["bus", "carrier"])
    return series


def _build_pypsa_map_network(coords, lines, site_mix=None):
    """Build the georeferenced PyPSA network shared by static and web maps."""
    if pypsa is None:
        return None

    network = pypsa.Network()
    network.add("Carrier", "AC", color=COLORS["substation"])
    for carrier in MAP_TECH_ORDER:
        network.add("Carrier", carrier, color=MAP_TECH_COLORS[carrier])

    used_sites = set(coords)
    if site_mix:
        used_sites.update(site_mix)
    used_sites = sorted(site for site in used_sites if site in coords)
    for site in used_sites:
        x, y = coords[site]
        connected = lines.loc[
            (lines.site0 == site) | (lines.site1 == site), "voltage_kv"
        ]
        v_nom = float(connected.max()) if len(connected) else 110.0
        network.add(
            "Bus", site, x=float(x), y=float(y), carrier="AC", v_nom=v_nom
        )

    for number, (_, row) in enumerate(lines.iterrows(), start=1):
        name = f"KOSTT line {number:03d}"
        s_nom = float(row["s_nom_mva"]) if pd.notna(row["s_nom_mva"]) else 1.0
        network.add(
            "Line", name,
            bus0=row["site0"], bus1=row["site1"],
            s_nom=max(s_nom, 1.0),
        )
        network.lines.loc[name, "voltage_kv"] = row["voltage_kv"]
    return network


def _pypsa_line_styles(network, lines):
    line_voltage = pd.Series(
        lines["voltage_kv"].to_numpy(), index=network.lines.index, dtype=float
    )
    line_colors = line_voltage.map({
        110.0: COLORS["line_110"],
        220.0: COLORS["line_220"],
        400.0: COLORS["line_400"],
    })
    s_nom = network.lines["s_nom"].astype(float)
    line_widths = 0.45 + 1.8 * (
        s_nom / max(float(s_nom.max()), 1.0)
    ).pow(0.55)
    return line_colors, line_widths


def _plot_pypsa_network_base(ax, coords, lines, site_mix=None) -> bool:
    """Plot georeferenced buses and lines with PyPSA ``Network.plot``.

    This follows the official PyPSA static-map workflow. A lightweight
    Matplotlib fallback is retained so input-only reports can still be created
    in environments where PyPSA is not installed.
    """
    if pypsa is None:
        return False

    try:
        network = _build_pypsa_map_network(coords, lines, site_mix=site_mix)
        used_sites = list(network.buses.index)
        line_colors, line_widths = _pypsa_line_styles(network, lines)

        if not site_mix:
            bus_size = pd.Series(
                PYPSA_SUBSTATION_BUS_SIZE, index=network.buses.index, dtype=float
            )
            bus_color = COLORS["substation"]
        else:
            bus_size = _pypsa_bus_pies(site_mix)
            bus_color = MAP_TECH_COLORS

        # The map intentionally contains only the authoritative 19,026-vertex
        # Kosovo outline.  Disabling PyPSA/Cartopy's geographic backdrop avoids
        # the thin neighbouring-country borders visible in earlier exports.
        use_geomap = False

        try:
            network.plot(
                ax=ax,
                geomap=use_geomap,
                geomap_color=False,
                boundaries=[*MAP_XLIM, *MAP_YLIM],
                bus_size=bus_size,
                bus_color=bus_color,
                bus_alpha=0.96,
                line_color=line_colors,
                line_width=line_widths,
                branch_components=["Line"],
                title="",
            )
        except TypeError as exc:
            if "unexpected keyword argument" not in str(exc):
                raise
            # Compatibility with the legacy PyPSA static-map API used by
            # Python 3.9 environments: plural style names and color_geomap.
            network.plot(
                ax=ax,
                geomap=use_geomap,
                color_geomap=False,
                boundaries=[*MAP_XLIM, *MAP_YLIM],
                bus_sizes=bus_size,
                bus_colors=bus_color,
                bus_alpha=0.96,
                line_colors=line_colors,
                line_widths=line_widths,
                branch_components=["Line"],
                title="",
            )

        # Keep non-generating substations visible without adding a grey slice
        # to PyPSA's generator pies.
        if site_mix:
            other_sites = [site for site in used_sites if site not in site_mix]
            ax.scatter(
                [coords[site][0] for site in other_sites],
                [coords[site][1] for site in other_sites],
                s=8, color=COLORS["substation"], alpha=0.75, zorder=3,
            )
        return True
    except Exception as exc:  # pragma: no cover - depends on optional map stack
        logger.warning("PyPSA static map failed; using deterministic fallback: %s", exc)
        return False


def _plot_network_background(ax, coords, lines, site_mix=None) -> bool:
    """Draw the georeferenced KOSTT network through PyPSA or a fallback."""
    if _plot_pypsa_network_base(ax, coords, lines, site_mix=site_mix):
        # Overlay the authoritative national outline after ``Network.plot``;
        # PyPSA may otherwise reset a previously drawn geographic extent.
        _plot_kosovo_border(ax)
        return True

    max_s = float(lines["s_nom_mva"].dropna().max()) if not lines.empty else 1.0
    for _, row in lines.iterrows():
        x0, y0 = coords[row["site0"]]
        x1, y1 = coords[row["site1"]]
        voltage = int(row["voltage_kv"])
        color = COLORS[f"line_{voltage}"]
        rating = float(row["s_nom_mva"]) if pd.notna(row["s_nom_mva"]) else 0.0
        width = 0.45 + 1.8 * ((rating / max_s) ** 0.55 if max_s > 0 else 0.0)
        is_cross_border = bool(row.get("cross_border", False))
        ax.plot(
            [x0, x1], [y0, y1], color=color, linewidth=width,
            alpha=1.0 if is_cross_border else 0.72,
            solid_capstyle="round", zorder=2 if is_cross_border else 1,
        )

    domestic = [(x, y) for site, (x, y) in coords.items() if not site.startswith("X")]
    ax.scatter(
        [point[0] for point in domestic], [point[1] for point in domestic],
        s=8, color=COLORS["substation"], alpha=0.75, zorder=3,
    )
    _plot_kosovo_border(ax)
    return False


def _new_map_figure(figsize):
    """Create a Plate Carrée GeoAxes when Cartopy is available."""
    if ccrs is not None:
        return plt.subplots(
            figsize=figsize,
            subplot_kw={"projection": ccrs.PlateCarree()},
        )
    return plt.subplots(figsize=figsize)

def _technology_style(carrier: str):
    return {
        "lignite": ("s", COLORS["B2"]),
        "wind": ("^", COLORS["wind"]),
        "solar": ("o", COLORS["solar"]),
        "hydro": ("h", COLORS["hydro"]),
        "bess": ("D", COLORS["bess"]),
        "psh": ("P", COLORS["psh"]),
    }[carrier]

LABEL_OFFSETS = {
    "TC Kosova A": (-8, -18),
    "TC Kosova B": (8, 13),
    "Solar4Kosovo": (8, -16),
    "BESS-2&3": (8, 18),
    "AKG Solar Cluster": (8, -16),
    "Additional Distributed/Future PV 2035": (-8, 3),
    "BESS-1": (8, 7),
    "SEGE Solar": (-8, -12),
    "Kramovik Solar": (-8, 8),
    "Solariss Kosuriq": (8, -12),
    "Trestenik Solar": (8, 7),
    "Zatriq Wind Park": (8, 9),
    "Future Wind Portfolio 2030": (8, -13),
    "Selac Wind Park": (7, 6),
    "Kitka Wind Park": (-8, 9),
    "Additional Wind Portfolio 2035": (-8, -13),
    "PSHP": (7, 6),
    "HPP Ujmani": (7, 7),
    "Kelkos/Lumbardhi Hydro Cascade": (8, -13),
    "Distribution-connected Hydro": (8, 9),
}

MAP_LABELS = {
    "Future Wind Portfolio 2030": "Future wind portfolio 2030",
    "Additional Wind Portfolio 2035": "Wind expansion 2035",
    "Additional Distributed/Future PV 2035": "Future PV portfolio 2035",
    "Distribution-connected Hydro": "Distributed hydro",
    "Kelkos/Lumbardhi Hydro Cascade": "Kelkos/Lumbardhi cascade",
}


def _plot_project(ax, p: Project, coords, label_override: str | None = None):
    xy = _project_xy(p, coords)
    if xy is None:
        return False
    marker, color = _technology_style(p.carrier)
    ax.scatter(
        [xy[0]], [xy[1]],
        s=_marker_size(p.capacity_mw),
        marker=marker,
        color=color,
        edgecolor="black",
        linewidth=0.45,
        zorder=7,
    )
    label = label_override or MAP_LABELS.get(p.name, p.name)
    if "proxy" in p.spatial_status and not label.endswith("†"):
        label = f"{label} †"
    cap = "" if p.capacity_mw is None else f" {p.capacity_mw:g} MW"
    if p.name in LABEL_OFFSETS:
        offset_key = p.name
    elif label in LABEL_OFFSETS:
        offset_key = label
    else:
        offset_key = p.map_site
    dx, dy = LABEL_OFFSETS.get(offset_key, (5, 5))
    ax.annotate(
        f"{label}{cap}",
        xy=xy,
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=6.8,
        ha="right" if dx < 0 else "left",
        va="bottom" if dy >= 0 else "top",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.70, pad=0.18),
        zorder=8,
    )
    return True

def plot_asset_location_map(year: int) -> None:
    scenario_figure_dir(year).mkdir(parents=True, exist_ok=True)
    s = SCENARIOS[year]
    coords = read_coords()
    lines = read_lines(coords)

    fig, ax = _new_map_figure(FIGSIZE_MAP)
    ax.set_facecolor("#ffffff")

    _plot_network_background(ax, coords, lines)

    # Thermal generation: one physical marker per plant, but labels list the
    # individual units (A3/A4/A5/B1/B2) active in the scenario.
    thermal_by_site = {}
    for u in s.thermal_units:
        thermal_by_site.setdefault(u.site, []).append(u)
    for site, units in thermal_by_site.items():
        cap = sum(u.capacity_mw for u in units)
        names = "+".join(u.short_name for u in units)
        p = Project(names, "lignite", cap, map_site=site)
        _plot_project(ax, p, coords, label_override=names)

    # Wind, solar, hydro, BESS and PSH. Every scenario asset is placed at a
    # substation coordinate; proxy placements remain visibly identified.
    unspatialized = []
    has_location_proxy = False
    for p in (*s.wind_projects, *s.solar_projects, *s.hydro_projects,
              *s.bess_projects, *s.psh_projects):
        has_location_proxy = has_location_proxy or "proxy" in p.spatial_status
        if p.spatial_status == "unspatialized":
            unspatialized.append(p)
            continue
        if not _plot_project(ax, p, coords):
            unspatialized.append(p)

    ax.set_xlim(*MAP_XLIM)
    ax.set_ylim(*MAP_YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude [°E]")
    ax.set_ylabel("Latitude [°N]")
    ax.set_title(f"PyPSA-Kosovo - Scenario {year} generation and transmission map")
    ax.grid(True, alpha=0.12, linewidth=0.4)

    line_legend = [
        Line2D([0], [0], color=COLORS["line_110"], lw=1.2, label="110 kV"),
        Line2D([0], [0], color=COLORS["line_220"], lw=1.8, label="220 kV"),
        Line2D([0], [0], color=COLORS["line_400"], lw=2.2, label="400 kV"),
    ]
    tech_legend = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS["B2"], markeredgecolor="black", label="Thermal units", markersize=7),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=COLORS["wind"], markeredgecolor="black", label="Wind", markersize=7),
        Line2D([0], [0], marker="h", color="none", markerfacecolor=COLORS["hydro"], markeredgecolor="black", label="Hydro", markersize=7),
    ]
    if s.solar_mw > 0:
        tech_legend.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["solar"], markeredgecolor="black", label="Solar PV", markersize=7))
    if s.bess_mw > 0:
        tech_legend.append(Line2D([0], [0], marker="D", color="none", markerfacecolor=COLORS["bess"], markeredgecolor="black", label="BESS", markersize=7))
    if s.psh_mw > 0:
        tech_legend.append(Line2D([0], [0], marker="P", color="none", markerfacecolor=COLORS["psh"], markeredgecolor="black", label="Pumped storage", markersize=7))
    leg1 = ax.legend(
        handles=line_legend, title="Transmission", loc="lower left",
        frameon=True, framealpha=0.96, facecolor="white", edgecolor="#666666",
        fontsize=LEGEND_FONT_SIZE, title_fontsize=LEGEND_TITLE_SIZE,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=tech_legend, title="Technology", loc="upper left",
        frameon=True, framealpha=0.96, facecolor="white", edgecolor="#666666",
        fontsize=LEGEND_FONT_SIZE, title_fontsize=LEGEND_TITLE_SIZE,
    )

    # Scenario totals / non-spatialized capacity panel.
    summary = [
        "Thermal operating ranges:",
        "  " + ", ".join(f"{u.short_name} {u.p_min_mw:g}-{u.p_max_mw:g} MW" for u in s.thermal_units),
        f"Wind: {s.wind_mw:g} MW",
        f"Hydro installed: {s.hydro_mw:g} MW",
    ]
    if s.solar_mw > 0:
        summary.append(f"Solar PV: {s.solar_mw:g} MW")
    if s.bess_mw > 0:
        summary.append(f"BESS: {s.bess_mw:g} MW / {s.bess_mwh:g} MWh")
    if s.psh_mw > 0:
        summary.append(f"Pumped storage: {s.psh_mw:g} MW installed")
    if has_location_proxy:
        summary.extend(["", "† Proxy substation; connection not confirmed."])
    if unspatialized:
        summary.append("")
        summary.append("Not spatialized:")
        for p in unspatialized:
            cap = "" if p.capacity_mw is None else f" {p.capacity_mw:g} MW"
            summary.append(f"• {p.name}{cap}")

    ax.text(
        0.985, 0.02,
        "\n".join(summary),
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="0.65", alpha=0.94),
        zorder=10,
    )

    fig.tight_layout()
    # The primary ``01_transmission_map`` is deliberately the detailed map:
    # every scenario generator/storage project is labelled at its mapped
    # substation.  ``02_asset_location_map`` is retained as an identical,
    # backward-compatible filename.
    for filename in ("01_transmission_map.png", "02_asset_location_map.png"):
        fig.savefig(
            scenario_figure_dir(year) / filename,
            dpi=DPI,
            bbox_inches="tight",
            facecolor="white",
        )
    fig.savefig(
        scenario_figure_dir(year) / "01_transmission_map.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

def _empty_site_mix() -> dict[str, dict[str, float]]:
    return {}


def _add_site_value(site_mix, site: str, carrier: str, value_mw: float) -> None:
    if value_mw <= 1e-9:
        return
    carrier_mix = site_mix.setdefault(site, {})
    carrier_mix[carrier] = carrier_mix.get(carrier, 0.0) + float(value_mw)


def _scenario_installed_mix(year: int):
    scenario = SCENARIOS[year]
    site_mix = _empty_site_mix()
    proxy_sites = set()

    for unit in scenario.thermal_units:
        _add_site_value(site_mix, unit.site, "lignite", unit.p_max_mw)

    for project in (
        *scenario.wind_projects, *scenario.solar_projects,
        *scenario.hydro_projects, *scenario.bess_projects,
        *scenario.psh_projects,
    ):
        if project.map_site is None or project.capacity_mw is None:
            continue
        _add_site_value(site_mix, project.map_site, project.carrier, project.capacity_mw)
        if "proxy" in project.spatial_status:
            proxy_sites.add(project.map_site)
    return site_mix, proxy_sites


def _pie_radius(total_mw: float) -> float:
    """Radius in map degrees; pie area scales approximately with MW."""
    return 0.012 + 0.0026 * math.sqrt(max(total_mw, 0.0))


def _draw_site_pie(ax, xy, carrier_mix) -> None:
    total = sum(carrier_mix.values())
    if total <= 0:
        return
    radius = _pie_radius(total)
    theta = 90.0
    for carrier in MAP_TECH_ORDER:
        value = float(carrier_mix.get(carrier, 0.0))
        if value <= 0:
            continue
        next_theta = theta + 360.0 * value / total
        ax.add_patch(Wedge(
            xy, radius, theta, next_theta,
            facecolor=MAP_TECH_COLORS[carrier], edgecolor="white",
            linewidth=0.65, alpha=0.96, zorder=7,
        ))
        theta = next_theta
    ax.add_patch(Circle(
        xy, radius, facecolor="none", edgecolor="#2f2f2f",
        linewidth=1.05, linestyle="-", zorder=8,
    ))


def _map_legends(ax, site_mix, *, value_label: str,
                 always_include_carriers: tuple[str, ...] = ()) -> None:
    active_carriers = [
        carrier for carrier in MAP_TECH_ORDER
        if (
            any(float(mix.get(carrier, 0.0)) > 0 for mix in site_mix.values())
            or carrier in always_include_carriers
        )
    ]
    tech_handles = [
        Patch(
            facecolor=MAP_TECH_COLORS[carrier], edgecolor="#222222",
            linewidth=0.75,
            label=MAP_TECH_LABELS[carrier],
        )
        for carrier in active_carriers
    ]
    legend_box = {
        "frameon": True,
        "framealpha": 0.96,
        "facecolor": "white",
        "edgecolor": "#666666",
        "fancybox": False,
    }
    tech_legend = ax.legend(
        handles=tech_handles, title="Technology", loc="upper left",
        bbox_to_anchor=(0.015, 0.985), borderaxespad=0.0,
        fontsize=LEGEND_FONT_SIZE, title_fontsize=LEGEND_TITLE_SIZE,
        handlelength=1.8, handleheight=1.15, labelspacing=0.60,
        **legend_box,
    )
    ax.add_artist(tech_legend)

    line_handles = [
        Line2D([0], [0], color=COLORS["line_110"], lw=1.0, label="110 kV"),
        Line2D([0], [0], color=COLORS["line_220"], lw=2.0, label="220 kV"),
        Line2D([0], [0], color=COLORS["line_400"], lw=3.0, label="400 kV"),
    ]
    line_legend = ax.legend(
        handles=line_handles, title="Transmission", loc="lower left",
        bbox_to_anchor=(0.015, 0.015), borderaxespad=0.0,
        fontsize=LEGEND_FONT_SIZE, title_fontsize=LEGEND_TITLE_SIZE,
        **legend_box,
    )
    ax.add_artist(line_legend)

    max_total = max((sum(mix.values()) for mix in site_mix.values()), default=0.0)
    candidates = [25, 50, 100, 250, 500, 750]
    references = [value for value in candidates if value <= max_total * 1.05]
    if not references:
        references = [max(1, int(round(max_total)))]
    references = references[-3:]
    size_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", color="none",
            markerfacecolor="#9eb9d7", markeredgecolor="#496a8f",
            markersize=3.5 + 0.42 * math.sqrt(value),
            label=f"{value:g} MW",
        )
        for value in references
    ]
    ax.legend(
        handles=size_handles, title=value_label, loc="lower right",
        bbox_to_anchor=(0.985, 0.015), borderaxespad=0.0,
        fontsize=LEGEND_FONT_SIZE, title_fontsize=LEGEND_TITLE_SIZE,
        labelspacing=0.85,
        **legend_box,
    )


def _style_geographic_axes(ax, title: str) -> None:
    if ccrs is not None and hasattr(ax, "set_extent"):
        ax.set_extent([*MAP_XLIM, *MAP_YLIM], crs=ccrs.PlateCarree())
    else:
        ax.set_xlim(*MAP_XLIM)
        ax.set_ylim(*MAP_YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#ffffff")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=TITLE_FONT_SIZE, pad=11)
    for spine in ax.spines.values():
        spine.set_color("#777777")
        spine.set_linewidth(0.8)


def _plot_site_mix_map(
    year: int,
    site_mix,
    proxy_sites,
    *,
    title: str,
    output_names: tuple[str, ...],
    value_label: str,
    force_manual_pies: bool = False,
    manual_offsets: dict[str, tuple[float, float]] | None = None,
    manual_site_labels: dict[str, str] | None = None,
    manual_label_offsets: dict[str, tuple[float, float]] | None = None,
    always_include_carriers: tuple[str, ...] = (),
) -> None:
    scenario_figure_dir(year).mkdir(parents=True, exist_ok=True)
    coords = read_coords()
    lines = read_lines(coords)
    fig, ax = _new_map_figure(FIGSIZE_MAP)
    plotted_with_pypsa = _plot_network_background(
        ax, coords, lines, site_mix=None if force_manual_pies else site_mix
    )

    # PyPSA draws multi-index bus-size Series as generator pies.  The fallback
    # keeps the same solid-ring visual when PyPSA is not installed.
    if not plotted_with_pypsa or force_manual_pies:
        for site, carrier_mix in site_mix.items():
            if site not in coords:
                logger.warning("Map site %s has no coordinate and was omitted.", site)
                continue
            xy = coords[site]
            dx, dy = (manual_offsets or {}).get(site, (0.0, 0.0))
            display_xy = (xy[0] + dx, xy[1] + dy)
            if dx or dy:
                ax.plot(
                    [xy[0], display_xy[0]], [xy[1], display_xy[1]],
                    color="#4a4a4a", linewidth=0.65, linestyle="--",
                    alpha=0.75, zorder=5,
                )
            _draw_site_pie(ax, display_xy, carrier_mix)
            if manual_site_labels and site in manual_site_labels:
                ax.annotate(
                    manual_site_labels[site], xy=display_xy,
                    xytext=(manual_label_offsets or {}).get(site, (0, -12)),
                    textcoords="offset points", ha="center", va="top",
                    fontsize=7.7, color="#222222", zorder=10,
                )

    _style_geographic_axes(ax, title)
    # Keep every framed legend inside the geographic plotting panel.
    ax.set_position([0.035, 0.045, 0.93, 0.90])
    _map_legends(
        ax, site_mix, value_label=value_label,
        always_include_carriers=always_include_carriers,
    )
    for output_name in output_names:
        fig.savefig(
            scenario_figure_dir(year) / output_name,
            dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.12,
        )
    plt.close(fig)


def plot_installed_capacity_map(year: int) -> None:
    """Create a PyPSA-Korea-style installed-capacity map for one scenario."""
    site_mix, proxy_sites = _scenario_installed_mix(year)
    _plot_site_mix_map(
        year, site_mix, proxy_sites,
        title=f"PyPSA-Kosovo - Scenario {year} installed capacity",
        output_names=("01_installed_capacity_map.png",),
        value_label="Installed power",
    )


def plot_network_infrastructure_map() -> None:
    """Create the common Kosovo network-infrastructure map."""
    comparison_figure_dir().mkdir(parents=True, exist_ok=True)
    coords = read_coords()
    lines = read_lines(coords)
    fig, ax = _new_map_figure((9.0, 8.7))
    _plot_network_background(ax, coords, lines)
    domestic = [(x, y) for site, (x, y) in coords.items() if not site.startswith("X")]
    ax.scatter(
        [point[0] for point in domestic], [point[1] for point in domestic],
        s=14, color="#1458b3", edgecolor="white", linewidth=0.35, zorder=5,
    )
    _style_geographic_axes(ax, "PyPSA-Kosovo transmission network infrastructure")
    # Name each external terminal once.  This documents the complete set of
    # four 400 kV and two 220 kV interconnectors without cluttering scenario
    # generation maps.
    cross_border_sites = sorted({
        site
        for _, row in lines.loc[lines["cross_border"]].iterrows()
        for site in (row["site0"], row["site1"])
        if site.startswith("X")
    })
    for site in cross_border_sites:
        if site not in coords:
            continue
        x, y = coords[site]
        ax.scatter(x, y, s=26, color="#ffffff", edgecolor="#202020",
                   linewidth=0.7, zorder=7)
        ax.annotate(
            INTERCONNECTOR_LABELS.get(site, site), xy=(x, y),
            xytext=INTERCONNECTOR_LABEL_OFFSETS.get(site, (7, 7)),
            textcoords="offset points", fontsize=9.0, color="#1d1d1d",
            arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.45},
            zorder=8,
        )
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="none", color="#1458b3", label="Substation"),
            Line2D([0], [0], color=COLORS["line_110"], lw=1.0, label="110 kV"),
            Line2D([0], [0], color=COLORS["line_220"], lw=2.0, label="220 kV"),
            Line2D([0], [0], color=COLORS["line_400"], lw=3.0, label="400 kV"),
        ],
        loc="upper left", frameon=True, framealpha=0.96,
        facecolor="white", edgecolor="#666666",
        fontsize=LEGEND_FONT_SIZE, title_fontsize=LEGEND_TITLE_SIZE,
    )
    fig.tight_layout()
    fig.savefig(
        comparison_figure_dir() / "05_network_infrastructure_map.png",
        dpi=DPI, bbox_inches="tight", facecolor="white",
    )
    plt.close(fig)


def _interactive_map_payload(coords, lines):
    """Return inline GeoJSON/data used by the interactive Kosovo map."""
    with KOSOVO_BORDER_FILE.open("r", encoding="utf-8") as handle:
        boundary = json.load(handle)

    line_features = []
    for number, (_, row) in enumerate(lines.iterrows(), start=1):
        voltage = int(row["voltage_kv"])
        rating = float(row["s_nom_mva"]) if pd.notna(row["s_nom_mva"]) else None
        line_features.append({
            "type": "Feature",
            "properties": {
                "name": f"KOSTT line {number:03d}",
                "voltage_kv": voltage,
                "rating_mva": rating,
                "color": {
                    110: [116, 126, 136, 210],
                    220: [55, 104, 158, 225],
                    400: [201, 43, 43, 235],
                }[voltage],
                "width": {110: 1.15, 220: 2.05, 400: 3.15}[voltage],
            },
            "geometry": {
                "type": "LineString",
                "coordinates": [coords[row["site0"]], coords[row["site1"]]],
            },
        })

    substations = []
    for site, (longitude, latitude) in sorted(coords.items()):
        connected = lines.loc[
            (lines.site0 == site) | (lines.site1 == site), "voltage_kv"
        ]
        substations.append({
            "name": site,
            "coordinates": [float(longitude), float(latitude)],
            "voltage_kv": int(connected.max()) if len(connected) else 110,
            "cross_border": site.startswith("X"),
        })
    return boundary, {"type": "FeatureCollection", "features": line_features}, substations


def _write_deckgl_fallback(output_path, coords, lines) -> None:
    """Write a dependency-light MapLibre/deck.gl GeoJsonLayer map."""
    boundary, line_geojson, substations = _interactive_map_payload(coords, lines)
    template = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PyPSA-Kosovo interactive transmission map</title>
  <link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet">
  <script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
  <script src="https://unpkg.com/deck.gl@9.1.14/dist.min.js"></script>
  <style>
    html, body, #map { width: 100%; height: 100%; margin: 0; }
    body { font-family: Arial, sans-serif; }
    .map-key { position: absolute; z-index: 5; left: 12px; bottom: 28px;
      padding: 10px 12px; background: rgba(255,255,255,.93); color: #263442;
      border: 1px solid #b7c0c7; border-radius: 4px; font-size: 12px; }
    .map-key strong { display: block; margin-bottom: 6px; }
    .key-row { display: flex; align-items: center; gap: 7px; margin: 4px 0; }
    .key-line { width: 28px; height: 0; border-top-style: solid; }
  </style>
</head>
<body>
  <div id="map" aria-label="Interactive Kosovo transmission map"></div>
  <div class="map-key"><strong>Transmission</strong>
    <div class="key-row"><span class="key-line" style="border-top-width:1px;border-color:#747e88"></span>110 kV</div>
    <div class="key-row"><span class="key-line" style="border-top-width:2px;border-color:#37689e"></span>220 kV</div>
    <div class="key-row"><span class="key-line" style="border-top-width:3px;border-color:#c92b2b"></span>400 kV</div>
    <div class="key-row"><span style="width:8px;height:8px;border-radius:50%;background:#1458b3"></span>Substation</div>
  </div>
  <script>
    const boundary = __BOUNDARY__;
    const transmission = __LINES__;
    const substations = __SUBSTATIONS__;
    const map = new maplibregl.Map({
      container: "map",
      style: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
      center: [20.91, 42.63],
      zoom: 8.15,
      minZoom: 6.5,
      maxZoom: 13
    });
    map.addControl(new maplibregl.NavigationControl(), "top-right");
    const layers = [
      new deck.GeoJsonLayer({
        id: "kosovo-boundary",
        data: boundary,
        filled: true,
        stroked: true,
        getFillColor: [245, 248, 250, 34],
        getLineColor: [79, 91, 101, 245],
        getLineWidth: 2,
        lineWidthUnits: "pixels",
        pickable: false
      }),
      new deck.GeoJsonLayer({
        id: "kostt-lines",
        data: transmission,
        filled: false,
        stroked: true,
        getLineColor: feature => feature.properties.color,
        getLineWidth: feature => feature.properties.width,
        lineWidthUnits: "pixels",
        lineWidthMinPixels: 1,
        pickable: true
      }),
      new deck.ScatterplotLayer({
        id: "kostt-substations",
        data: substations,
        getPosition: item => item.coordinates,
        getRadius: item => item.cross_border ? 4.0 : 5.2,
        radiusUnits: "pixels",
        getFillColor: [20, 88, 179, 235],
        getLineColor: [255, 255, 255, 245],
        lineWidthUnits: "pixels",
        getLineWidth: 0.8,
        stroked: true,
        pickable: true
      })
    ];
    const overlay = new deck.MapboxOverlay({
      interleaved: true,
      layers: layers,
      getTooltip: ({object, layer}) => {
        if (!object || !layer) return null;
        if (layer.id === "kostt-substations") {
          return object.name + " | " + object.voltage_kv + " kV";
        }
        if (object.properties) {
          return object.properties.name + " | " + object.properties.voltage_kv + " kV";
        }
        return null;
      }
    });
    map.addControl(overlay);
  </script>
</body>
</html>
"""
    document = (
        template
        .replace("__BOUNDARY__", json.dumps(boundary, separators=(",", ":")))
        .replace("__LINES__", json.dumps(line_geojson, separators=(",", ":")))
        .replace("__SUBSTATIONS__", json.dumps(substations, separators=(",", ":")))
    )
    output_path.write_text(document, encoding="utf-8")


def export_interactive_kosovo_map() -> None:
    """Export the official PyPSA interactive-map workflow with Kosovo GeoJSON."""
    comparison_figure_dir().mkdir(parents=True, exist_ok=True)
    output_path = comparison_figure_dir() / "06_interactive_kosovo_network_map.html"
    coords = read_coords()
    lines = read_lines(coords)

    if pypsa is not None and pdk is not None:
        try:
            network = _build_pypsa_map_network(coords, lines)
            line_colors, line_widths = _pypsa_line_styles(network, lines)
            deck = network.explore(
                view_state={
                    "longitude": 20.91,
                    "latitude": 42.63,
                    "zoom": 8.15,
                    "pitch": 0,
                    "bearing": 0,
                },
                map_style="light",
                geomap=True,
                geomap_resolution="10m",
                bus_size=12.0,
                bus_color=COLORS["substation"],
                line_color=line_colors,
                line_width=line_widths,
                bus_columns=["v_nom"],
                line_columns=["voltage_kv", "s_nom"],
                tooltip=True,
            )
            with KOSOVO_BORDER_FILE.open("r", encoding="utf-8") as handle:
                boundary = json.load(handle)
            boundary_layer = pdk.Layer(
                "GeoJsonLayer",
                id="kosovo-boundary",
                data=boundary,
                filled=True,
                stroked=True,
                get_fill_color=[245, 248, 250, 34],
                get_line_color=[79, 91, 101, 245],
                get_line_width=2,
                line_width_units="pixels",
                pickable=False,
            )
            deck.layers = [boundary_layer, *list(deck.layers)]
            deck.to_html(str(output_path), offline=True)
            return
        except Exception as exc:  # pragma: no cover - optional interactive stack
            logger.warning("PyPSA interactive map failed; using deck.gl fallback: %s", exc)

    _write_deckgl_fallback(output_path, coords, lines)


def _annual_dispatch_mix(year: int, network):
    """Return solved annual mean output grouped by map site and technology."""
    scenario = SCENARIOS[year]
    site_mix = _empty_site_mix()
    proxy_sites = {
        project.map_site
        for project in (
            *scenario.wind_projects, *scenario.solar_projects,
            *scenario.hydro_projects, *scenario.bess_projects,
            *scenario.psh_projects,
        )
        if project.map_site is not None and "proxy" in project.spatial_status
    }

    generator_dispatch = network.generators_t.p
    for unit in scenario.thermal_units:
        if unit.name in generator_dispatch.columns:
            _add_site_value(site_mix, unit.site, "lignite", generator_dispatch[unit.name].mean())
    for project in (*scenario.wind_projects, *scenario.solar_projects):
        if project.map_site and project.name in generator_dispatch.columns:
            _add_site_value(
                site_mix, project.map_site, project.carrier,
                generator_dispatch[project.name].mean(),
            )

    if "Hydro Aggregate" in generator_dispatch.columns and scenario.hydro_mw > 0:
        hydro_mean = float(generator_dispatch["Hydro Aggregate"].mean())
        for project in scenario.hydro_projects:
            share = float(project.capacity_mw or 0.0) / scenario.hydro_mw
            if project.map_site:
                _add_site_value(site_mix, project.map_site, "hydro", hydro_mean * share)

    link_dispatch = network.links_t.p1
    for project in scenario.bess_projects:
        link = f"{project.name} Discharge"
        if project.map_site and link in link_dispatch.columns:
            _add_site_value(site_mix, project.map_site, "bess", -link_dispatch[link].mean())
    if scenario.psh_projects and "PSHP Turbine" in link_dispatch.columns:
        project = scenario.psh_projects[0]
        if project.map_site:
            _add_site_value(site_mix, project.map_site, "psh", -link_dispatch["PSHP Turbine"].mean())

    return site_mix, proxy_sites


def plot_annual_dispatch_map(year: int, network) -> None:
    """Map solved annual mean dispatch using node-level technology pies."""
    site_mix, proxy_sites = _annual_dispatch_mix(year, network)

    _plot_site_mix_map(
        year, site_mix, proxy_sites,
        title=f"PyPSA-Kosovo - Scenario {year} annual mean dispatch",
        output_names=("03_annual_dispatch_map.png",),
        value_label="Mean output",
        # Kosova A and B are geographically close.  Separate only their map
        # symbols and retain leader lines to the actual mapped substations so
        # their individual lignite contributions remain legible.
        force_manual_pies=True,
        manual_offsets={
            "TC Kosova A": (-0.052, -0.052),
            "TC Kosova B": (0.052, 0.052),
        },
        always_include_carriers=("psh",) if SCENARIOS[year].psh_mw > 0 else (),
    )


def plot_scenario_map(year: int) -> None:
    """Backward-compatible entry point for the primary scenario map."""
    plot_installed_capacity_map(year)


def plot_all_maps() -> None:
    plot_network_infrastructure_map()
    export_interactive_kosovo_map()
    for year in (2025, 2030, 2035):
        plot_installed_capacity_map(year)
        plot_asset_location_map(year)
