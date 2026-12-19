"""Improved figures drawn from the same optimization results as the eight main figures.

Nothing here changes the dispatch model or the eight release figures. Every
value comes from the solved hourly dispatch (hourly.csv.gz), the Monte Carlo
results table, or the measured 2025 inputs. Data sources for each figure are
listed in data/sources/figure_sources.csv and printed under the figure.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from . import combined_plots as cp
from .config import COLORS
from .scenarios import SCENARIOS

YEARS = (2025, 2030, 2035)
MONTHS = list('JFMAMJJASOND')
DIVERGING = LinearSegmentedColormap.from_list(
    'blue_grey_red', ['#1f4e9c', '#7fa6dc', '#efefef', '#e58a7a', '#a3201d'])
SEQUENTIAL = 'viridis'  # purple = low output, yellow = full output; readable in greyscale and for colour-blind readers


def residual_load(d):
    """Demand left after wind, solar and hydro dispatch [MW]."""
    return d.Load_MW - d.Wind_MW - d.Solar_MW - d.Hydro_MW


def monthly_gwh(series):
    return series.groupby(series.index.month).sum().reindex(range(1, 13), fill_value=0.) / 1000


def system_overview(frames, path, inventory):
    """Capacities and what they imply for the lignite fleet (new Fig. 1 data panels)."""
    fig, axes = cp.plt.subplots(1, 3, figsize=(16, 6))
    ax = axes[0]; bottom = np.zeros(3)
    for label, attr, key in [('Lignite', 'coal_mw', 'B2'), ('Hydro', 'hydro_mw', 'hydro'), ('Wind', 'wind_mw', 'wind'),
                             ('Solar PV', 'solar_mw', 'solar'), ('Battery', 'bess_mw', 'bess'), ('Pumped hydro', 'psh_mw', 'psh')]:
        v = np.array([float(getattr(SCENARIOS[y], attr)) for y in YEARS])
        ax.bar(range(3), v, bottom=bottom, width=.62, color=COLORS[key], label=label, edgecolor='white', linewidth=.8)
        bottom += v
    ax.set_xticks(range(3), [str(y) for y in YEARS]); ax.set_ylabel('Installed capacity [MW]')
    cp.panel(ax, 0, 'Capacity portfolios')
    for i, (title, values) in enumerate([('Residual load duration', residual_load), ('Lignite output duration', lambda d: d.Lignite_MW)], 1):
        ax = axes[i]
        for y in YEARS:
            v = np.sort(values(frames[y, 'annual']).to_numpy(dtype=float))[::-1]
            ax.plot(np.arange(1, len(v) + 1), v, color=cp.YEAR_COLORS[y], lw=1.4, label=str(y))
        ax.axhline(0, color='.4', lw=.7); ax.set_xlabel('Hours of the year'); ax.set_ylabel('Power [MW]')
        cp.panel(ax, i, title)
    cp.export(fig, path, inventory, 'System overview: capacities, residual load and lignite operation',
              'Residual load = demand minus dispatched wind, solar and hydro. Curves are sorted hourly values of the annual optimization.')


def validation_and_balance(frames, measured_lignite, path, inventory):
    """2025 model against measurement, then absolute annual balances (improved Fig. 2)."""
    fig, axes = cp.plt.subplots(2, 2, figsize=(15, 11)); table = []
    ax = axes[0, 0]; model = monthly_gwh(frames[2025, 'annual'].Lignite_MW); x = np.arange(12)
    measured = monthly_gwh(pd.Series(np.asarray(measured_lignite, dtype=float), index=frames[2025, 'annual'].index))
    ax.bar(x - .2, measured.to_numpy(), .38, color='#4d4d4d', label='Measured 2025 (ENTSO-E)')
    ax.bar(x + .2, model.to_numpy(), .38, color='#b5b5b5', label='Model 2025')
    ax.set_xticks(x, MONTHS); ax.set_ylabel('Lignite generation [GWh/month]')
    ax.text(.02, .04, f'Annual: measured {measured.sum():,.0f} GWh, model {model.sum():,.0f} GWh',
            transform=ax.transAxes, fontsize=9)
    cp.panel(ax, 0, '2025 lignite: model and measurement')
    for m in range(12):
        table.append(dict(Panel='validation', Scenario=2025, Item=MONTHS[m] + f'{m + 1:02d}',
                          Measured_GWh=measured.iloc[m], Model_GWh=model.iloc[m]))
    ax = axes[0, 1]; bottom = np.zeros(3)
    supply = [('Lignite', 'Lignite_MW', COLORS['B2']), ('Hydro', 'Hydro_MW', COLORS['hydro']), ('Wind', 'Wind_MW', COLORS['wind']),
              ('Solar PV', 'Solar_MW', COLORS['solar']), ('Imports', 'Import_MW', COLORS['import'])]
    for label, column, color in supply:
        v = np.array([frames[y, 'annual'][column].sum() / 1000 for y in YEARS])
        ax.bar(range(3), v, bottom=bottom, width=.62, color=color, label=label, edgecolor='white', linewidth=.8); bottom += v
        table += [dict(Panel='balance', Scenario=y, Item=label, Model_GWh=z) for y, z in zip(YEARS, v)]
    exports = np.array([frames[y, 'annual'].Export_MW.sum() / 1000 for y in YEARS])
    curtailed = np.array([sum(frames[y, 'annual'][t + '_Curtailment_MW'].sum() for t in ('Wind', 'Solar', 'Hydro')) / 1000 for y in YEARS])
    ax.bar(range(3), -exports, width=.62, color='#164E63', label='Exports (−)', edgecolor='white', linewidth=.8)
    ax.bar(range(3), -curtailed, bottom=-exports, width=.62, color='#c9c9c9', label='Curtailed (−)', edgecolor='white', linewidth=.8)
    table += [dict(Panel='balance', Scenario=y, Item='Exports', Model_GWh=z) for y, z in zip(YEARS, exports)]
    table += [dict(Panel='balance', Scenario=y, Item='Curtailed', Model_GWh=z) for y, z in zip(YEARS, curtailed)]
    ax.axhline(0, color='.4', lw=.7); ax.set_xticks(range(3), [str(y) for y in YEARS]); ax.set_ylabel('Energy [GWh/year]')
    cp.panel(ax, 1, 'Annual energy balance')
    for i, (column, scale, label, title) in enumerate([('Net_Variable_Cost_EUR', 1e6, 'Net variable cost [million EUR/year]', 'Net variable cost'),
                                                       ('CO2_t', 1e3, 'Direct domestic CO₂ [kt/year]', 'Direct domestic CO₂')], 2):
        ax = axes.flat[i]; v = [frames[y, 'annual'][column].sum() / scale for y in YEARS]
        ax.bar(range(3), v, width=.62, color=[cp.YEAR_COLORS[y] for y in YEARS])
        for x_, z in enumerate(v):
            ax.annotate(f'{z:,.1f}', (x_, z), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=10)
        ax.axhline(0, color='.4', lw=.7); ax.set_xticks(range(3), [str(y) for y in YEARS]); ax.set_ylabel(label)
        ax.set_ylim(min(0., min(v)) * 1.18, max(max(v), .01) * 1.18)
        cp.panel(ax, i, title)
        table += [dict(Panel=title, Scenario=y, Item=label, Value=z) for y, z in zip(YEARS, v)]
    cp.export(fig, path, inventory, 'Validation and absolute annual results',
              'a: measured lignite is a reference series, not a model input. b–d: absolute values of the annual optimization. Variable cost excludes investment.')
    pd.DataFrame(table).to_csv(Path(path).with_suffix('.csv'), index=False)


def annual_operation(frames, path, inventory):
    """All 8,760 hours of lignite dispatch per portfolio (replacement for the two-week renewables figure)."""
    # The colour scale has its own grid column so the shared layout routine can place it.
    fig = cp.plt.figure(figsize=(15, 12)); grid = fig.add_gridspec(3, 2, width_ratios=[60, 1])
    axes = [fig.add_subplot(grid[i, 0]) for i in range(3)]; scale_axis = fig.add_subplot(grid[0:3, 1])
    top = max(float(SCENARIOS[y].coal_mw) for y in YEARS); image = None
    for i, y in enumerate(YEARS):
        ax = axes[i]; d = frames[y, 'annual']; v = d.Lignite_MW.to_numpy(dtype=float)
        if len(v) != 8760:
            raise ValueError('Annual operation figure requires 8,760 hourly values')
        image = ax.imshow(v.reshape(365, 24).T, aspect='auto', origin='lower', cmap=SEQUENTIAL, vmin=0, vmax=top,
                          extent=[0, 365, 0, 24], interpolation='nearest')
        short = d.Unserved_Demand_MW.to_numpy(dtype=float).reshape(365, 24).T > 1e-6
        rows, cols = np.nonzero(short)
        if len(rows): ax.scatter(cols + .5, rows + .5, s=7, color='#D00000', label='Hour with unserved demand')
        starts = pd.date_range('2025-01-01', periods=12, freq='MS').dayofyear - 1
        ax.set_xticks(starts + 15, MONTHS); ax.set_yticks([0, 6, 12, 18, 24]); ax.set_ylabel('Hour of day')
        ax.set_title(f'{cp.panel_letter(i)}) {y} — lignite dispatch, {float(SCENARIOS[y].coal_mw):g} MW installed', loc='left', pad=9)
    bar = fig.colorbar(image, cax=scale_axis); bar.set_label('Lignite output of the whole fleet [MW]')
    # Say in words what the ends of the scale mean.
    scale_axis.text(.5, -.02, 'all units off', transform=scale_axis.transAxes, ha='center', va='top', fontsize=8)
    scale_axis.text(.5, 1.02, 'all units at\nfull output', transform=scale_axis.transAxes, ha='center', va='bottom', fontsize=8)
    cp.export(fig, path, inventory, 'Full-year operation of the lignite fleet',
              'a–c: every hour of the annual optimization; columns are days, rows are hours of the day. All colours are lignite output of the whole fleet: purple = off, blue and green = part load, yellow = full output.')


def correlation_significance(data, n, path, inventory):
    """Spearman heat maps with non-significant cells greyed, plus the change between years (improved Fig. 8)."""
    from scipy import stats
    from .annual_sampling import INPUT_NAMES, INPUT_KEYS
    from .publication_plots import correlation_values
    outcomes = ['Net_Variable_Cost_MEUR', 'Import_GWh', 'Renewable_Curtailment_MWh', 'Unserved_Energy_MWh', 'EV_Charge_GWh', 'EV_Discharge_GWh']
    labels = ['Cost', 'Imports', 'Curtailment', 'Unserved energy', 'EV charging', 'V2G discharge']
    values = {}; records = []
    for year in (2030, 2035):
        g = data[data.Scenario.eq(year)].sort_values('Draw').reset_index(drop=True)
        values[year] = correlation_values(g[INPUT_KEYS], g[outcomes])
    with np.errstate(divide='ignore', invalid='ignore'):
        p = {y: 2 * stats.t.sf(np.abs(r) * np.sqrt((n - 2) / (1 - r ** 2)), n - 2) for y, r in values.items()}
    fig, axes = cp.plt.subplots(1, 4, figsize=(21, 8), gridspec_kw=dict(width_ratios=[1, 1, 1, .04])); image = None
    panels = [(2030, values[2030], p[2030]), (2035, values[2035], p[2035]), ('Change 2035 − 2030', values[2035] - values[2030], None)]
    for i, (name, r, pv) in enumerate(panels):  # axes[3] is the colour scale
        ax = axes[i]; shown = np.ma.masked_invalid(r if pv is None else np.where(pv < .05, r, np.nan))
        cmap = DIVERGING.copy(); cmap.set_bad('#eeeeee')
        image = ax.imshow(shown, vmin=-1, vmax=1, cmap=cmap, aspect='auto')
        for a in range(r.shape[0]):
            for b in range(r.shape[1]):
                v = r[a, b]; significant = pv is None or (np.isfinite(pv[a, b]) and pv[a, b] < .05)
                text = 'n.a.' if not np.isfinite(v) else (f'{v:+.2f}' if pv is None else f'{v:.2f}')
                ax.text(b, a, text, ha='center', va='center', fontsize=10,
                        color='.55' if not significant or not np.isfinite(v) else ('white' if abs(v) > .65 else 'black'))
                if pv is not None:
                    records.append(dict(Scenario=name, N=n, Input=INPUT_NAMES[a], Outcome=labels[b], Spearman=v,
                                        P_value=pv[a, b], Significant_at_5pct=bool(significant and np.isfinite(v))))
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha='right')
        ax.set_yticks(range(len(INPUT_NAMES)), INPUT_NAMES if i == 0 else [''] * len(INPUT_NAMES))
        ax.set_title(f'{cp.panel_letter(i)}) {name}' + ('' if pv is None else f' (N = {n})'), loc='left', pad=9)
    fig.colorbar(image, cax=axes[3]).set_label('Spearman rank correlation')
    cp.export(fig, path, inventory, 'Input–outcome rank correlations with significance',
              'Grey cells and grey numbers: not significant at 5% (two-sided t approximation). Associations, not causal effects.',
              [Patch(facecolor='#eeeeee', label='Not significant')], ['Not significant'])
    pd.DataFrame(records).to_csv(Path(path).with_suffix('.csv'), index=False)


def run(out, n, frames, data):
    """Write the improved figures beside the eight main ones; return their inventory."""
    from .data_io import read_all
    folder = Path(out) / 'improved_figures'; folder.mkdir(parents=True, exist_ok=True); items = []
    measured = read_all()['Coal_Historical_MW'].to_numpy()
    with cp.plt.rc_context(cp.STYLE):
        system_overview(frames, folder / '01_system_overview', items)
        validation_and_balance(frames, measured, folder / '02_validation_and_balance', items)
        annual_operation(frames, folder / '05_annual_operation', items)
        correlation_significance(data, n, folder / '08_correlation_significance', items)
    print(f'[FIGURES] {len(items)} improved figures saved in {folder.name}.', flush=True)
    return items
