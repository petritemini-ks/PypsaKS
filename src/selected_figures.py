"""The user's existing figure types from new results; the seasonal renewables figure is replaced by the full-year lignite heat map."""
from pathlib import Path
import json
import pandas as pd
from . import combined_plots as cp
from .publication_plots import scenario_comparison, daily_profiles, inventory_file
from .addition_plots import read_hourly
from .improved_figures import annual_operation
from .annual_outputs import outcome_distributions, associations, export_annual_tables


def run(out, n):
    out = Path(out); folder = out/'main_figures'; folder.mkdir(parents=True, exist_ok=True)
    items = []; frames = {}
    for year in (2025, 2030, 2035):
        for period in ('annual', 'summer', 'winter'):
            mode = 'off' if year == 2025 else 'v2g'
            frames[year, period] = read_hourly(
                out/'scenarios_with_vehicles'/str(year)/mode/period/'hourly.csv.gz',
                require_vehicles=year > 2025)
    base = out/'monte_carlo'; data = pd.read_csv(base/'results.csv')
    shortages = export_annual_tables(base, data, n)
    study = out/'paper_studies'
    if json.loads((study/'study_manifest.json').read_text())['status'] != 'completed':
        raise ValueError('Participation study is incomplete')
    with cp.plt.rc_context(cp.STYLE):
        scenario_comparison(frames, folder, items, True)
        cp.seasonal_dispatch(frames, 'v2g', folder/'02_seasonal_dispatch', items)
        annual_operation(frames, folder/'03_annual_lignite_operation', items)
        daily_profiles(study, pd.read_csv(study/'effects.csv'), folder, items)
        outcome_distributions(data, n, folder, items)
        cp.monte_carlo(base, n, folder, items, annual=True, renewables_only=True)
        associations(data, n, shortages, folder, items)
        cp.thermal_grid(frames, 'v2g', folder/'08_thermal_unit_operation', items)
    if len(items) != 8:
        raise RuntimeError('Expected exactly eight main figures')
    for number, item in enumerate(items, 1):
        item['figure_number'] = number
        if not Path(item['path']).with_suffix('.png').is_file():
            raise RuntimeError('Missing selected figure: '+item['path'])
    inventory_file(out, 'main', items)
    print('[FIGURES] Eight selected main figures saved; convergence is separate supplementary output.', flush=True)
