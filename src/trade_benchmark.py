"""ERO observations and explicitly conditional trade-energy envelopes."""
import pandas as pd
from .config import ROOT, LOAD_MULTIPLIERS

ERO_IMPORT_MWH = 1964475.0
ERO_EXPORT_MWH = 376876.0
ERO_IMPORT_CONTRACT_MWH = 1959892.0
ERO_EXPORT_CONTRACT_MWH = 367369.0


def monthly_benchmark(year):
    """Keep source observations separate from reconciled model benchmarks.

    The printed monthly imports sum to 1,964,673 MWh, 198 MWh above the
    reported annual total. Preserve the printed rows; proportionally reconcile
    only the derived import benchmark to the published annual control total.
    Monthly exports sum exactly to the reported annual export total.
    """
    d = pd.read_csv(ROOT / 'data/economics/ero_2025_monthly_trade.csv').set_index('Month')
    scale = LOAD_MULTIPLIERS[year]
    d['Scenario'] = year
    d['Load_multiplier'] = scale
    d['Import_benchmark_MWh'] = (d.Import_total_reported_MWh *
                                ERO_IMPORT_MWH / d.Import_total_reported_MWh.sum() * scale)
    d['Export_benchmark_MWh'] = d.Export_total_MWh * scale
    return d


def period_export_budgets(year, snapshots, a):
    """Pro-rate monthly budgets only for separately solved partial months."""
    ref = monthly_benchmark(year)
    idx = pd.DatetimeIndex(snapshots)
    rows = []
    for month in sorted(set(idx.month)):
        selected = idx[idx.month == month]
        fraction = len(selected) / (selected[0].days_in_month * 24)
        rows.append({'Month': month, 'Hours': len(selected),
                     'Budget_MWh': float(ref.loc[month, 'Export_benchmark_MWh']) *
                     fraction * a.get('trade_budget_multiplier', 1.0)})
    return pd.DataFrame(rows).set_index('Month')


def add_trade_constraints(n):
    a = n.meta.get('economics_assumptions', {})
    if a.get('export_energy_policy') != 'ero_monthly_scaled' or 'Export' not in n.generators.index:
        return
    p = n.model.variables['Generator-p']
    dim = next(d for d in p.dims if d != 'snapshot')
    budgets = period_export_budgets(n.meta['scenario_year'], n.snapshots, a)
    if a.get('daily_export_budgets'):
        for i,date in enumerate(sorted(set(n.snapshots.date))):
            sns=n.snapshots[n.snapshots.date==date]
            budget=period_export_budgets(n.meta['scenario_year'],sns,a).Budget_MWh.sum()
            n.model.add_constraints(p.sel({dim:'Export','snapshot':sns}).sum()<=budget,name=f'ERO-daily-export-{i}')
        return
    override = n.meta.get('export_budget_mwh')  # rolling horizon: what is left of each month's budget
    if override is not None:
        budgets = budgets.assign(Budget_MWh=[float(override[int(m)]) for m in budgets.index])
    for month, row in budgets.iterrows():
        snapshots = n.snapshots[n.snapshots.month == month]
        n.model.add_constraints(
            p.sel({dim: 'Export', 'snapshot': snapshots}).sum() <= row.Budget_MWh,
            name=f'ERO-export-energy-month-{month:02d}')


def trade_comparison(year, d, a):
    ref = monthly_benchmark(year)
    budgets = period_export_budgets(year, d.index, a)
    actual = d[['Import_MW', 'Export_MW']].groupby(d.index.month).sum()
    out = ref.join(actual).join(budgets)
    out['Import_difference_MWh'] = out.Import_MW - out.Import_benchmark_MWh
    out['Export_difference_MWh'] = out.Export_MW - out.Export_benchmark_MWh
    out['Export_budget_violation_MWh'] = (out.Export_MW - out.Budget_MWh).clip(lower=0)
    return out
