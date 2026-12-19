"""Full-year solve as a chain of short windows (rolling horizon).

With start-up cost, minimum up/down times and a load-following cost, one
8,760-hour unit-commitment problem does not converge in practical time or
memory. Each window is solved with the unchanged two-stage method of
`solve_with_priority`; only the first `keep_days` are kept, the remaining
look-ahead days are discarded and solved again in the next window. The state
passed on is: stored energy (battery, pumped hydro, EV fleet), the output of
each lignite unit in the last kept hour, and how long it has been on or off.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT = dict(keep_days=7, lookahead_days=1)
LONG_AGO = 10_000  # hours; "on/off since before the horizon"


def settings(n):
    value = (n.meta.get('operation') or {}).get('annual_horizon')
    if not value:
        return None
    out = {**DEFAULT, **value}
    for key in ('keep_days', 'lookahead_days'):
        if int(out[key]) != out[key] or out[key] < (1 if key == 'keep_days' else 0):
            raise ValueError(f'Invalid annual_horizon {key}')
    return out


def applicable(n):
    """Windows are valid only without constraints that tie the whole year together."""
    op = n.meta.get('operation') or {}
    return (settings(n) is not None and op.get('import_energy_cap_mwh') is None
            and op.get('emissions_cap_t') is None
            and np.allclose(n.snapshot_weightings.objective, 1) and len(n.snapshots) % 24 == 0)


def windows(snapshots, keep_days, lookahead_days):
    """(solved snapshots, kept snapshots) per window; the last window keeps everything."""
    days = len(snapshots)//24; out = []; start = 0
    while start < days:
        last = start + keep_days + lookahead_days >= days
        end = days if last else start + keep_days + lookahead_days
        kept_end = days if last else start + keep_days
        out.append((snapshots[start*24:end*24], snapshots[start*24:kept_end*24]))
        start = kept_end
    return out


def _run_length(status):
    """Hours the unit has been in its final state at the end of `status`."""
    values = (status.to_numpy() > .5); final = values[-1]; hours = 0
    for value in values[::-1]:
        if value != final: break
        hours += 1
    return bool(final), hours


def solve_annual_rolling(n, directory, *, priority=False, cost_mip_gap=1e-3):
    from .economics import solve_with_priority
    from .pypsa_compat import release_solver_model, assemble_monthly_results
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    s = settings(n); plan = windows(n.snapshots, int(s['keep_days']), int(s['lookahead_days']))
    lignite = n.generators.index[n.generators.carrier.eq('lignite') & n.generators.committable]
    terminal = {**{name: float(row.e_initial) for name, row in n.stores.iterrows()},
                **(n.meta.get('terminal_energy') or {})}
    energy = {name: float(row.e_initial) for name, row in n.stores.iterrows()}
    history = {u: None for u in lignite}  # (on, hours, power) after the last kept hour
    parts, audits = [], []
    a = n.meta.get('economics_assumptions', {})
    budget = None
    if (a.get('export_energy_policy') == 'ero_monthly_scaled' and 'Export' in n.generators.index
            and not a.get('daily_export_budgets')):
        from .trade_benchmark import period_export_budgets
        full = period_export_budgets(n.meta['scenario_year'], n.snapshots, a).Budget_MWh
        budget = {int(m): float(v) for m, v in full.items()}; exported = {m: 0. for m in budget}
    for i, (solved, kept) in enumerate(plan):
        part = n.copy(snapshots=solved)
        part.meta['terminal_energy'] = dict(terminal)
        part.meta['kept_hours'] = len(kept)
        for name, value in energy.items():
            part.stores.loc[name, 'e_initial'] = value
        if i:
            part.meta['previous_thermal_power'] = {u: history[u][2] for u in lignite}
            for u in lignite:
                on, hours, _ = history[u]
                part.generators.loc[u, 'up_time_before'] = hours if on else 0
                part.generators.loc[u, 'down_time_before'] = 0 if on else hours
        if budget is not None:
            # Each month's remaining export budget is shared pro rata over its remaining hours.
            share = {}
            for month in sorted(set(solved.month)):
                here = int((solved.month == month).sum())
                left = int(((n.snapshots.month == month) & (n.snapshots >= solved[0])).sum())
                share[int(month)] = max(0., budget[int(month)]-exported[int(month)])*here/left
            part.meta['export_budget_mwh'] = share
        audit = solve_with_priority(part, directory/f'window_{i+1:02d}', priority=priority, cost_mip_gap=cost_mip_gap)
        release_solver_model(part)
        if budget is not None:
            sent = part.generators_t.p['Export'].loc[kept]
            for month, value in sent.groupby(sent.index.month).sum().items():
                exported[int(month)] += float(value)
        for name in energy:
            energy[name] = float(part.stores_t.e[name].loc[kept[-1]])
        for u in lignite:
            status = part.generators_t.status[u].loc[kept]
            on, hours = _run_length(status)
            if hours == len(kept) and i:  # unchanged through the window: continue the earlier count
                previous_on, previous_hours, _ = history[u]
                if previous_on == on: hours = min(LONG_AGO, hours + previous_hours)
            elif hours == len(kept):
                hours = LONG_AGO
            history[u] = (on, hours, float(part.generators_t.p[u].loc[kept[-1]]))
        if len(kept) < len(solved):  # drop the look-ahead hours
            part.set_snapshots(kept)
        parts.append(part); audits.append(audit)
        print(f'  Annual window {i+1}/{len(plan)} solved ({len(solved)//24} days, {len(kept)//24} kept)', flush=True)
    assemble_monthly_results(n, parts)
    n.meta['rolling_horizon'] = dict(keep_days=int(s['keep_days']), lookahead_days=int(s['lookahead_days']), windows=len(plan))
    common = {k: v for k, v in audits[0].items() if k.endswith('_target') or k.endswith('_tolerance')
              or k in ('solver_threads_per_worker', 'solver_io_api', 'solver_parallel', 'priority_metric', 'priority_tolerance_MWh')}
    report = dict(common, renewable_priority=priority,
                  final_renewable_MWh=sum(a['final_renewable_MWh'] for a in audits) if len(plan) == 1 else None,
                  optimal_renewable_MWh=None,
                  decomposition=f"rolling horizon: {len(plan)} windows, {s['keep_days']} days kept, {s['lookahead_days']} look-ahead; "
                                "storage energy, EV energy, lignite output and on/off duration carried between windows",
                  cost_solver_relative_gap_target=cost_mip_gap,
                  adequacy_solver_relative_gap_target=1e-6,
                  solver_threads_per_worker=audits[0].get('solver_threads_per_worker'),
                  minimum_domestic_unserved_MWh=float(n.generators_t.p['Unserved Demand'].sum()) if 'Unserved Demand' in n.generators.index else None,
                  stages=[dict(stage, window=k+1) for k, a in enumerate(audits) for stage in a['stages']])
    (directory/'solver_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if os.environ.get('KOSOVO_KEEP_WINDOW_FILES') != '1':
        # 52 folders of solver logs per case add up to hundreds of thousands of
        # files in a large study; the audit above keeps every stage's record.
        for k in range(len(plan)):
            shutil.rmtree(directory/f'window_{k+1:02d}', ignore_errors=True)
    return report
