"""2025 check against the regulator's unit data (ERO Annual Report 2025).

The report gives monthly gross generation and annual working hours per lignite
unit, not hourly availability. A unit's available hours in a month are taken as
its monthly energy divided by its own average output while running (annual
energy / working hours), so the calendar reproduces the reported working hours.
Where inside a month a unit was off is not reported: the off block is placed
next to an adjoining month in which the unit was mostly off, otherwise at the
end of the month. This is a reconstruction for validation, not measured data.
"""
import numpy as np
import pandas as pd
from .config import ROOT

FOLDER = ROOT / 'data' / 'validation'
UNITS = ('Kosova A3', 'Kosova A4', 'Kosova A5', 'Kosova B1', 'Kosova B2')
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']


def reported_generation():
    return pd.read_csv(FOLDER / 'ero_2025_unit_generation.csv', index_col=0)


def reported_operation():
    return pd.read_csv(FOLDER / 'ero_2025_unit_operation.csv', index_col=0)


def monthly_available_share():
    """Share of each month's hours in which each unit ran, from reported energy."""
    energy = reported_generation(); hours = reported_operation().Working_hours
    month_hours = pd.Series(pd.date_range('2025-01-01', periods=8760, freq='h').month).value_counts().sort_index()
    share = pd.DataFrame(index=MONTHS, columns=list(UNITS), dtype=float)
    for unit in UNITS:
        running_mw = energy.loc[unit + ' gross', 'Total'] * 1000 / hours[unit]
        for k, month in enumerate(MONTHS):
            share.loc[month, unit] = min(1., energy.loc[unit + ' gross', month] * 1000 / running_mw / month_hours[k + 1])
    return share


def availability_calendar(index):
    """Hourly 0/1 availability per unit for the given 2025 hourly index."""
    index = pd.DatetimeIndex(index); share = monthly_available_share()
    calendar = pd.DataFrame(1., index=index, columns=list(UNITS))
    for unit in UNITS:
        values = share[unit].to_numpy()
        for k in range(12):
            hours = index[index.month == k + 1]
            off = int(round((1 - values[k]) * len(hours)))
            if off <= 0:
                continue
            before = values[k - 1] if k > 0 else 1.; after = values[k + 1] if k < 11 else 1.
            block = hours[:off] if before < after and before < .5 else hours[-off:]
            calendar.loc[block, unit] = 0.
    return calendar


def apply_calendar(n, year):
    """Limit unit availability in a 2025 network to the reconstructed calendar."""
    if year != 2025:
        raise ValueError('The ERO availability calendar describes 2025 only.')
    calendar = availability_calendar(n.snapshots)
    for unit in UNITS:
        if unit in n.generators.index:
            n.generators_t.p_max_pu[unit] = calendar[unit].to_numpy()
    n.meta['sampled_thermal_availability'] = True
    n.meta['availability_calendar'] = 'ERO Annual Report 2025, Tab. 6.6 and 6.9 (reconstructed)'
    return calendar


def comparison(hourly, measured_lignite=None):
    """Model against reported 2025 values. `hourly` is a solved 2025 dispatch table."""
    energy = reported_generation(); month = pd.DatetimeIndex(hourly.index).month
    model = hourly.Lignite_MW.groupby(month).sum() / 1000
    gross = energy.loc[[u + ' gross' for u in UNITS], MONTHS].sum().to_numpy()
    net = energy.loc[['TPP A threshold', 'TPP B threshold'], MONTHS].sum().to_numpy()
    table = pd.DataFrame(dict(Month=MONTHS, Model_lignite_GWh=model.to_numpy(),
                              ERO_lignite_net_GWh=net, ERO_lignite_gross_GWh=gross))
    if measured_lignite is not None:
        table['Measured_hourly_lignite_GWh'] = pd.Series(np.asarray(measured_lignite, float)).groupby(month.to_numpy()).sum().to_numpy() / 1000
    total = table.drop(columns='Month').sum(); total['Month'] = 'Year'
    table = pd.concat([table, total.to_frame().T], ignore_index=True)
    table['Model_minus_ERO_net_pct'] = 100 * (table.Model_lignite_GWh.astype(float) / table.ERO_lignite_net_GWh.astype(float) - 1)
    return table


def unit_hours(hourly):
    """Hours online per unit in the model beside the reported working hours."""
    reported = reported_operation()
    rows = []
    for unit in UNITS:
        column = unit.replace(' ', '_') + '_MW'
        online = int((hourly[column] > 1e-6).sum()) if column in hourly else None
        rows.append(dict(Unit=unit, Model_online_hours=online, ERO_working_hours=int(reported.Working_hours[unit]),
                         ERO_total_interruptions=int(reported.Total_interruptions[unit])))
    return pd.DataFrame(rows)
