"""Fixed storage investment accounting; no double charge for input electricity."""
import pandas as pd
from .config import ROOT
from .scenarios import SCENARIOS


def annuity(rate, lifetime):
    if rate < 0 or lifetime <= 0:
        raise ValueError('Discount rate must be nonnegative and lifetime positive.')
    return 1 / lifetime if rate == 0 else rate / (1 - (1 + rate) ** (-lifetime))


def storage_fixed_costs(year, a, rate=None):
    """Costs in 2025 EUR. Battery power+energy CAPEX counted once each.

    Battery inverter FOM applies to inverter investment only as defined by
    technology-data. Separate cell FOM is unavailable there and assumed zero.
    PHS uses the complete per-kW plant benchmark, not an added reservoir cost.
    """
    s = SCENARIOS[year]
    rate = a['storage_discount_rate'] if rate is None else rate
    costs = pd.read_csv(ROOT/'data/economics/technology_data_2025_source.csv', index_col=[0, 1])
    specs = [('BESS', 'battery inverter', s.bess_mw * 1000, 'kW'),
             ('BESS', 'battery storage', s.bess_mwh * 1000, 'kWh'),
             ('PSH', 'PHS', s.psh_mw * 1000, 'kWel')]
    rows = []
    for technology, key, capacity, unit in specs:
        capital = costs.loc[(key, 'investment')]
        if capital['unit'] != 'EUR/' + unit:
            raise ValueError(f'Unexpected investment cost unit for {key}')
        investment = float(capital['value']) * capacity
        life = float(costs.loc[(key, 'lifetime'), 'value'])
        fom = float(costs.loc[(key, 'FOM'), 'value']) if (key, 'FOM') in costs.index else 0.
        annualized = investment * annuity(rate, life)
        rows.append(dict(Scenario=year, Technology=technology, Component=key,
                         Capacity=capacity, Capacity_unit=unit, Discount_rate=rate,
                         Investment_EUR_per_unit=float(capital['value']), Lifetime_years=life,
                         FOM_pct_per_year=fom, Investment_EUR=investment,
                         Annualized_investment_EUR=annualized, Fixed_OM_EUR=investment*fom/100,
                         Annual_fixed_cost_EUR=annualized+investment*fom/100,
                         Source=capital['source']))
    return pd.DataFrame(rows)


def storage_metrics(year, d, a):
    fixed = storage_fixed_costs(year, a).groupby('Technology').sum(numeric_only=True)
    s = SCENARIOS[year]
    result = {}
    for tech, charge, discharge, energy in [('BESS', 'BESS_Charge_MW', 'BESS_Discharge_MW', s.bess_mwh),
                                           ('PSH', 'PSH_Pump_MW', 'PSH_Discharge_MW', None)]:
        result[f'{tech}_Charge_GWh'] = d[charge].sum()/1000
        result[f'{tech}_Discharge_GWh'] = d[discharge].sum()/1000
        result[f'{tech}_Discharge_over_Demand_pct'] = 100*d[discharge].sum()/d.Load_MW.sum()
        for field in ['Annualized_investment_EUR', 'Fixed_OM_EUR', 'Annual_fixed_cost_EUR']:
            result[f'{tech}_{field.replace("_EUR", "_MEUR")}'] = fixed.loc[tech, field]/1e6 * len(d)/8760
        if energy:
            result['BESS_Equivalent_full_cycles'] = d[discharge].sum()/energy
    result['Storage_Fixed_Cost_MEUR'] = sum(result[f'{t}_Annual_fixed_cost_MEUR'] for t in ('BESS','PSH'))
    result['Operating_plus_Storage_Fixed_Cost_MEUR'] = d.Net_Variable_Cost_EUR.sum()/1e6 + result['Storage_Fixed_Cost_MEUR']
    return result
