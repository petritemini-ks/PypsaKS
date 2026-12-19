"""Total system cost: optimised operating cost plus annualised investment and fixed O&M.

Dispatch is optimised at fixed capacities, so these fixed costs are added after
the solve and do not change it. They make the three portfolios comparable in
money: capacity already installed in 2025 is treated as sunk (fixed O&M only);
capacity added after 2025 carries annualised investment as well. Decommissioning
of retired lignite units and grid reinforcement are not included.
"""
import pandas as pd
from .config import ROOT
from .scenarios import SCENARIOS
from .storage_economics import annuity

BASE_YEAR = 2025
# (label, key in the technology cost table, capacity attribute of a Scenario)
GENERATION = (('Lignite', 'lignite', 'coal_mw'), ('Wind', 'onwind', 'wind_mw'),
              ('Solar', 'solar-utility', 'solar_mw'), ('Hydro', 'ror', 'hydro_mw'))


def generation_fixed_costs(year, a, rate=None):
    """One row per generation technology, in 2025 EUR per year."""
    rate = a.get('system_discount_rate', a['storage_discount_rate']) if rate is None else rate
    costs = pd.read_csv(ROOT/'data/economics/technology_data_2025_source.csv', index_col=[0, 1])
    rows = []
    for label, key, attribute in GENERATION:
        capacity = float(getattr(SCENARIOS[year], attribute))
        existing = min(capacity, float(getattr(SCENARIOS[BASE_YEAR], attribute)))
        added = capacity - existing
        unit = costs.loc[(key, 'investment'), 'unit']
        if not unit.startswith('EUR/kW'):
            raise ValueError(f'Unexpected investment cost unit for {key}: {unit}')
        investment = float(costs.loc[(key, 'investment'), 'value']) * 1000  # EUR/MW
        life = float(costs.loc[(key, 'lifetime'), 'value'])
        fom = float(costs.loc[(key, 'FOM'), 'value']) / 100
        rows.append(dict(Scenario=year, Technology=label, Capacity_MW=capacity,
                         Existing_2025_MW=existing, Added_after_2025_MW=added,
                         Investment_EUR_per_MW=investment, Lifetime_years=life,
                         FOM_share_per_year=fom, Discount_rate=rate,
                         Annualized_investment_EUR=added * investment * annuity(rate, life),
                         Fixed_OM_EUR=capacity * investment * fom,
                         Source=costs.loc[(key, 'investment'), 'source']))
    table = pd.DataFrame(rows)
    table['Annual_fixed_cost_EUR'] = table.Annualized_investment_EUR + table.Fixed_OM_EUR
    return table


def system_cost_metrics(year, row, a, hours):
    """Columns added to a case summary. `row` already holds operating and storage costs."""
    share = hours / 8760
    table = generation_fixed_costs(year, a)
    result = {}
    for _, item in table.iterrows():
        result[f'{item.Technology}_Fixed_Cost_MEUR'] = item.Annual_fixed_cost_EUR / 1e6 * share
    result['Generation_Annualized_Investment_MEUR'] = table.Annualized_investment_EUR.sum() / 1e6 * share
    result['Generation_Fixed_OM_MEUR'] = table.Fixed_OM_EUR.sum() / 1e6 * share
    result['System_Fixed_Cost_MEUR'] = (result['Generation_Annualized_Investment_MEUR']
                                        + result['Generation_Fixed_OM_MEUR'] + row['Storage_Fixed_Cost_MEUR'])
    result['Total_System_Cost_MEUR'] = row['Net_Variable_Cost_MEUR'] + result['System_Fixed_Cost_MEUR']
    # The unserved-demand penalty is a model price, not money paid: report without it too.
    result['Total_System_Cost_excl_Unserved_Penalty_MEUR'] = result['Total_System_Cost_MEUR'] - row['Unserved_Cost_MEUR']
    demand = row['Demand_GWh'] * 1000
    result['Total_System_Cost_per_Demand_EUR_per_MWh'] = (
        result['Total_System_Cost_excl_Unserved_Penalty_MEUR'] * 1e6 / demand if demand else float('nan'))
    return result


def abatement_table(rows):
    """Cost of avoided domestic CO2 against the 2025 case with the same carbon price.

    `rows` are annual case summaries (dicts or a DataFrame). Emissions are direct
    domestic emissions; emissions embodied in imports are not counted, so the
    import columns are shown beside the result.
    """
    data = pd.DataFrame(rows).copy()
    if 'Carbon_Price_EUR_per_t' not in data:
        data['Carbon_Price_EUR_per_t'] = 0.
    keep = ['Carbon_Price_EUR_per_t', 'Scenario', 'Demand_GWh', 'Lignite_GWh', 'Renewable_GWh', 'Import_GWh',
            'Export_GWh', 'Direct_CO2_Mt', 'Net_Variable_Cost_MEUR', 'Carbon_Cost_MEUR', 'Start_Up_Cost_MEUR',
            'Unserved_Cost_MEUR', 'System_Fixed_Cost_MEUR', 'Total_System_Cost_MEUR',
            'Total_System_Cost_excl_Unserved_Penalty_MEUR', 'Total_System_Cost_per_Demand_EUR_per_MWh']
    data = data.reindex(columns=keep).astype(float).sort_values(['Carbon_Price_EUR_per_t', 'Scenario']).reset_index(drop=True)
    # A carbon payment is a transfer inside the country, not a resource cost.
    data['Resource_Cost_MEUR'] = data.Total_System_Cost_excl_Unserved_Penalty_MEUR - data.Carbon_Cost_MEUR
    data['Avoided_CO2_Mt_vs_2025'] = float('nan'); data['Abatement_Cost_EUR_per_t'] = float('nan')
    for price, group in data.groupby('Carbon_Price_EUR_per_t'):
        base = group[group.Scenario.eq(BASE_YEAR)]
        if base.empty:
            continue
        base = base.iloc[0]
        for index, item in group.iterrows():
            avoided = base.Direct_CO2_Mt - item.Direct_CO2_Mt
            data.loc[index, 'Avoided_CO2_Mt_vs_2025'] = avoided
            if item.Scenario != BASE_YEAR and avoided > 1e-9:
                data.loc[index, 'Abatement_Cost_EUR_per_t'] = (item.Resource_Cost_MEUR - base.Resource_Cost_MEUR) / avoided
    return data
