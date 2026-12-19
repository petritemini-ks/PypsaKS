"""Fixed-capacity operational extensions; all new numeric defaults are assumptions."""
import copy
import json
import numpy as np
import pandas as pd
import xarray as xr
from .config import ROOT

DEFAULT_OPERATION = ROOT / 'data/operation.json'


def read_operation(path=DEFAULT_OPERATION):
    c = json.loads(path.read_text(encoding='utf-8'))
    validate_operation(c)
    return c


def validate_operation(c):
    renewable_gap = c.get('renewable_mip_gap', 1e-6)
    if not np.isfinite(renewable_gap) or not 0 <= renewable_gap <= .001:
        raise ValueError('Renewable relative MIP gap must be between 0 and 0.001')
    if c['storage_mode'] not in ('optimized', 'scheduled', 'off'):
        raise ValueError('storage_mode must be optimized, scheduled or off')
    if not isinstance(c['disabled_storage'],list) or any(t not in ('battery','psh') for t in c['disabled_storage']):
        raise ValueError('disabled_storage must list battery and/or psh')
    if not isinstance(c['force_thermal_online_summer'],bool):
        raise ValueError('force_thermal_online_summer must be a boolean')
    for tech in ('battery', 'psh'):
        s = c[tech]
        for k in ('charge_efficiency', 'discharge_efficiency'):
            if not np.isfinite(s[k]) or not 0 < s[k] <= 1:
                raise ValueError(f'Invalid {tech} {k}')
        if not 0 <= s['initial_soc'] <= 1 or not 0 <= s['standing_loss'] < 1:
            raise ValueError(f'Invalid {tech} SOC/loss')
    multiplier = c['battery'].get('energy_capacity_multiplier', 1.)
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('Battery energy-capacity multiplier must be positive')
    limit = c.get('solver_time_limit_seconds')
    if limit is not None and (not np.isfinite(limit) or limit <= 0):
        raise ValueError('Solver time limit must be positive')
    if c['battery']['charging_source'] not in ('solar', 'grid'):
        raise ValueError('Unknown battery charging source')
    for k in ('working_energy_mwh', 'pump_power_mw'):
        if not np.isfinite(c['psh'][k]) or c['psh'][k] <= 0:
            raise ValueError(f'Invalid PSHP {k}')
    for k in ('import_energy_cap_mwh', 'emissions_cap_t'):
        if c.get(k) is not None and (not np.isfinite(c[k]) or c[k] < 0):
            raise ValueError(f'Invalid {k}')
    for unit, values in c['thermal_units'].items():
        if unit not in ('Kosova A3','Kosova A4','Kosova A5','Kosova B1','Kosova B2'):
            raise ValueError(f'Unknown thermal unit {unit}')
        for k, value in values.items():
            if k not in ('ramp_limit_up', 'ramp_limit_down', 'start_up_cost',
                         'shut_down_cost', 'min_up_time', 'min_down_time', 'load_following_cost'):
                raise ValueError(f'Unsupported thermal setting {unit}/{k}')
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'Invalid thermal setting {unit}/{k}')
            if k.startswith('ramp') and value > 1:
                raise ValueError('Ramp limits are fractions of nominal capacity per hour')
            if k in ('min_up_time', 'min_down_time') and int(value) != value:
                raise ValueError('Minimum up/down times must be integer hours')


def configure_operation(n, c, a):
    c = copy.deepcopy(c)
    validate_operation(c)
    n.meta['operation'] = c
    n.meta['flexible_storage'] = c['storage_mode'] == 'optimized'
    n.meta['storage_pairs'] = []
    for unit, values in c['thermal_units'].items():
        if unit in n.generators.index:
            for key, value in values.items():
                n.generators.loc[unit, key] = value
            # A unit is taken to have been running long enough before the first
            # hour, so a minimum up time never forces it through an outage that
            # begins in the opening hours. Rolling windows set their own history.
            if values.get('min_up_time') and not n.meta.get('previous_thermal_power'):
                n.generators.loc[unit, 'up_time_before'] = max(
                    int(n.generators.loc[unit, 'up_time_before']), int(values['min_up_time']))
    for store, row in n.stores.iterrows():
        tech = row.carrier
        if tech not in ('battery', 'psh'):
            continue
        charge = store.removesuffix(' Store') + ' Charge' if tech == 'battery' else 'PSHP Pump'
        discharge = store.removesuffix(' Store') + ' Discharge' if tech == 'battery' else 'PSHP Turbine'
        if c['storage_mode'] == 'off' or tech in c['disabled_storage']:
            for link in (charge, discharge):
                n.links_t.p_min_pu[link] = 0.
                n.links_t.p_max_pu[link] = 0.
            n.stores.loc[store, 'e_initial'] = 0.
            continue
        if c['storage_mode'] == 'scheduled':
            continue  # Explicit inherited lossless benchmark, never mislabeled optimized.
        s = c[tech]
        if tech == 'battery':
            n.stores.loc[store, 'e_nom'] *= s.get('energy_capacity_multiplier', 1.)
        if tech == 'psh':
            n.stores.loc[store, 'e_nom'] = s['working_energy_mwh']
            n.links.loc[charge, 'p_nom'] = s['pump_power_mw']
        if tech == 'battery' and s['charging_source'] == 'grid':
            n.links.loc[charge, 'bus0'] = 'Kosovo'
        n.stores.loc[store, ['e_initial', 'e_cyclic', 'standing_loss']] = [
            n.stores.loc[store, 'e_nom'] * s['initial_soc'], False, s['standing_loss']]
        # Discharge nameplate is grid-delivered MW, whereas Link p0 is battery-side.
        n.links.loc[discharge, 'p_nom'] /= s['discharge_efficiency']
        for link, efficiency in ((charge, s['charge_efficiency']), (discharge, s['discharge_efficiency'])):
            n.links.loc[link, 'efficiency'] = efficiency
            n.links_t.p_min_pu[link] = 0.
            n.links_t.p_max_pu[link] = 1.
        rate = a['bess_vom_eur_per_mwh_discharge' if tech == 'battery' else 'psh_vom_eur_per_mwh_discharge']
        n.links.loc[discharge, 'marginal_cost'] = rate * s['discharge_efficiency']
        n.meta['storage_pairs'].append(dict(store=store, charge=charge, discharge=discharge))
    # Load shedding must be endogenous when storage, EVs or import limits change.
    if 'Unserved Demand' in n.generators.index:
        n.remove('Generator', 'Unserved Demand')
    if 'unserved_demand' not in n.carriers.index:
        n.add('Carrier', 'unserved_demand')
    load = n.loads_t.p_set['Kosovo Load']
    n.add('Generator', 'Unserved Demand', bus='Kosovo', carrier='unserved_demand',
          p_nom=float(load.max()), p_max_pu=load/load.max(),
          marginal_cost=a['unserved_demand_penalty_eur_per_mwh'])


def add_operation_constraints(n):
    c = n.meta.get('operation')
    if not c:
        return
    m = n.model
    for i, pair in enumerate(n.meta['storage_pairs']):
        p = m.variables['Link-p']; dim = next(d for d in p.dims if d != 'snapshot')
        e = m.variables['Store-e']; ed = next(d for d in e.dims if d != 'snapshot')
        # Underscores keep auxiliary variables outside PyPSA Component-attribute parsing.
        u = m.add_variables(binary=True, coords=[pd.Index(n.snapshots, name='snapshot')], name=f'storage_direction_{i}')
        ch, dis = pair['charge'], pair['discharge']
        m.add_constraints(p.sel({dim: ch}) <= n.links.loc[ch, 'p_nom']*u, name=f'Storage-charge-{i}')
        m.add_constraints(p.sel({dim: dis}) + n.links.loc[dis, 'p_nom']*u <= n.links.loc[dis, 'p_nom'], name=f'Storage-discharge-{i}')
        terminal = n.meta.get('terminal_energy', {}).get(pair['store'], n.stores.loc[pair['store'], 'e_initial'])
        m.add_constraints(e.sel({ed: pair['store'], 'snapshot': n.snapshots[-1]}) == terminal, name=f'Storage-terminal-{i}')
    # Eliminate equivalent commitments only for genuinely interchangeable units.
    # No ordering is imposed with outages, intertemporal parameters or unequal
    # costs/emissions/minimum outputs. Larger units can carry a smaller one's
    # identical output, so this does not remove any attainable system outcome.
    from .pypsa_compat import dense_attribute
    units=n.generators[n.generators.committable & n.generators.carrier.eq('lignite')]
    av=dense_attribute(n,'Generator','p_max_pu')
    for i,(name,row) in enumerate(units.iterrows()):
        if any(row[k]!=0 for k in ('start_up_cost','shut_down_cost','min_up_time','min_down_time')):
            continue
        if any(pd.notna(row[k]) for k in ('ramp_limit_up','ramp_limit_down')):
            continue
        if n.meta.get('previous_thermal_power'):continue
        for other,r in units.iloc[i+1:].iterrows():
            if any(r[k]!=0 for k in ('start_up_cost','shut_down_cost','min_up_time','min_down_time')):continue
            if any(pd.notna(r[k]) for k in ('ramp_limit_up','ramp_limit_down')):continue
            if not np.allclose(av[name],av[other]):continue
            if not np.isclose(row.marginal_cost,r.marginal_cost) or not np.isclose(row.emission_factor_t_per_mwh,r.emission_factor_t_per_mwh):continue
            if not np.isclose(row.p_min_pu*row.p_nom,r.p_min_pu*r.p_nom):continue
            large,small=(name,other) if row.p_nom>=r.p_nom else (other,name)
            status=m.variables['Generator-status'];sd=next(d for d in status.dims if d!='snapshot')
            m.add_constraints(status.sel({sd:small})<=status.sel({sd:large}),name='Equivalent-commitment-'+small+'-'+large)
    p = m.variables['Generator-p']; dim = next(d for d in p.dims if d != 'snapshot')
    add_load_following_cost(n, m, p, dim)
    # Continue ramp constraints across rolling-window boundaries. A start/stop
    # receives the same full-nameplate allowance as PyPSA's default transition.
    for name, previous in n.meta.get('previous_thermal_power', {}).items():
        first=p.sel({dim:name,'snapshot':n.snapshots[0]})
        nom=n.generators.loc[name,'p_nom']
        status=m.variables['Generator-status']; sd=next(d for d in status.dims if d!='snapshot')
        on=status.sel({sd:name,'snapshot':n.snapshots[0]})
        up=n.generators.loc[name,'ramp_limit_up'];down=n.generators.loc[name,'ramp_limit_down']
        was_on=n.generators.loc[name,'up_time_before']>0
        if np.isfinite(up):
            m.add_constraints(first-previous<=nom*up+nom*(not was_on),name='Boundary-ramp-up-'+name)
        if np.isfinite(down):
            m.add_constraints(previous-first+nom*on<=nom*down+nom,name='Boundary-ramp-down-'+name)
    if c.get('import_energy_cap_mwh') is not None:
        m.add_constraints(p.sel({dim: 'Import'}).sum() <= c['import_energy_cap_mwh'], name='Import-energy-cap')
    if c.get('emissions_cap_t') is not None:
        names = n.generators.index[n.generators.carrier.eq('lignite')]
        rates = xr.DataArray(n.generators.loc[names, 'emission_factor_t_per_mwh'].to_numpy(), coords={dim:names}, dims=dim)
        m.add_constraints((p.sel({dim:names})*rates).sum() <= c['emissions_cap_t'], name='Domestic-emissions-cap')


LOAD_FOLLOWING_VARIABLE = 'thermal_output_change'


def load_following_rates(n):
    """EUR per MW of hourly output change for each lignite unit that has one."""
    if 'load_following_cost' not in n.generators.columns:
        return pd.Series(dtype=float)
    rates = pd.to_numeric(n.generators['load_following_cost'], errors='coerce').fillna(0.)
    return rates[rates > 0]


def add_load_following_cost(n, m, p, dim):
    """Wear cost of changing the output of a running unit (NREL 2012, load-following cost).

    change[t] >= |p[t] - p[t-1]|, and the hour of a start or a stop is excluded
    because that transition already carries the start-up cost.
    """
    rates = load_following_rates(n)
    if rates.empty or len(n.snapshots) < 2:
        return
    names = pd.Index(rates.index, name=dim); later = n.snapshots[1:]
    change = m.add_variables(lower=0, coords=[pd.Index(n.snapshots, name='snapshot'), names],
                             name=LOAD_FOLLOWING_VARIABLE)
    now = p.sel({dim: names, 'snapshot': later})
    before = p.sel({dim: names}).shift(snapshot=1).sel(snapshot=later)
    nominal = xr.DataArray(n.generators.loc[names, 'p_nom'].to_numpy(dtype=float), coords={dim: names}, dims=dim)
    rise, fall = now - before, before - now
    if 'Generator-start_up' in m.variables and 'Generator-shut_down' in m.variables:
        start = m.variables['Generator-start_up']; stop = m.variables['Generator-shut_down']
        sd = next(d for d in start.dims if d != 'snapshot')
        committed = [u for u in names if u in start.coords[sd].values]
        if committed:
            rise = rise - (start.sel({sd: committed, 'snapshot': later}) * nominal.sel({dim: committed})).rename({sd: dim}) if sd != dim else rise - start.sel({sd: committed, 'snapshot': later}) * nominal.sel({dim: committed})
            fall = fall - (stop.sel({sd: committed, 'snapshot': later}) * nominal.sel({dim: committed})).rename({sd: dim}) if sd != dim else fall - stop.sel({sd: committed, 'snapshot': later}) * nominal.sel({dim: committed})
    first = n.snapshots[0]
    for unit, previous in (n.meta.get('previous_thermal_power') or {}).items():
        if unit not in names or not n.generators.loc[unit, 'up_time_before'] > 0:
            continue  # off before the window: a rise is a start and carries the start-up cost
        allowance = 0
        if 'Generator-shut_down' in m.variables:
            stop = m.variables['Generator-shut_down']; sd = next(d for d in stop.dims if d != 'snapshot')
            if unit in stop.coords[sd].values:
                allowance = stop.sel({sd: unit, 'snapshot': first})*float(n.generators.loc[unit, 'p_nom'])
        here = p.sel({dim: unit, 'snapshot': first}); cost = change.sel({dim: unit, 'snapshot': first})
        m.add_constraints(cost - here >= -previous, name='Load-following-boundary-up-'+unit)
        m.add_constraints(cost + here + allowance >= previous, name='Load-following-boundary-down-'+unit)
    m.add_constraints(change.sel(snapshot=later) - rise >= 0, name='Load-following-up')
    m.add_constraints(change.sel(snapshot=later) - fall >= 0, name='Load-following-down')
    price = xr.DataArray(rates.to_numpy(dtype=float), coords={dim: names}, dims=dim)
    m.add_objective(m.objective.expression + (change * price).sum(), overwrite=True)


def load_following_cost_series(n):
    """Hourly load-following cost in EUR from the solved dispatch; zero when not used.

    A change counts when the unit is on in both hours, which is exactly what the
    model charges: the hour of a start or a stop carries the start-up cost instead.
    """
    rates = load_following_rates(n)
    out = pd.Series(0., index=n.snapshots)
    if rates.empty or n.generators_t.p.empty:
        return out
    status = getattr(n.generators_t, 'status', pd.DataFrame())
    before = n.meta.get('first_hour_thermal_power') or {}
    for unit, rate in rates.items():
        p = n.generators_t.p[unit]
        change = p.diff().abs()
        change.iloc[0] = abs(p.iloc[0]-before[unit]) if unit in before else 0.
        if unit in status:
            on = status[unit] > .5
            previous_on = on.shift(1); previous_on.iloc[0] = bool(n.generators.loc[unit, 'up_time_before'] > 0)
            change = change.where(on & previous_on.astype(bool), 0.)
        out = out.add(change*rate, fill_value=0.)
    return out


def storage_loss_expression(n):
    if not n.meta.get('storage_pairs'):
        return 0.
    names = [g[k] for g in n.meta['storage_pairs'] for k in ('charge', 'discharge')]
    p = n.model.variables['Link-p']; dim = next(d for d in p.dims if d != 'snapshot')
    rates = xr.DataArray(1-n.links.loc[names,'efficiency'].to_numpy(), coords={dim:names}, dims=dim)
    result = (p.sel({dim:names})*rates).sum()
    e = n.model.variables['Store-e']; ed = next(d for d in e.dims if d != 'snapshot')
    for g in n.meta['storage_pairs']:
        rate = n.stores.loc[g['store'], 'standing_loss']
        if rate:
            result += rate*(n.stores.loc[g['store'], 'e_initial'] + e.sel({ed:g['store'], 'snapshot':n.snapshots[:-1]}).sum())
    return result


def storage_loss_value(n):
    total = 0.
    for g in n.meta.get('storage_pairs', []):
        for key in ('charge', 'discharge'):
            link = g[key]
            total += float(n.links_t.p0[link].sum())*(1-n.links.loc[link,'efficiency'])
        e = n.stores_t.e[g['store']]
        total += float(n.stores.loc[g['store'],'standing_loss'])*(float(n.stores.loc[g['store'],'e_initial'])+float(e.iloc[:-1].sum()))
    return total


def validate_storage(n):
    checks = {}
    for i,g in enumerate(n.meta.get('storage_pairs', [])):
        s = n.stores.loc[g['store']]; e = n.stores_t.e[g['store']]
        previous = e.shift(1); previous.iloc[0] = s.e_initial
        charge = -n.links_t.p1[g['charge']]; withdrawal = n.links_t.p0[g['discharge']]
        residual = e-previous*(1-s.standing_loss)-charge+withdrawal
        checks[f'storage_{i}_balance_MWh'] = float(residual.abs().max())
        target = n.meta.get('terminal_energy', {}).get(g['store'], s.e_initial)
        checks[f'storage_{i}_terminal_MWh'] = abs(float(e.iloc[-1]-target))
        checks[f'storage_{i}_bounds_MWh'] = float(max(0, -e.min(), (e-s.e_nom).max()))
        checks[f'storage_{i}_simultaneous_MW'] = float(np.minimum(n.links_t.p0[g['charge']], -n.links_t.p1[g['discharge']]).max())
    if max(checks.values(), default=0) > 1e-4:
        raise RuntimeError(f'Storage validation failed: {checks}')
    return checks
