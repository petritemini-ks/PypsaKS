"""Continuous 365-day sensitivity draws, paired by draw ID across scenario years.

Weekly resource/interface shocks are renewed every 168 hours (last block: 24 h).
Hourly AR(1) weather and Markov outages never restart at block/month boundaries.
Prices and charger-access multipliers are annual realization-level assumptions.
This samples perturbations of one source chronology, not historical weather years.
"""
import numpy as np
import pandas as pd
from .scenarios import SCENARIOS

HOURS = 8760
INPUT_NAMES = ['Demand', 'Wind', 'Solar PV', 'Hydrology', 'Fuel price',
               'Carbon price', 'Trade price', 'Thermal availability',
               'Interconnection availability']
INPUT_KEYS = ['Demand_Mean_Multiplier', 'Wind_Mean_Multiplier',
              'Solar_Mean_Multiplier', 'Hydro_Mean_Multiplier',
              'Fuel_Price_Multiplier', 'Carbon_Price_EUR_per_t',
              'Trade_Price_Multiplier', 'Mean_Thermal_Availability',
              'Mean_Interface_Availability']


def validate_annual_index(index, year):
    expected = pd.date_range(f'{year}-01-01', periods=HOURS, freq='h')
    if not pd.DatetimeIndex(index).equals(expected):
        raise ValueError('Annual Monte Carlo requires January 1–December 31: 8,760 consecutive hourly snapshots')


def draw_annual_uncertainty(c, draw_id):
    from .monte_carlo import UNITS, markov_availability
    # A dedicated namespace prevents annual draws from reusing weekly seeds.
    rng = np.random.default_rng(np.random.SeedSequence([c['random_seed'], 1001, int(draw_id)]))
    chol = np.linalg.cholesky(c['latent_correlation'])
    blocks = (HOURS + 167) // 168
    week = rng.standard_normal((blocks, 4)) @ chol.T
    weekly = np.repeat(week, 168, axis=0)[:HOURS]
    innovations = rng.standard_normal((HOURS, 4)) @ chol.T
    z = np.empty_like(innovations); z[0] = innovations[0]
    rho = c['hourly_ar1_rho']
    for hour in range(1, HOURS):
        z[hour] = rho*z[hour-1] + np.sqrt(1-rho*rho)*innovations[hour]
    sw, sh = np.asarray(c['weekly_log_sigma']), np.asarray(c['hourly_log_sigma'])
    bounds = np.asarray(c['multiplier_bounds'])
    factors = np.clip(np.exp(weekly*sw + z*sh - .5*(sw**2 + sh**2)), bounds[:, 0], bounds[:, 1])
    thermal = {u: markov_availability(rng, HOURS, c['thermal_forced_outage_rate'],
                                    c['thermal_mean_repair_hours']) for u in UNITS}
    available = markov_availability(rng, HOURS, c['interface_derated_fraction_of_time'],
                                   c['interface_mean_repair_hours'])
    interface_base = np.repeat(rng.uniform(*c['interface_weekly_availability_range'], size=blocks), 168)[:HOURS]
    interface = interface_base*np.where(available > 0, 1., c['interface_derated_multiplier'])
    prices = {}
    for name, key in [('fuel_multiplier', 'fuel_price_log_sigma'), ('trade_multiplier', 'trade_price_log_sigma')]:
        sigma = c[key]
        prices[name] = float(np.exp(sigma*rng.standard_normal() - .5*sigma*sigma))
    carbon = c['carbon_price_triangular_eur_per_t']
    prices['carbon_price_eur_per_t'] = float(rng.triangular(*carbon)) if carbon[0] < carbon[2] else float(carbon[0])
    return dict(factors=factors, thermal=thermal, interface=interface, prices=prices)


def input_summary(year, draw):
    units = SCENARIOS[year].thermal_units
    thermal = sum(draw['thermal'][u.name].mean()*u.p_max_mw for u in units)/sum(u.p_max_mw for u in units)
    values = list(draw['factors'].mean(axis=0)) + [draw['prices']['fuel_multiplier'],
              draw['prices']['carbon_price_eur_per_t'], draw['prices']['trade_multiplier'],
              thermal, draw['interface'].mean()]
    return dict(zip(INPUT_KEYS, map(float, values)))
