"""One reporting convention for raw dispatch, serialized CSV and resumed cases.

Only discrete shortage counts use CSV precision. Physical dispatch and energy
totals are never rounded or altered by these helpers.
"""
import numpy as np
from .numerics import MIP_FEASIBILITY_TOLERANCE

CSV_DECIMAL_PLACES = 9
CSV_FLOAT_FORMAT = '%.9f'
UNSERVED_POWER_THRESHOLD_MW = 1e-6
ANNUAL_ENERGY_TOLERANCE_MWH = 1e-4
NEGATIVE_POWER_TOLERANCE_MW = MIP_FEASIBILITY_TOLERANCE + .5*10**(-CSV_DECIMAL_PLACES) + 1e-12


def reporting_power(values):
    power = np.asarray(values, dtype=float)
    if power.ndim != 1 or not np.isfinite(power).all():
        raise ValueError('Unserved dispatch must be a finite one-dimensional series')
    if power.size == 0 or power.min() < -NEGATIVE_POWER_TOLERANCE_MW:
        raise ValueError('Invalid unserved dispatch: empty series or negative power')
    # Match pandas' CSV float_format exactly, including decimal tie behaviour.
    return np.fromiter((float(CSV_FLOAT_FORMAT % x) for x in power), dtype=float,
                       count=power.size)


def unserved_hours(values):
    return int((reporting_power(values) > UNSERVED_POWER_THRESHOLD_MW).sum())


def reconcile_saved_unserved(row, values, *, case='saved case'):
    """Migrate only legacy counts explainable by nine-decimal serialization.

    A raw value just above 1e-6 MW can serialize as exactly 1e-6 MW. Thus a
    legacy raw count must fall between the canonical count and that count plus
    the number of threshold-valued rows. Any other discrepancy is rejected.
    """
    power = np.asarray(values, dtype=float)
    rounded = reporting_power(power)
    expected = int((rounded > UNSERVED_POWER_THRESHOLD_MW).sum())
    ambiguous = int((rounded == UNSERVED_POWER_THRESHOLD_MW).sum())
    energy = float(np.maximum(power, 0).sum())
    recorded_energy = row.get('Unserved_Energy_MWh')
    if recorded_energy is None or not np.isfinite(recorded_energy) or abs(energy-recorded_energy) > ANNUAL_ENERGY_TOLERANCE_MWH:
        raise ValueError(f'{case}: unserved-energy summary differs from saved dispatch; '
                         'precision migration cannot repair this case')
    old = row.get('Unserved_Hours')
    if old is None or not np.isfinite(old) or int(old) != old or not expected <= old <= expected+ambiguous:
        raise ValueError(f'{case}: invalid unserved-hour count {old}; saved dispatch gives '
                         f'{expected}, with {ambiguous} serialization-boundary hours')
    result = dict(row)
    result['Unserved_Hours'] = expected
    correction = None
    if int(old) != expected:
        correction = dict(previous_unserved_hours=int(old), unserved_hours=expected,
                          boundary_hours=ambiguous, threshold_mw=UNSERVED_POWER_THRESHOLD_MW,
                          csv_decimal_places=CSV_DECIMAL_PLACES,
                          reason='Legacy raw count reconciled to saved CSV precision; dispatch and energy unchanged')
    return result, correction
