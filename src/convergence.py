"""Monte Carlo precision diagnostics; never confuse outcome quantiles with mean CIs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, norm
from .config import ROOT


def settings():
    return json.loads((ROOT/'data/validation.json').read_text())


def mean_interval(values):
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Mean interval requires at least two finite independent draws')
    mean = float(x.mean()); sd = float(x.std(ddof=1))
    half = float(t.ppf(.975, len(x)-1)*sd/np.sqrt(len(x)))
    return mean, half


def wilson(events, n):
    z = norm.ppf(.975); p = events/n; den = 1+z*z/n
    center = (p+z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0., center-half), min(1., center+half)


def table(data, config):
    records = []
    for year, group in data.groupby('Scenario'):
        group = group.sort_values('Draw')
        if group.Draw.duplicated().any() or set(group.Draw) != set(range(len(group))):
            raise ValueError('Convergence needs complete ordered draw IDs starting at zero')
        if not group.Hours.eq(8760).all():
            raise ValueError('Annual convergence requires full-year results')
        # Nested prefixes, never resampling different cases at each checkpoint.
        checkpoints = sorted(set([2, 5, 10, 20, *range(30, len(group)+1, 10), len(group)]))
        checkpoints = [n for n in checkpoints if 2 <= n <= len(group)]
        for metric, spec in config['metrics'].items():
            previous = None; streak = 0
            for n in checkpoints:
                values = group[metric].iloc[:n].to_numpy(dtype=float)
                mean, half = mean_interval(values)
                target = max(spec['absolute_halfwidth'], config['relative_halfwidth_target']*abs(mean))
                variable = np.ptp(values) > 1e-10
                stable = previous is not None and abs(mean-previous) <= target
                passes = bool(n >= config['minimum_n'] and variable and stable and half <= target)
                streak = streak+1 if passes else 0
                ens = group.Unserved_Energy_MWh.iloc[:n].to_numpy()
                events = int((ens > 1e-4).sum()); low, high = wilson(events, n)
                records.append(dict(Scenario=int(year), Metric=metric, N=n, Mean=mean,
                    CI95_Low=mean-half, CI95_High=mean+half, Halfwidth=half, Target=target,
                    Precision_And_Stability=passes, Consecutive_Passing=streak,
                    Meets_Declared_Diagnostic=streak >= config['consecutive_checkpoints'],
                    Constant_Series=not variable, Shortage_Events=events,
                    Shortage_Probability_Low=low, Shortage_Probability_High=high))
                previous = mean
    return pd.DataFrame(records)


def run(out, base_name='monte_carlo'):
    from . import combined_plots as cp
    out = Path(out); folder = out/'supplementary'/base_name; folder.mkdir(parents=True, exist_ok=True)
    config = settings(); data = pd.read_csv(out/base_name/'results.csv')
    result = table(data, config); result.to_csv(folder/'convergence.csv', index=False)
    result.sort_values('N').groupby(['Scenario', 'Metric']).tail(1).to_csv(folder/'precision_at_final_n.csv', index=False)
    (folder/'interpretation.txt').write_text(config['interpretation'], encoding='utf-8')
    with cp.plt.rc_context(cp.STYLE):
        fig, axes = cp.plt.subplots(2, 3, figsize=(15, 9))
        for i, (metric, spec) in enumerate(config['metrics'].items()):
            ax = axes.flat[i]
            for year, g in result[result.Metric.eq(metric)].groupby('Scenario'):
                color = cp.YEAR_COLORS[int(year)]
                ax.plot(g.N, g.Mean, color=color, label=str(year))
                low = g.CI95_Low.to_numpy(dtype=float)
                if spec.get('non_negative', True):
                    low = low.clip(min=0.)  # these quantities cannot be negative
                ax.fill_between(g.N.to_numpy(), low, g.CI95_High.to_numpy(), color=color, alpha=.18)
            cp.panel(ax, i, spec['label']); ax.set_xlabel('Number of annual draws'); ax.set_ylabel(spec['label'])
        cp.export(fig, folder/'convergence', [], 'Monte Carlo convergence: cumulative means and approximate 95% mean intervals',
            'Nested samples. Constant/zero series do not establish rare-event convergence. Precision thresholds are diagnostics, not reliability standards.')
    print('[CONVERGENCE] Supplementary curve and precision tables saved; no automatic convergence claim.', flush=True)


def validation_comparison(out):
    out = Path(out); records = []
    development = pd.read_csv(out/'monte_carlo/results.csv')
    validation = pd.read_csv(out/'independent_validation/results.csv')
    from .study_scope import MONTE_CARLO_YEARS
    if set(development.Scenario) != set(MONTE_CARLO_YEARS) or set(validation.Scenario) != set(MONTE_CARLO_YEARS):
        raise ValueError('Development and validation must contain 2030 and 2035 only')
    for year in MONTE_CARLO_YEARS:
        for metric in settings()['metrics']:
            x = development.loc[development.Scenario.eq(year), metric].to_numpy()
            y = validation.loc[validation.Scenario.eq(year), metric].to_numpy()
            mx, hx = mean_interval(x); my, hy = mean_interval(y)
            vx = x.var(ddof=1)/len(x); vy = y.var(ddof=1)/len(y)
            if vx+vy > 0:
                df = (vx+vy)**2/(vx*vx/(len(x)-1)+vy*vy/(len(y)-1))
                half = float(t.ppf(.975, df)*np.sqrt(vx+vy))
            else: half = 0.
            records.append(dict(Scenario=year, Metric=metric, N_Development=len(x), N_Validation=len(y),
                Development_Mean=mx, Validation_Mean=my, Difference=my-mx,
                Difference_CI95_Low=my-mx-half, Difference_CI95_High=my-mx+half,
                Constant_Both=bool(vx+vy == 0)))
    pd.DataFrame(records).to_csv(out/'independent_validation/independent_comparison.csv', index=False)
