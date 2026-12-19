"""Worker process: runs one stage of the study."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.mplconfig'))
if len(sys.argv) > 1:
    from parallel_runtime import limit_math_threads
    limit_math_threads()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage'); p.add_argument('output', type=Path)
    p.add_argument('--n', type=int, default=100); p.add_argument('--verify', action='store_true')
    p.add_argument('--weekly-only', action='store_true')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--performance', choices=('maximum','balanced','server-max'), default='balanced')
    p.add_argument('--solver-threads', type=int, default=None)
    a = p.parse_args()
    os.environ['KOSOVO_EXECUTION_PROFILE'] = a.performance
    from parallel_runtime import solver_thread_count
    os.environ['KOSOVO_SOLVER_THREADS'] = str(solver_thread_count(a.solver_threads, a.performance))
    if a.stage == 'shared_cases':
        from src.shared_queue import run
        run(a.output, a.n, workers=a.workers)
    elif a.stage == 'main_scenarios':
        from src.additions import run
        run('ev_v2g', a.output, a.n, all_years=True, workers=a.workers)
    elif a.stage == 'charging_strategies':
        from src.strategy_comparison import run
        run(a.output, workers=a.workers)
    elif a.stage == 'participation_studies':
        from src.paper_study import run
        run(a.output, participation_only=True)
    elif a.stage == 'selected_figures':
        from src.selected_figures import run
        run(a.output, a.n)
    elif a.stage == 'convergence':
        from src.convergence import run
        run(a.output)
    elif a.stage == 'independent_validation':
        from src.convergence import settings
        from src.additions import run
        run(a.stage, a.output, a.n, workers=a.workers, seed=settings()['validation_seed'])
    elif a.stage == 'validation_report':
        from src.convergence import run, validation_comparison
        run(a.output, 'independent_validation')
        validation_comparison(a.output)
    elif a.stage == 'benchmark':
        from src.storage_benchmark import run
        run(a.output)
    elif a.stage == 'preflight':
        from preflight import run
        run(a.output)
    elif a.stage == 'annual_studies':
        from study_runner import run
        run(a.output,workers=a.workers)
    elif a.stage == 'robustness_figures':
        from analysis.robustness_plots import run
        run(a.output)
    elif a.stage == 'paper_studies':
        from src.paper_study import run
        run(a.output,verification=a.verify)
    elif a.stage == 'paper_figures':
        from src.publication_plots import study_figures
        study_figures(a.output)
    elif a.stage == 'annual_figures':
        from src.publication_plots import annual_only_figures
        annual_only_figures(a.output,a.n)
    elif a.stage in ('deterministic_figures', 'figures'):
        from src.publication_plots import deterministic_figures, final_figures
        if a.stage == 'figures': final_figures(a.output, a.n, verification=a.verify or a.weekly_only)
        else: deterministic_figures(a.output, verification=a.verify or a.weekly_only)
    else:
        from src.additions import run
        run(a.stage, a.output, a.n, verification=a.verify or a.weekly_only, workers=a.workers)
