"""One-command fixed-capacity storage study, with explicit held-out validation."""
import argparse
import hashlib
import os
import sys
import importlib.util
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4
ROOT = Path(__file__).resolve().parent
# Spyder may retain another package's run_all in sys.modules. Load our own file.
_spec = importlib.util.spec_from_file_location('kosovo_storage_runtime', ROOT/'run_all.py')
_support = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_support)
fingerprint, run_child, save, _runtime = (_support.fingerprint, _support.run_child,
                                        _support.save, _support._runtime)


def stages(extended=False):
    result = ['preflight', 'shared_cases', 'selected_figures', 'convergence']
    if extended:
        result += ['annual_studies', 'robustness_figures']
    return result


def compatible_extension(old, new):
    return (new['n'] >= old['n'] and
            {k:v for k,v in old.items() if k != 'n'} == {k:v for k,v in new.items() if k != 'n'})


def carbon_scenario_prices():
    """Extra carbon prices of the deterministic scenario cases; read without importing the model."""
    path = Path(__file__).resolve().parent/'data/economics/assumptions.json'  # the package's own file
    a = json.loads(path.read_text(encoding='utf-8'))
    base = float(a['carbon_price_eur_per_t'])
    return sorted({float(p) for p in a.get('carbon_price_scenarios_eur_per_t', [])} - {base})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--mc-only', action='store_true', help='Run only preflight, annual Monte Carlo and convergence tables (200 cases at N=100; 2030 and 2035 only)')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--performance', choices=('maximum','balanced','server-max'), default='maximum',
                   help='server-max: budget all available CPU threads with measured RAM admission; maximum: original 16-worker policy; balanced: conservative policy')
    p.add_argument('--solver-threads', type=int, default=None,
                   help='Threads per case: defaults to 4 for server-max, otherwise 2')
    p.add_argument('--check', action='store_true')
    p.add_argument('--resume', type=Path)
    p.add_argument('--plots-only', type=Path)
    p.add_argument('--validate', type=Path, help='Fresh independent annual draws for a completed main run')
    p.add_argument('--validation-n', type=int, default=100)
    p.add_argument('--extended', action='store_true', help='Also run 34 additional annual sensitivity cases')
    p.add_argument('--benchmark', action='store_true', help='Bounded physics and annual timing checks; not publication results')
    args = p.parse_args(argv)
    if args.n < 2 or args.validation_n < 2: p.error('Sample sizes must be at least 2')
    if args.workers < 0: p.error('Workers must be nonnegative')
    if args.solver_threads is not None and args.solver_threads < 1:
        p.error('Solver threads must be positive')
    if sum(bool(v) for v in (args.resume, args.plots_only, args.validate, args.benchmark)) > 1:
        p.error('Choose only one of --resume, --plots-only, --validate or --benchmark')
    config = json.loads((ROOT/'data/validation.json').read_text())
    signature = dict(hashes=fingerprint(), n=args.n, seed=config['development_seed'],
                     extended=args.extended, horizon='annual', storage='optimized', mc_only=args.mc_only,
                     monte_carlo_years=[2030,2035], execution_layout='shared_queue_v1')
    execution = _runtime.worker_plan(args.workers, annual=True, adaptive=True,
                                    performance=args.performance, solver_threads=args.solver_threads)
    if args.performance == 'server-max':
        execution['host_memory_admission'] = 'current_available_with_5GB_reserve'
        execution['max_warming_workers'] = 1
    if args.mc_only and args.extended: p.error('--mc-only cannot be combined with --extended')
    work = ['preflight', 'monte_carlo', 'convergence'] if args.mc_only else stages(args.extended)
    state = None
    supplied = args.resume or args.plots_only or args.validate
    if supplied:
        out = supplied.resolve()
        if not out.is_relative_to(ROOT/'outputs'): p.error('Use a run folder inside this package outputs directory')
        state = json.loads((out/'run_manifest.json').read_text())
        if state['signature']['hashes'] != signature['hashes']:
            # A reviewed correction may continue a run, but only on an explicit
            # request that names this run. It is written into the run: which files
            # changed, why, and how many cases were finished. Finished cases the
            # correction could have changed are solved again (src/case_cache.py).
            if not args.resume or os.environ.get('KOSOVO_ACCEPT_CODE_CHANGE') != out.name:
                p.error('Code or inputs changed; create a new run. Saved cases will not be silently relabelled.')
            # Same digest as src/case_cache.py, written out here because a reused
            # Spyder kernel may hold another folder's `src` package in memory.
            PERMIT = 'reviewed_code_change.json'
            def digest(value):
                return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
            before, after = state['signature']['hashes'], signature['hashes']
            permit_path = out/PERMIT
            permit = json.loads(permit_path.read_text()) if permit_path.is_file() else dict(previous_engines=[], changes=[])
            permit['previous_engines'] = sorted({*permit['previous_engines'], digest(before)})
            permit['current_engine'] = digest(after)
            if os.environ.get('KOSOVO_CODE_CHANGE_KEEPS_FINISHED') == '1':
                # A change that returns every accepted case unchanged (it acts only
                # where a validation check had rejected the result).
                permit['unchanged_engines'] = sorted({*permit.get('unchanged_engines', []), digest(before)})
            permit['recompute'] = 'finished cases with unserved energy in any solved period'
            permit['changes'].append(dict(
                date=datetime.now().isoformat(timespec='seconds'),
                reason=os.environ.get('KOSOVO_CODE_CHANGE_REASON', 'not stated'),
                files_changed=sorted(k for k in {*before, *after} if before.get(k) != after.get(k)),
                finished_cases_at_change=sum(1 for _ in out.rglob('case_complete.json'))))
            save(permit_path, permit)
            state.setdefault('code_changes', []).append(permit['changes'][-1])
            state['signature']['hashes'] = after
            state['completed_stages'] = [s for s in state['completed_stages']
                if s not in ('monte_carlo', 'shared_cases', 'selected_figures', 'convergence')]
            print(f"[CORRECTION] Continuing {out.name} with corrected code: "
                  f"{len(permit['changes'][-1]['files_changed'])} file(s) changed, "
                  f"{permit['changes'][-1]['finished_cases_at_change']} finished cases checked for reuse.", flush=True)
        if args.resume:
            if not compatible_extension(state['signature'], signature):
                p.error('Resume requires identical settings; only increasing --n is permitted')
            if signature['n'] > state['signature']['n']:
                if (out/'validation_freeze.json').exists():
                    p.error('Independent validation has started; keep this frozen experiment and use a new run for a changed sample design')
                state.setdefault('sample_size_history', []).append(state['signature']['n'])
                state['completed_stages'] = [s for s in state['completed_stages']
                    if s not in ('monte_carlo', 'shared_cases', 'selected_figures', 'convergence')]
                state['signature'] = signature
        else:
            args.n = state['signature']['n']
            if args.validate and not {'monte_carlo', 'shared_cases'}.intersection(state['completed_stages']):
                p.error('Complete the main Monte Carlo stage before independent validation')
            work = (['independent_validation', 'validation_report'] if args.validate else
                    ['convergence'] if state['signature'].get('mc_only') else ['selected_figures', 'convergence'])
    else:
        out = ROOT/'outputs'/f'{"benchmark" if args.benchmark else "run"}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}'
        if args.benchmark: work = ['benchmark']
        state = dict(signature=signature, status='planned', completed_stages=[],
                     main_figures=0 if args.mc_only else 8, thermal_capacity_search=False)
    if args.validate:
        if config['development_seed'] == config['validation_seed']: p.error('Validation seed must be independent')
        print(f'[PLAN] Independent validation: {args.validation_n} fresh annual draws x 2 scenarios = {2*args.validation_n} additional solves.', flush=True)
        print('[PLAN] Fixed choices and new random seed; this validates sampling robustness, not measured weather data.', flush=True)
    elif args.plots_only:
        print('[PLAN] Recreate eight figures and supplementary convergence from saved cases; no solves.', flush=True)
    elif args.benchmark:
        print('[PLAN] Two 72-hour physics checks and two bounded annual V2G benchmark cases.', flush=True)
    elif args.mc_only:
        print(f'[PLAN] Monte Carlo study: N={args.n} x 2030/2035 = {2*args.n} annual cases; tables and convergence only.', flush=True)
    else:
        carbon = carbon_scenario_prices()
        print(f'[PLAN] Main scenarios: 9 deterministic cases; 4 additional annual charging comparisons; 24 seasonal participation cases.', flush=True)
        print('[PLAN] 2025 validation: one annual case with unit availability as reported by ERO.', flush=True)
        print(f'[PLAN] Carbon-price scenarios: {len(carbon)} extra prices ({", ".join(f"{p:g}" for p in carbon)} EUR/t) x 3 years = {3*len(carbon)} annual cases.', flush=True)
        print(f'[PLAN] Annual Monte Carlo: N={args.n} x 2030/2035 = {2*args.n} cases. Total new solves: {38+3*len(carbon)+2*args.n}.', flush=True)
        print('[PLAN] Objective: unserved demand first, then least cost. Lignite units have start-up cost, ramp limits and minimum up/down times.', flush=True)
        print('[PLAN] 2025 is a deterministic baseline only; no 2025 Monte Carlo samples.', flush=True)
        print('[PLAN] Fixed thermal capacities; optimized BESS/PSH and EV/V2G. No thermal capacity search.', flush=True)
        print('[PLAN] Eight selected main figures, plus supplementary convergence. Independent validation is a separate --validate run.', flush=True)
        if args.extended: print('[PLAN] Optional extended studies add 34 annual cases and supplementary figures.', flush=True)
    print(f'[PLAN] Up to {execution["workers"]} shared workers, {execution["solver_threads_per_worker"]} solver threads each '
          f'({execution["solver_thread_ceiling"]} solver threads total); adequacy/physical tolerances unchanged; renewable gap 0.01%, cost gap 0.1%.', flush=True)
    print(f'[PLAN] Performance profile: {args.performance}. Worker count is a ceiling, not a promise of simultaneous solves.', flush=True)
    memory_rule = ('1.15 x measured peak + 0.25 GiB (annual floor 4 GiB)' if args.performance == 'server-max'
                   else '1.5 x measured peak + 1 GiB (annual floor 6 GiB)')
    print('[PLAN] HiGHS parallel search is explicitly ON; direct in-memory model transfer; unchanged accuracy targets.', flush=True)
    reserve_label = ('5 GB system reserve; up to 110 GB total PyPSA worker-pool RAM'
                     if args.performance == 'server-max' else f'{execution["reserved_memory_GiB"]} GiB system reserve')
    warming_limit = 1 if args.performance == 'server-max' else 2
    print(f'[PLAN] Measured-RAM admission: {reserve_label}; after 60 seconds of fresh solver telemetry reserve {memory_rule}. Cold starts reserve 12 GiB annual / 2 GiB seasonal. Start workers 5 seconds apart, at most {warming_limit} warming; pause new admissions above 90% CPU busy or when RAM is insufficient. This is an admission target, not a hard RAM limit.', flush=True)
    if args.performance == 'server-max':
        print('[PLAN] Established workers use their own measured peaks; family history applies to new or unmeasured workers. Pool RAM includes the scheduler and idle workers. GB limits are decimal; live telemetry uses GiB.', flush=True)
        print('[PLAN] Use current host RAM headroom: retain 5 GB plus the next case reservation. Active growth allowances still count against the 110 GB pool forecast. Later worker growth can reduce host free RAM below the reserve target; no active solver is killed to enforce it.', flush=True)
    print('[PLAN] Per-case CPU/RAM and stage timing; historical runtimes guide queue order. See queue_resources.json and execution_metrics.json.', flush=True)
    if not args.mc_only and not (args.validate or args.benchmark or args.plots_only):
        print('[PLAN] One queue: main, charging, participation and Monte Carlo cases overlap; no solve-stage barriers.', flush=True)
    print(f'Results: {out}', flush=True)
    print(f'[PLAN] Assess convergence separately for each year and metric; N={args.n} does not automatically establish convergence.', flush=True)
    if args.check: return 0
    python = _runtime.select_worker_python(ROOT)
    out.mkdir(parents=True, exist_ok=True)
    if args.validate:
        freeze = out/'validation_freeze.json'
        frozen = dict(source_signature=state['signature'], seed=config['validation_seed'],
                      n=args.validation_n, purpose='Independent draws; no tuning on this set')
        if freeze.exists() and json.loads(freeze.read_text()) != frozen:
            p.error('Validation design was already frozen; do not change it after observing held-out draws')
        save(freeze, frozen)
    mutate_main = not (args.validate or args.plots_only)
    if mutate_main:
        state.update(status='running', parallel_execution=execution, worker_python=python)
        save(out/'run_manifest.json', state)
    try:
        for stage in work:
            if mutate_main and stage in state['completed_stages']:
                print('[RESUME] Already completed: '+stage, flush=True); continue
            print('[STAGE] '+stage, flush=True)
            count = args.validation_n if args.validate else args.n
            cmd = [python, '-u', str(ROOT/'worker.py'), stage, str(out), '--n', str(count), '--workers', str(args.workers)]
            cmd.extend(['--performance', args.performance])
            cmd.extend(['--solver-threads', str(execution['solver_threads_per_worker'])])
            run_child(cmd, out/(stage+'.log'))
            if mutate_main:
                state['completed_stages'].append(stage); save(out/'run_manifest.json', state)
        try:  # convenience copies only; a failure here must not fail the study
            _preview = importlib.util.spec_from_file_location('kosovo_figure_previews', ROOT/'src'/'figure_previews.py')
            _module = importlib.util.module_from_spec(_preview); _preview.loader.exec_module(_module)
            _module.write(out)
        except Exception as error:
            print(f'[PREVIEWS] skipped: {error}', flush=True)
        if mutate_main:
            state['status'] = 'completed'; save(out/'run_manifest.json', state)
        print(f'Completed. Results: {out}', flush=True)
        return 0
    except BaseException as error:
        if mutate_main:
            state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
            save(out/'run_manifest.json', state)
        print(f'[STOPPED] {error}. Completed cases are retained.', flush=True)
        raise
