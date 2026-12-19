"""Standard-library orchestration; isolated workers are safe in Spyder on Windows."""
import argparse
from collections import deque
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
# Spyder can execute main.py without adding this package to sys.path.
_runtime_spec = importlib.util.spec_from_file_location('kosovo_parallel_runtime', ROOT/'parallel_runtime.py')
_runtime = importlib.util.module_from_spec(_runtime_spec)
_runtime_spec.loader.exec_module(_runtime)
worker_plan = _runtime.worker_plan


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    # OneDrive/antivirus can briefly hold a newly written manifest on Windows.
    # Retry the atomic replacement without deleting or truncating the old file.
    for attempt in range(6):
        try:
            temp.replace(path)
            break
        except PermissionError:
            if attempt==5:raise
            time.sleep(.1*2**attempt)


def fingerprint():
    paths = [*ROOT.glob('*.py'), *ROOT.glob('requirements.txt'),
             *ROOT.joinpath('src').glob('*.py'), *ROOT.joinpath('analysis').glob('*.py'),
             *[p for p in ROOT.joinpath('data').rglob('*') if p.is_file()]]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def compatible_solver_patch(previous, current):
    """Accept only the two exact release fingerprints, with identical run settings."""
    if {k:v for k,v in previous.items() if k != 'hashes'} != {
        k:v for k,v in current.items() if k != 'hashes'
    }:
        return False
    path = ROOT/'solver_patch_compatibility.json'
    if not path.is_file():
        return False
    approved = json.loads(path.read_text(encoding='utf-8'))
    def normalized(hashes):
        return {key.replace('\\', '/'): value for key,value in hashes.items()}
    sources = [approved['previous_hashes'], *approved.get('additional_previous_hashes', [])]
    return (normalized(previous.get('hashes', {})) in sources and
            normalized(current.get('hashes', {})) == approved['patched_hashes'])


def run_child(command, log_path):
    """Stream flushed progress to Spyder; retain solver output in a stage log."""
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8',
               MPLCONFIGDIR=str(ROOT/'.mplconfig'), MPLBACKEND='Agg')
    proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding='utf-8', errors='replace', env=env, bufsize=1,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                            start_new_session=os.name != 'nt')
    messages = queue.Queue()
    def reader():
        try:
            for line in proc.stdout:
                messages.put(line)
        finally:
            messages.put(None)
    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    last_progress = 'Initializing'
    recent = deque(maxlen=80)
    in_traceback = False
    started = time.monotonic()
    try:
        with log_path.open('a', encoding='utf-8') as log:
            while True:
                try:
                    line = messages.get(timeout=30)
                except queue.Empty:
                    print(f'[RUNNING, {(time.monotonic()-started)/60:.1f} min] {last_progress}', flush=True)
                    continue
                if line is None:
                    break
                log.write(line); log.flush()
                recent.append(line.rstrip())
                if line.startswith('Traceback'):
                    in_traceback = True
                # Scientific-library/solver diagnostics stay in the complete log.
                if in_traceback or line.startswith(('[', 'Results:', 'ERROR:', 'Completed.', 'Traceback', 'Solving ', 'Validated ', '  Annual subproblem:')):
                    print(line.rstrip(), flush=True)
                    if line.startswith('['): last_progress = line.strip()
            code = proc.wait()
        if code:
            tail = list(recent)
            cause = next((line.strip() for line in reversed(tail)
                          if 'Error:' in line or 'Exception:' in line),
                         next((line for line in reversed(tail) if line.strip()), 'No diagnostic output.'))
            message = f'{log_path.stem} failed (exit {code}): {cause}\nFull log: {log_path}'
            log_path.with_suffix('.failure.txt').write_text(
                message+'\n\n'+'\n'.join(tail), encoding='utf-8')
            raise RuntimeError(message)
    finally:
        if proc.poll() is None:
            # A Monte Carlo stage owns a pool: stop its children too on Ctrl+C.
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=False)
            else:
                try: os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError: pass
            if proc.poll() is None: proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
        proc.stdout.close()
        thread.join(timeout=2)


def workflow_stages(args, annual_mc):
    if args.mc_only:
        stages = ['monte_carlo', 'annual_figures']
    elif args.studies_only:
        stages = ['paper_studies', 'paper_figures']
    else:
        stages = ['original_economics', 'ev_v2g', 'deterministic_figures',
                  'paper_studies', 'paper_figures', 'monte_carlo']
        if annual_mc:
            # Publish MC figures before any independent sensitivity can fail.
            stages += ['annual_figures', 'annual_studies', 'robustness_figures']
        stages += ['figures']
    return ['preflight', *stages]


def saved_plot_stages(state):
    if state.get('status') != 'completed':
        if ('monte_carlo' not in state.get('completed_stages', []) or
                state['signature'].get('monte_carlo_horizon') != 'annual'):
            raise ValueError('No completed annual Monte Carlo stage is available to plot')
        return ['annual_figures']
    if state['signature'].get('mc_only'):
        return ['annual_figures']
    if state['signature'].get('studies_only'):
        return ['paper_figures']
    if state['signature']['verification'] or state['signature'].get('weekly_only'):
        return ['deterministic_figures', 'paper_figures', 'figures']
    return ['annual_figures', 'deterministic_figures', 'paper_figures', 'robustness_figures', 'figures']


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run the complete Kosovo study automatically.')
    parser.add_argument('--check', action='store_true', help='show the run plan without solving')
    parser.add_argument('--verify', action='store_true', help='small check: weekly cases and only 2 Monte Carlo draws')
    parser.add_argument('--weekly-only', action='store_true', help='legacy weekly experiment only; does NOT produce annual Monte Carlo results')
    parser.add_argument('--n', type=int, default=100, help='annual Monte Carlo realizations per scenario; default 100')
    parser.add_argument('--mc-only', action='store_true', help='run annual Monte Carlo and its six figures only')
    parser.add_argument('--studies-only', action='store_true', help='run the paper-inspired optimization studies and figures only')
    parser.add_argument('--workers', type=int, default=0, help='Monte Carlo processes; 0 = automatic (CPU/memory limited, up to 4)')
    parser.add_argument('--resume', type=Path, help='resume a saved run folder with identical code and inputs')
    parser.add_argument('--recover', type=Path, help='copy completed cases from the previous full MC10 release into a new run')
    parser.add_argument('--plots-only', type=Path, help='regenerate saved figures without solving; completed annual MC can be plotted even if a later stage failed')
    args = parser.parse_args(argv)
    if args.recover:
        parser.error('Weekly MC10 results cannot be recovered as annual simulations. Start a new annual run.')
    if args.mc_only and (args.verify or args.weekly_only or args.studies_only):
        parser.error('--mc-only is annual; cannot combine with weekly verification or studies-only')
    if args.recover and (args.resume or args.plots_only or args.verify or args.weekly_only or args.studies_only or args.n != 100):
        parser.error('--recover requires the default full N=100 run; do not combine it with other run modes')
    if args.n < 2: parser.error('--n must be at least 2')
    if args.workers < 0: parser.error('--workers must be 0 (automatic) or positive')
    if args.plots_only:
        if args.resume or args.verify or args.check or args.studies_only:
            parser.error('--plots-only cannot be combined with --resume, --verify or --check')
        out = args.plots_only.resolve()
        if not out.is_relative_to(ROOT/'outputs'):
            parser.error('--plots-only must name a run in this package outputs folder')
        state = json.loads((out/'run_manifest.json').read_text(encoding='utf-8'))
        current = dict(state['signature'], hashes=fingerprint())
        if state['signature'] != current and not compatible_solver_patch(state['signature'], current):
            parser.error('Saved code/inputs do not match this release or an explicitly verified reporting patch')
        try:
            plot_stages = saved_plot_stages(state)
        except ValueError as error:
            parser.error(str(error))
        if state.get('status') != 'completed':
            print('[SAVED PLOTS] Generating completed annual Monte Carlo figures; no simulations will run.', flush=True)
        worker_python = _runtime.select_worker_python(ROOT)
        for stage in plot_stages:
            cmd = [worker_python, '-u', str(ROOT/'worker.py'), stage, str(out), '--n', str(state['signature']['n'])]
            if state['signature']['verification']: cmd.append('--verify')
            if state['signature'].get('weekly_only'): cmd.append('--weekly-only')
            if stage == 'robustness_figures' and (out/'recovery/source_snapshot.json').exists():
                cmd = [worker_python, '-u', str(ROOT/'saved_results_recovery.py'), str(out), '--report-only']
                run_child(cmd, out/'recovery/replot.log')
                break  # Archived report mode also assembles the complete inventory.
            run_child(cmd, out/(stage+'.log'))
        return 0
    n = 2 if args.verify else args.n
    annual_mc = not (args.verify or args.weekly_only)
    execution = worker_plan(args.workers, annual=annual_mc)
    stages = workflow_stages(args, annual_mc)
    signature = dict(hashes=fingerprint(), n=n, verification=args.verify)
    if args.weekly_only: signature['weekly_only']=True
    if args.studies_only: signature['studies_only']=True
    if args.mc_only: signature['mc_only']=True
    signature['monte_carlo_horizon']='annual' if annual_mc else 'weekly'
    if args.resume:
        out = args.resume.resolve()
        if not out.is_relative_to(ROOT/'outputs'):
            parser.error('--resume must name a run inside this package outputs folder')
        state = json.loads((out/'run_manifest.json').read_text(encoding='utf-8'))
        if state['signature'] != signature:
            if not compatible_solver_patch(state['signature'], signature):
                parser.error('Code, data or run settings changed. Start a new run instead.')
            state.setdefault('signature_before_solver_patch', state['signature'])
            state.setdefault('signature_history', []).append(state['signature'])
            state['signature'] = signature
            state['solver_patch_resume'] = 'Exact release compatibility verified; completed results retained under their original source fingerprints.'
            print('[RESUME] Verified solver-fix upgrade. Completed stages and validated cases will be reused.', flush=True)
    else:
        out = ROOT/'outputs'/f'run_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}'
        state = dict(signature=signature, status='planned', completed_stages=[],
                     n_per_scenario=n, monte_carlo_cases=0 if args.studies_only else (2*n if annual_mc else 4*n),
                     expected_new_figures=6 if args.mc_only else 0 if args.studies_only else (22 if args.verify or args.weekly_only else 37),
                     expected_paper_figures=6)
    if not args.studies_only:
        if not args.mc_only:
            print(f'[PLAN] 2025 reference without vehicles; annual + winter + summer.', flush=True)
            print('[PLAN] MAIN scenarios WITH vehicles: 2030 and 2035; V2G only. Folder: scenarios_with_vehicles.', flush=True)
        if annual_mc:
            print(f'[PLAN] Monte Carlo: {n} draws x 2 scenarios = {2*n:,} annual cases, each 8,760 hours; EV/V2G in 2030 and 2035.',flush=True)
        else:
            print(f'[PLAN] Monte Carlo: {n} draws x 2 years x 2 seasons = {4*n:,} weekly cases (not annual).',flush=True)
        print(f'[PLAN] Parallel Monte Carlo: {execution["workers"]} processes, 2 solver threads each; available memory {execution["available_memory_GiB"]} GiB.', flush=True)
    print(f'Results: {out}', flush=True)
    print('[PLAN] Combined figures: a), b), ...; bottom legends; PNG at 600 dpi.', flush=True)
    print('[PLAN] Renewables wind/PV: 2030 = 737/710 MW; 2035 = 1200/1200 MW. PSHP rating = 250 MW.', flush=True)
    if not args.mc_only:
        print('[PLAN] Figure catalogue: 37 combined figures (22 in --verify), each PNG at 600 dpi.',flush=True)
        print('[PLAN] Paper studies: participation, access, charger power, degradation and injection location; fixed capacities, optimized storage operation, reliability then cost.',flush=True)
    if args.studies_only: print('[STUDIES ONLY] Only the paper studies and their figures will run; no Monte Carlo.',flush=True)
    if args.mc_only: print('[MC ONLY] Annual Monte Carlo and six combined PNG figures; deterministic and participation studies skipped.',flush=True)
    if args.verify: print('[VERIFICATION] Weekly horizons only; these are not the full study results.', flush=True)
    if args.weekly_only: print('[WEEKLY ONLY] Annual solves omitted; all seasonal sensitivities and requested Monte Carlo draws retained.', flush=True)
    if annual_mc and not args.mc_only and not args.studies_only:
        print('[PLAN] 34 matched annual cases: charging strategy, storage removal/duration, grid charging and objective priorities; optimized storage; cost gap 0.2%.',flush=True)
    if args.check:
        print('[CHECK] No simulations started and no results overwritten.', flush=True)
        return 0
    worker_python = _runtime.select_worker_python(ROOT)
    out.mkdir(parents=True, exist_ok=True)
    if args.recover:
        spec=importlib.util.spec_from_file_location('kosovo_recover_completed',ROOT/'recover_completed.py')
        recovery=importlib.util.module_from_spec(spec);spec.loader.exec_module(recovery)
        state['completed_stages']=recovery.recover(args.recover,out,ROOT)
    state['parallel_execution'] = execution
    state['worker_python'] = worker_python
    state['status'] = 'running'; save(out/'run_manifest.json', state)
    try:
        for i, stage in enumerate(stages, 1):
            if stage in state['completed_stages']:
                print(f'[STAGE {i}/{len(stages)}] Already completed: {stage}', flush=True)
                continue
            print(f'[STAGE {i}/{len(stages)}] Starting {stage}', flush=True)
            cmd = [worker_python, '-u', str(ROOT/'worker.py'), stage, str(out), '--n', str(n)]
            if stage in ('monte_carlo','annual_studies'): cmd.extend(['--workers', str(args.workers)])
            if args.verify: cmd.append('--verify')
            if args.weekly_only: cmd.append('--weekly-only')
            if stage == 'annual_studies' and (out/'recovery/source_snapshot.json').exists():
                # A repaired historical run must use its archived engine, not
                # queue completed cases under the new orchestration fingerprint.
                cmd = [worker_python, '-u', str(ROOT/'saved_results_recovery.py'), str(out)]
                run_child(cmd, out/'recovery/resume_recovery.log')
                state = json.loads((out/'run_manifest.json').read_text(encoding='utf-8'))
                continue
            run_child(cmd, out/(stage+'.log'))
            state['completed_stages'].append(stage); save(out/'run_manifest.json', state)
        state['status'] = 'completed'; save(out/'run_manifest.json', state)
        print(f'Completed. Results: {out}', flush=True)
        return 0
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        save(out/'run_manifest.json', state)
        print(f'ERROR: {error}', flush=True)
        print(f'[RESUME] python main.py --n {n} {"--mc-only " if args.mc_only else ""}{"--studies-only " if args.studies_only else ""}{"--verify " if args.verify else ""}{"--weekly-only " if args.weekly_only else ""}--resume "{out}"', flush=True)
        raise
