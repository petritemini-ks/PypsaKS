"""Observational worker telemetry; no model, solver-option or audit changes."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import threading
import time


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    # OneDrive or antivirus can hold a just-written file for a moment on Windows.
    # Retry the atomic replacement; the previous file is never deleted or truncated.
    for attempt in range(60):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(.25)


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def process_resources():
    cpu = os.times()
    rss = peak = None
    try:
        rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**30
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    except (OSError, ValueError, ImportError, AttributeError):
        pass
    if rss is None and os.name == 'nt':  # No /proc on Windows.
        try:
            from parallel_runtime import windows_process_memory
            memory = windows_process_memory()
            if memory is not None:
                rss, peak = memory[0] / 2**30, memory[1] / 2**30
        except ImportError:
            pass
    return dict(rss_GiB=rss, peak_rss_GiB=peak, cpu_seconds=cpu.user+cpu.system)


def log_gap(path):
    """Read at most 16 KiB. Return the latest printed gap, never a completion ETA."""
    try:
        with Path(path).open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell()-16384))
            tail = stream.read().decode('utf-8', errors='replace')
        # A progress row contains tree exploration %, then the MIP gap %.
        gaps = re.findall(r'^.*?\d+(?:\.\d+)?%\s+\S+\s+\S+\s+(\d+(?:\.\d+)?)%', tail, re.M)
        reports = re.findall(r'^\s*Gap\s+(\d+(?:\.\d+)?)%', tail, re.M)
        values = reports or gaps
        return float(values[-1]) if values else None
    except OSError:
        return None


@contextmanager
def monitor(folder, job):
    from . import economics
    folder = Path(folder)
    started = time.monotonic()
    initial = process_resources()
    state = dict(pid=os.getpid(), status='running', stage='preparing model',
                 started_unix=time.time(), stage_started_unix=time.time(),
                 job={k:job.get(k) for k in ('group','year','season','mode','draw')},
                 stages=[])
    lock = threading.RLock()
    stop = threading.Event()
    original = economics._solve_stage

    def snapshot():
        with lock:
            resource = process_resources()
            elapsed = time.monotonic()-started
            state.update(resource, elapsed_seconds=elapsed,
                         cpu_percent_average=100*(resource['cpu_seconds']-initial['cpu_seconds'])/max(elapsed,.001))
            state['stage_elapsed_seconds'] = max(0, time.time()-state['stage_started_unix'])
            if state.get('log_file'):
                log = Path(state['log_file'])
                retry = log.with_name(log.name.replace('.log', '_presolve_off.log'))
                if retry.exists() and retry.stat().st_mtime >= state['stage_started_unix']:
                    log = retry
                state['gap_log_file'] = str(log)
                state['gap_percent'] = log_gap(log)
            save(folder/'execution_progress.json', state)

    def observed(n, directory, log_name, options, attempts):
        tick = time.monotonic()
        with lock:
            if not state['stages']:
                # Includes case/profile preparation and constraint construction.
                state.setdefault('pre_solver_seconds', tick-started)
            state.update(stage=log_name.removesuffix('_solver.log'),
                         stage_started_unix=time.time(), log_file=str(Path(directory)/log_name),
                         gap_percent=None)
        snapshot()
        record = dict(stage=log_name, directory=str(directory))
        try:
            result = original(n, directory, log_name, options, attempts)
            record['status'] = list(result)
            try:
                gap = float(n.model.solver_model.getInfo().mip_gap)
                record['gap'] = gap if math.isfinite(gap) else None
            except (AttributeError, TypeError, ValueError):
                record['gap'] = None
            return result
        except BaseException as error:
            record['error'] = str(error)
            raise
        finally:
            record['seconds'] = time.monotonic()-tick
            with lock:
                state['stages'].append(record)
                state.update(stage='between stages / validation', stage_started_unix=time.time())
            snapshot()

    def sample():
        while not stop.wait(2):
            snapshot()

    economics._solve_stage = observed
    snapshot()
    thread = threading.Thread(target=sample, name='case-metrics', daemon=True)
    thread.start()
    try:
        yield state
        state['status'] = 'completed'
    except BaseException:
        state['status'] = 'failed'
        raise
    finally:
        economics._solve_stage = original
        stop.set()
        thread.join()
        state.update(stage=state['status'], stage_started_unix=time.time())
        snapshot()
        state['solver_total_seconds'] = sum(s['seconds'] for s in state['stages'])
        state['non_solver_seconds'] = max(0, state['elapsed_seconds']-state['solver_total_seconds'])
        save(folder/'execution_metrics.json', state)


def active_status(job):
    state = read(Path(job['folder'])/'execution_progress.json')
    if state.get('started_unix', 0) < job.get('_submitted_unix', 0):
        return {}
    if state:
        state['telemetry_age_seconds'] = max(0, time.time()-(Path(job['folder'])/'execution_progress.json').stat().st_mtime)
    return state
