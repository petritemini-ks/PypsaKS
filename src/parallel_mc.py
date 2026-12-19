"""Spawn-safe bounded process scheduling; only the parent writes shared tables."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing
import os
from pathlib import Path
import traceback
import time
from .execution_metrics import monitor, active_status, save
from .adaptive_queue import Admission, MeasuredAdmission, RuntimeHistory
from parallel_runtime import SERVER_MEMORY_RESERVE_GIB

_CONTEXT = None


def initialize(context):
    from parallel_runtime import limit_math_threads, solver_thread_count
    limit_math_threads()
    config = context.get('_execution', {})
    os.environ['KOSOVO_SOLVER_THREADS'] = str(solver_thread_count(
        config.get('solver_threads_per_worker'), config.get('performance')))
    global _CONTEXT
    _CONTEXT = context


def solve_job(job):
    from .shared_queue import solve_shared_job
    from contextlib import redirect_stdout, redirect_stderr
    folder = Path(job['folder']); folder.mkdir(parents=True, exist_ok=True)
    # Solver diagnostics for concurrent cases must not interleave in the console.
    with (folder/'worker.log').open('a', encoding='utf-8') as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                with monitor(folder, job):
                    row, action = solve_shared_job(job, _CONTEXT)
                return row, action, os.getpid()
            except BaseException:
                traceback.print_exc()
                raise


def case_label(job):
    if job.get('group') == 'participation':
        return f"participation {job['case']['participation']:.0%}"
    return 'deterministic' if job['draw'] is None else f"sample {job['draw']+1}"


def completed_jobs(jobs, context, workers, progress=None):
    """Keep at most workers futures in flight; surface failures with case identity."""
    if not jobs:
        return
    workers = min(workers, len(jobs))
    pool = ProcessPoolExecutor(max_workers=workers,
        mp_context=multiprocessing.get_context('spawn'), initializer=initialize, initargs=(context,), max_tasks_per_child=1)
    pending = {}; waiting = list(jobs); retry = []
    config = context.get('_execution', {})
    admission = Admission() if config.get('adaptive') else None
    maximum = admission is not None and config.get('performance') in ('maximum', 'server-max')
    memory_signature = None
    if maximum:
        from .case_cache import digest, engine_digest
        from parallel_runtime import solver_thread_count
        memory_signature = digest(dict(engine=engine_digest(),
            solver_threads=solver_thread_count(config.get('solver_threads_per_worker'), config.get('performance')),
            assumptions=context.get('assumptions'), ev=context.get('ev'),
            mc={k:v for k,v in context.get('mc',{}).items() if k not in ('n_simulations','random_seed')},
            profile_hours={str(y):len(p) for y,p in context.get('profiles',{}).items() if y in (2030,2035)}))
    history = RuntimeHistory(config.get('history_file'), memory_signature=memory_signature)
    if maximum:
        admission = MeasuredAdmission(history)
        admission.reserve = float(SERVER_MEMORY_RESERVE_GIB) if config.get('performance') == 'server-max' else 16.
        if config.get('performance') == 'server-max':
            admission.use_server_max_memory()
    def report():
        active = list(pending.values())
        if progress: progress(active, len(waiting))
        if config.get('queue_file'):
            save(config['queue_file'], dict(worker_limit=workers, waiting=len(waiting),
                active=[dict(folder=j['folder'], **active_status(j)) for j in active],
                admission=admission.last if admission else None))
    def fill():
        nonlocal waiting
        waiting = history.order(waiting)
        if admission: admission.sample_cpu()
        while waiting and len(pending) < workers:
            chosen = 0
            if maximum:
                # A large annual case must not block a smaller seasonal case
                # that can run safely in the available memory.
                chosen = next((i for i,j in enumerate(waiting)
                               if admission.allow(list(pending.values()), j)), None)
                if chosen is None: break
            elif admission and not admission.allow(list(pending.values())): break
            job = waiting.pop(chosen)
            job = dict(job, _submitted_unix=time.time())
            pending[pool.submit(solve_job, job)] = job
            if maximum: admission.admitted()
            print(f'[QUEUE] {job.get("group", "case")} | {job["year"]} {job["season"]} {job["mode"]} | {case_label(job)}', flush=True)
        report()
    def heartbeat():
        print(f'[QUEUE RUNNING] {len(pending)} active; {len(waiting)} waiting; limit {workers}', flush=True)
        for job in pending.values():
            state = active_status(job)
            gap = state.get('gap_percent')
            rss = state.get('rss_GiB')
            print(f'  {job.get("group", "case")} {job["year"]} {job["season"]} {job["mode"]} {case_label(job)}'
                  f' | PID {state.get("pid", "starting")} | {state.get("stage", "starting")}'
                  f' | elapsed {state.get("elapsed_seconds", 0)/60:.1f} min'
                  f' | stage {state.get("stage_elapsed_seconds", 0)/60:.1f} min'
                  + (f' | gap {gap:g}%' if gap is not None else '')
                  + (f' | RAM {rss:.2f} GiB' if rss is not None else '')
                  + (f' | telemetry {state["telemetry_age_seconds"]:.0f}s old' if state.get('telemetry_age_seconds',0)>10 else ''), flush=True)
        if waiting and admission and not admission.last.get('allowed', True):
            print('[ADMISSION WAIT] ' + '; '.join(admission.last['reasons']), flush=True)
        report()
    try:
        fill()
        last_heartbeat = time.monotonic()
        while pending or waiting or retry:
            if not pending and not waiting:
                print(f'[RETRY] {len(retry)} failed case(s) are tried once more.', flush=True)
                waiting, retry = retry, []
                fill()
                continue
            if pending:
                # Refresh live RAM and admit staggered workers promptly.
                finished, _ = wait(pending, timeout=5 if maximum else 30, return_when=FIRST_COMPLETED)
            else:
                # Remain alive when every job is waiting for resources.
                heartbeat()
                time.sleep(5)
                finished = set()
            if not finished:
                if pending and time.monotonic()-last_heartbeat >= 30:
                    heartbeat()
                    last_heartbeat = time.monotonic()
            for future in finished:
                job = pending.pop(future)
                try:
                    row, action, pid = future.result()
                except Exception as error:
                    from concurrent.futures.process import BrokenProcessPool
                    message = (f'Queued case failed: {job["year"]} {job["season"]} '
                        f'{job["mode"]} {case_label(job)}. Cause: {error}. '
                        f'See {job["folder"]}/worker.log')
                    # A killed worker breaks the whole pool: stop this stage; the
                    # launcher continues the same run and keeps finished cases.
                    # Any other failure is set aside so the other cases go on,
                    # and is tried once more at the end. No case is ever dropped.
                    if isinstance(error, BrokenProcessPool) or job.get('_attempt', 0) >= 1:
                        raise RuntimeError(message) from error
                    print('[CASE FAILED] '+message+' It will be tried again after the other cases.', flush=True)
                    retry.append({**{k: v for k, v in job.items() if k != '_submitted_unix'}, '_attempt': 1})
                    continue
                history.record(job, action)
                yield job, row, action, pid
            fill()
    except BaseException:
        for process in list((getattr(pool, '_processes', None) or {}).values()):
            if process.is_alive(): process.terminate()
        raise
    finally:
        for future in pending: future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
