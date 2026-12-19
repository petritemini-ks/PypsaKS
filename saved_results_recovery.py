"""Recover saved output with a verified, immutable copy of its original engine.

Only cases listed as failed are retried. The solver time budget may increase;
physical inputs, priorities, tolerances and completed case files stay unchanged.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent


def process_alive(pid):
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x100000, False, int(pid))
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 258
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def checksums(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(folder).rglob('*')) if p.is_file()}


def activate(out):
    config = read(out/'recovery/source_snapshot.json')
    frozen = out/'recovery/frozen_engine'
    # Check all archived code/data before importing any scientific module.
    for name, sha in config['source_hashes'].items():
        p = frozen/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise ValueError('Frozen source or inputs changed: '+name)
    sys.path.insert(0, str(frozen))
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['MPLCONFIGDIR'] = str(out/'recovery/mplconfig')
    from parallel_runtime import limit_math_threads
    limit_math_threads()
    import annual_experiments as ae
    if ae.code_hash() != config['annual_code_hash']:
        raise ValueError('Archived annual engine fingerprint changed')
    return ae, config


def retry_jobs(jobs, failures):
    ids = [f['case_id'] for f in failures]
    if len(ids) != len(set(ids)) or not set(ids).issubset({j['id'] for j in jobs}):
        raise ValueError('Unknown or duplicate failed case IDs')
    return [j for j in jobs if j['id'] in ids]


def retry(out, seconds):
    ae, config = activate(out)
    from study_runner import make_jobs, solve_job
    import pandas as pd
    base = out/'annual_studies'
    old_progress = read(base/'progress.json')
    jobs = make_jobs(out)
    pending = retry_jobs(jobs, old_progress['failed'])
    if not pending:
        raise ValueError('No failed annual cases to retry')
    selected = {j['id'] for j in pending}
    preserved = {}
    rows = []
    for job in jobs:
        if job['id'] in selected:
            continue
        folder = Path(job['folder'])
        row, _ = ae.verify_completed(folder, 8760, job['id'],
                                     expected_code_hash=config['annual_code_hash'])
        rows.append(row)
        preserved[job['id']] = checksums(folder)
    state = dict(status='running', pid=os.getpid(), retry_cases=sorted(selected),
                 completed_cases_preserved=len(rows), time_limit_seconds=seconds,
                 original_time_limit_seconds=1200, accuracy_targets_unchanged=True,
                 physical_inputs_unchanged=True, started_at=time.time())
    state_path = out/'recovery/retry_status.json'
    write(state_path, state)
    write(out/'recovery/preserved_case_checksums.json', preserved)
    for job in pending:
        original = Path(job['folder'])
        audit = read(original/'case_audit.json')
        if audit['status'] != 'failed':
            raise ValueError('Refusing to overwrite a non-failed annual case')
        expected = dict(case=job['case'], draw=job['draw'], hours=job['hours'],
                        seed=job['mc']['random_seed'], code_hash=job['code_hash'],
                        cost_gap=job['cost_gap'])
        if expected != audit['spec'] or ae.digest(expected) != audit['signature']:
            raise ValueError('Failed case does not match the archived original plan')
        job = copy.deepcopy(job)
        previous_limit = job['case']['assumptions']['operation']['solver_time_limit_seconds']
        if seconds <= previous_limit:
            raise ValueError('Retry time budget must exceed the original time budget')
        job['case']['assumptions']['operation']['solver_time_limit_seconds'] = seconds
        attempt = out/'recovery/attempts'/str(time.time_ns())/job['id']
        attempt.mkdir(parents=True)
        job['folder'] = str(attempt)
        state.update(active_case=job['id'], attempt_folder=str(attempt))
        write(state_path, state)
        print(f'[RETRY ONLY] {job["id"]}; {len(rows)} completed cases retained; '
              f'{seconds:g} seconds per stage; unchanged accuracy targets.', flush=True)
        try:
            row, _ = solve_job(job)
        except BaseException as exc:
            state.update(status='failed', error=str(exc), ended_at=time.time())
            write(state_path, state)
            raise
        # Never replace the old failed folder until its replacement passes audits.
        ae.verify_completed(attempt, 8760, job['id'], expected_code_hash=config['annual_code_hash'])
        archive = out/'recovery/previous_failed_cases'/job['id']
        archive.parent.mkdir(parents=True, exist_ok=True)
        if archive.exists():
            raise ValueError('Prior failed-case archive already exists; inspect before adopting')
        original.rename(archive)
        shutil.copytree(attempt, original)
        rows.append(row)
        print('[RETRY VALIDATED] '+job['id'], flush=True)
    for case_id, hashes in preserved.items():
        if checksums(base/'cases'/case_id) != hashes:
            raise ValueError('Completed case files changed during recovery: '+case_id)
    if len(rows) != len(jobs):
        raise ValueError('Annual study set is incomplete')
    pd.DataFrame(rows).sort_values('Case_ID').to_csv(base/'results.csv', index=False)
    # Reporting uses archived model code, but outputs stay in the original run.
    import analysis.cost_intervals as ci
    ci.ROOT = ROOT
    ci.export(base)
    for filename in ('progress.json', 'completion.json'):
        source = base/filename
        if source.exists():
            shutil.copy2(source, out/'recovery'/('before_retry_'+filename))
    write(base/'progress.json', dict(completed=len(rows), failed=[], total=len(jobs),
          original_elapsed_seconds=old_progress.get('elapsed_seconds'),
          recovery_elapsed_seconds=time.time()-state['started_at']))
    write(base/'completion.json', dict(status='completed', cases=len(jobs), failed=[], hours=8760,
          recovered_cases=sorted(selected), completed_cases_preserved=len(preserved)))
    manifest = read(out/'run_manifest.json')
    if 'annual_studies' not in manifest['completed_stages']:
        manifest['completed_stages'].append('annual_studies')
    manifest['status'] = 'running'
    manifest['recovery'] = str(state_path)
    write(out/'run_manifest.json', manifest)
    state.update(status='annual_cases_completed', completed_cases_unchanged=True)
    write(state_path, state)
    from analysis.robustness_plots import run as robustness
    robustness(out)
    manifest['completed_stages'].append('robustness_figures')
    write(out/'run_manifest.json', manifest)
    from src.publication_plots import final_figures
    final_figures(out, manifest['signature']['n'])
    for stage in ('annual_figures', 'figures'):
        if stage not in manifest['completed_stages']:
            manifest['completed_stages'].append(stage)
    manifest.update(status='completed')
    manifest.pop('error', None)
    write(out/'run_manifest.json', manifest)
    state.update(status='completed', ended_at=time.time())
    write(state_path, state)
    print('[RECOVERY COMPLETE] All saved cases retained; all combined figures generated.', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--time-limit', type=float, default=7200)
    p.add_argument('--report-only', action='store_true')
    args = p.parse_args(argv)
    out = args.run.resolve()
    if not out.is_relative_to(ROOT/'outputs'):
        p.error('Choose an existing run inside this package outputs folder')
    if not 1200 < args.time_limit <= 86400:
        p.error('Use a finite time limit greater than 1200 and at most 86400 seconds')
    if args.report_only:
        activate(out)
        import analysis.cost_intervals as ci
        ci.ROOT = ROOT
        from analysis.robustness_plots import run
        from src.publication_plots import final_figures
        run(out)
        final_figures(out, read(out/'run_manifest.json')['signature']['n'])
        return
    status_file = out/'recovery/retry_status.json'
    if status_file.exists():
        state = read(status_file)
        if state.get('status') in ('running', 'annual_cases_completed') and process_alive(state['pid']):
            p.error('The failed-case recovery is already running. Do not start a duplicate solve.')
    retry(out, args.time_limit)


if __name__ == '__main__':
    main()
