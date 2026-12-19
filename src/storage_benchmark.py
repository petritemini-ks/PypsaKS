"""Bounded benchmarks run in isolated children; never publication results."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def one_case(folder, year, hours):
    from .research_cli import parser, load_settings, solve_case, write_json
    from .data_io import read_all
    from .profiles import build_scenario_profiles
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    args = parser().parse_args([]); _, a, ev, mc = load_settings(args)
    a['operation']['solver_time_limit_seconds'] = 90.
    profile = build_scenario_profiles(read_all(), year)
    if hours == 72: profile = profile[profile.index.month == 7].iloc[:72].copy()
    case = dict(year=year, period='annual', mode='v2g', participation=ev['participation'],
        variant='benchmark_only', assumptions=a, ev=dict(ev, mode='v2g'), priority=True)
    record = dict(year=year, hours=hours, limit_per_stage_seconds=90)
    started = time.monotonic()
    try:
        row = solve_case((case, profile, mc, 0 if hours == 8760 else None, folder, args.cost_gap))
        record.update(status='passed', balance_error_mw=row['Maximum_Balance_Error_MW'],
                      storage_mode=row['Storage_Mode'], cost_gap=row['Cost_MIP_Gap'])
    except Exception as error:
        record.update(status='not_completed', error=str(error))
    record['wall_seconds'] = time.monotonic()-started
    write_json(folder/'timing.json', record)


def run(out):
    from parallel_runtime import available_memory, GIB
    from run_all import save, ROOT
    base = Path(out)/'benchmark'; base.mkdir(parents=True, exist_ok=True); records = []
    for hours in (72, 8760):
        for year in (2030, 2035):
            folder = base/f'{year}_{hours}h'; folder.mkdir(parents=True, exist_ok=True)
            started = time.monotonic(); reason = None
            print(f'[BENCHMARK] {year}, {hours} hours; isolated process; 90 seconds per stage.', flush=True)
            command = [sys.executable, '-u', '-m', 'src.storage_benchmark', str(folder), str(year), str(hours)]
            with (folder/'process.log').open('w', encoding='utf-8') as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                try:
                    while child.poll() is None:
                        free = available_memory()
                        if free is not None and free < 3*GIB:
                            reason = 'Stopped benchmark to preserve 3 GiB free physical memory'; break
                        if time.monotonic()-started > 360:
                            reason = 'Benchmark wall-time cap reached'; break
                        time.sleep(2)
                finally:
                    if child.poll() is None: child.terminate()
                    child.wait()
            if (folder/'timing.json').exists():
                record = json.loads((folder/'timing.json').read_text())
            else:
                record = dict(year=year, hours=hours, status='not_completed',
                    error=reason or f'Worker ended without a result (exit {child.returncode})',
                    wall_seconds=time.monotonic()-started)
            records.append(record)
            save(base/'benchmark_report.json', dict(cases=records, publication_results=False,
                interpretation='Bounded timings only. Partial/non-optimal cases are rejected. Unfinished annual cases do not support a full-study runtime estimate.'))
            print(f'[BENCHMARK] {year} {hours}h: {record["status"]}; {record["wall_seconds"]:.1f} seconds.', flush=True)
    if any(r['status'] != 'passed' for r in records if r['hours'] == 72):
        raise RuntimeError('Storage physics smoke check failed; see benchmark report')


if __name__ == '__main__':
    from parallel_runtime import limit_math_threads
    limit_math_threads()
    one_case(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
