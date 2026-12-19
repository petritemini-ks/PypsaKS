"""PypsaKS main study: open this file in Spyder and press F5.

Monte Carlo draws per future year are set by DRAWS below (1,000 for the main
study; 2,044 cases in total). Pressing F5 again always continues an unfinished
run of the same code and keeps every finished case, so a power cut, a server
restart or a closed session costs only the cases that were being solved.

For a run of many hours it is safer not to depend on Spyder or on the remote
desktop session at all. From a terminal in this folder:

    bash start_main_run.sh      start (or continue) in the background
    bash run_status.sh          how far it is, any time

How much of the machine is used is decided from the machine itself. On a large
server (48 or more hardware threads) many cases are solved at the same time,
one solver thread each. On a laptop the settings size themselves down.

Use --check to inspect the plan without running any cases.
"""
import importlib.util
import os
import sys
from pathlib import Path

# Monte Carlo draws per future year. To run in steps (250 first, then 1,000) do
# not edit this file between the steps - an edited file counts as new code and
# starts a new run. Give the number when starting instead:
#     bash start_main_run.sh 250      and later      bash start_main_run.sh 1000
DRAWS = int(os.environ.get('KOSOVO_DRAWS', 1000))
TEST_DRAWS = DRAWS  # earlier name, kept for anything that still reads it
LARGE_SERVER_THREADS = 48
# Admission limits for a large server, from the measured 12 December 2026 test:
# with weekly windows a full-year case holds about 1.4 GiB. These are limits,
# not targets: the queue measures memory and CPU before every start.
SERVER_MEMORY_SETTINGS = {
    'KOSOVO_COLD_START_GIB': '3',      # reserved per annual case before it is measured
    'KOSOVO_ANNUAL_FLOOR_GIB': '1.5',  # lowest reserve once the case has been measured
    'KOSOVO_MAX_WARMING': '8',         # annual cases allowed to start at the same time
    'KOSOVO_POOL_MEMORY_GB': '118',    # most memory the whole study may plan for (server: 134 GB)
}
# The solver gains little from a second thread, so more cases at once finish
# the study sooner: 56 cases x 1 thread on a 64-thread server, 8 threads spare.
SERVER_OPTIONS = ['--workers', '56', '--solver-threads', '1']
LAPTOP_OPTIONS = ['--workers', '0', '--solver-threads', '4']  # 0 = size from this computer
LARGE_SERVER = (os.cpu_count() or 1) >= LARGE_SERVER_THREADS

if LARGE_SERVER:  # Before the launcher is imported: its limits are read at import.
    for _name, _value in SERVER_MEMORY_SETTINGS.items():
        os.environ.setdefault(_name, _value)


STALLED_RESTARTS = 3  # restarts in a row that finish no new case before giving up
UNFINISHED = ('planned', 'running', 'failed', 'interrupted')


def _load(root, name, file):
    spec = importlib.util.spec_from_file_location(name, root/file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unfinished_run(root):
    """Newest run of this exact code, data and sample size that did not finish.

    A power cut or a closed session leaves the run marked 'running'. Finished
    cases in it are kept, so continuing is always cheaper than starting again.
    """
    import json
    named = os.environ.get('KOSOVO_ACCEPT_CODE_CHANGE')  # a reviewed correction continues this run
    if named and (root/'outputs'/named/'run_manifest.json').is_file():
        state = json.loads((root/'outputs'/named/'run_manifest.json').read_text())
        if state.get('status') in UNFINISHED:
            return root/'outputs'/named
    current = _load(root, 'kosovo_pypsa1000_run_all', 'run_all.py').fingerprint()
    folders = sorted((root/'outputs').glob('run_*'), key=lambda f: f.name, reverse=True)
    for folder in folders:
        manifest = folder/'run_manifest.json'
        if not manifest.is_file():
            continue
        try:
            state = json.loads(manifest.read_text())
        except ValueError:
            continue
        signature = state.get('signature', {})
        if (state.get('status') in UNFINISHED and signature.get('hashes') == current
                and isinstance(signature.get('n'), int) and signature['n'] <= DRAWS):
            return folder
    return None


def main(argv=None):
    root = Path(__file__).resolve().parent
    for cached in ('parallel_runtime', 'src.adaptive_queue'):
        sys.modules.pop(cached, None)  # Re-read the limits in a reused Spyder kernel.
    options = ['--n', str(DRAWS), '--performance', 'server-max'] + (SERVER_OPTIONS if LARGE_SERVER else LAPTOP_OPTIONS)
    extra = list(sys.argv[1:] if argv is None else argv)
    if extra:  # explicit options: behave exactly as asked, no automatic continuation
        return _load(root, 'kosovo_pypsa1000_launcher', 'launch_storage.py').main([*options, *extra])
    stalled = 0; finished_before = None
    while True:
        previous = unfinished_run(root)
        if previous:
            print(f'[CONTINUE] Unfinished run found: {previous.name}. Finished cases are kept; only the rest is solved.', flush=True)
        # Load this package's launcher explicitly, even in a reused Spyder kernel.
        module = _load(root, 'kosovo_pypsa1000_launcher', 'launch_storage.py')
        try:
            return module.main([*options, *(['--resume', str(previous)] if previous else [])])
        except RuntimeError as error:
            # Restart for as long as each attempt finishes new cases. A run that
            # stops again and again without progress has a real fault: stop and show it.
            current = unfinished_run(root)
            finished = sum(1 for _ in current.rglob('case_complete.json')) if current else 0
            stalled = stalled+1 if finished_before is not None and finished <= finished_before else 0
            finished_before = finished
            if current is None or stalled >= STALLED_RESTARTS:
                raise
            print(f'[RESTART] A stage stopped: {str(error).splitlines()[0]}', flush=True)
            print(f'[RESTART] {finished} cases are finished and kept. Continuing the same run in 30 seconds.', flush=True)
            import time; time.sleep(30)


if __name__ == '__main__':
    result = main()
    if result:
        raise SystemExit(result)
