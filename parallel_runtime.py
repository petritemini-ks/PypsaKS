"""Conservative Monte Carlo concurrency; no scientific settings live here."""
import ctypes
import os
import json
from pathlib import Path
import shutil
import subprocess
import sys

GIB = 1024**3
SOLVER_THREADS = 2  # Default for the original launchers.
# User-facing GB limits are decimal; telemetry remains explicitly labelled GiB.
# Each limit can be raised for a larger server with an environment variable;
# the defaults below are the original values.
SERVER_MEMORY_RESERVE_GB = float(os.environ.get('KOSOVO_SYSTEM_RESERVE_GB', 5))
SERVER_MEMORY_BUDGET_GB = float(os.environ.get('KOSOVO_POOL_MEMORY_GB', 110))
COLD_START_GIB = float(os.environ.get('KOSOVO_COLD_START_GIB', 12))
ANNUAL_FLOOR_GIB = float(os.environ.get('KOSOVO_ANNUAL_FLOOR_GIB', 4))
MAX_WARMING = int(os.environ.get('KOSOVO_MAX_WARMING', 1))
SERVER_MEMORY_RESERVE_GIB = SERVER_MEMORY_RESERVE_GB * 10**9 / GIB
SERVER_MEMORY_BUDGET_GIB = SERVER_MEMORY_BUDGET_GB * 10**9 / GIB


def _windows_api():
    """kernel32 calls used to read process memory on Windows (no extra packages)."""
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)

    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]

    class Entry(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', ctypes.c_size_t), ('th32ModuleID', wintypes.DWORD),
                    ('cntThreads', wintypes.DWORD), ('th32ParentProcessID', wintypes.DWORD),
                    ('pcPriClassBase', wintypes.LONG), ('dwFlags', wintypes.DWORD),
                    ('szExeFile', wintypes.WCHAR * 260)]

    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    kernel32.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    for name in ('Process32FirstW', 'Process32NextW'):
        getattr(kernel32, name).restype = wintypes.BOOL
        getattr(kernel32, name).argtypes = (wintypes.HANDLE, ctypes.POINTER(Entry))
    return kernel32, Counters, Entry


def windows_process_memory(pid=None):
    """(resident bytes, peak resident bytes) of one Windows process, or None."""
    try:
        kernel32, Counters, _ = _windows_api()
        handle = kernel32.GetCurrentProcess() if pid is None else kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return None
        try:
            counters = Counters(); counters.cb = ctypes.sizeof(counters)
            if not kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return None
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
        finally:
            if pid is not None:
                kernel32.CloseHandle(handle)
    except (OSError, AttributeError, ValueError):
        return None


def windows_tree_memory(root_pid):
    """Resident bytes of a Windows process and all its descendants, or None."""
    try:
        kernel32, _, Entry = _windows_api()
        snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)
        if snapshot in (None, 0, ctypes.c_void_p(-1).value):
            return None
        children = {}
        try:
            entry = Entry(); entry.dwSize = ctypes.sizeof(entry)
            more = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while more:
                children.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
                more = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snapshot)
        total, seen, pending = 0, set(), [int(root_pid)]
        while pending:
            pid = pending.pop()
            if pid in seen:
                continue
            seen.add(pid)
            memory = windows_process_memory(pid)
            if memory is None:
                if pid == int(root_pid):
                    return None
                continue  # A child that exited during the sample is harmless.
            total += memory[0]
            pending.extend(children.get(pid, []))
        return total
    except (OSError, AttributeError, ValueError):
        return None


def psutil_tree_memory(root_pid):
    """Same measurement through psutil when it happens to be installed."""
    try:
        import psutil
        root = psutil.Process(int(root_pid)); total = root.memory_info().rss
        for child in root.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total
    except Exception:
        return None


def process_tree_memory(root_pid=None, proc_root='/proc'):
    """Resident bytes for the scheduler and all descendants, including idle workers.

    RSS can count shared pages twice, making this budget conservative. Inspect
    every thread's children: the executor manager can spawn outside the main
    thread. A child exiting during the sample is harmless; unreadable live
    processes make the measurement unavailable rather than silently too small.
    """
    root_pid = os.getpid() if root_pid is None else root_pid
    if os.name == 'nt':  # No /proc on Windows: read the same quantity from the Windows API.
        value = windows_tree_memory(root_pid)
        return value if value is not None else psutil_tree_memory(root_pid)
    base = Path(proc_root)
    total, seen, pending = 0, set(), [root_pid]
    try:
        page_size = os.sysconf('SC_PAGE_SIZE')
        while pending:
            pid = pending.pop()
            if pid in seen:
                continue
            seen.add(pid)
            directory = base/str(pid)
            try:
                rss = int((directory/'statm').read_text().split()[1])*page_size
                child_files = list((directory/'task').glob('*/children'))
                if not child_files:
                    if not directory.exists() and pid != root_pid:
                        continue
                    return None
                children = set()
                for path in child_files:
                    try:
                        children.update(int(value) for value in path.read_text().split())
                    except FileNotFoundError:
                        pass  # A thread can finish while its process stays live.
                total += rss
                pending.extend(children-seen)
            except FileNotFoundError:
                if pid == root_pid:
                    return None
        return total
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def solver_thread_count(requested=None, performance=None):
    """Resolve the per-process budget without changing native math libraries."""
    profile = performance or os.environ.get('KOSOVO_EXECUTION_PROFILE', 'balanced')
    value = requested if requested is not None else os.environ.get('KOSOVO_SOLVER_THREADS')
    if value is None:
        value = 4 if profile == 'server-max' else SOLVER_THREADS
    if isinstance(value, bool) or str(value) != str(int(value)) or int(value) < 1:
        raise ValueError('Solver threads must be a positive integer')
    return min(int(value), available_cpus())


MODEL_IMPORTS = 'import pypsa, linopy, highspy'


def _has_model_packages(executable):
    """True when this Python can import the optimization packages."""
    try:
        subprocess.run([str(executable), '-c', MODEL_IMPORTS], capture_output=True, text=True, timeout=120,
                       check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def find_model_python():
    """Without an explicit setting, use the first installed Python that has the model packages.

    Order: the Python running this launcher (Spyder's kernel), then the Windows
    launcher's Python 3.12, then python/python3 on PATH. Nothing is installed.
    Falls back to the launcher's own Python so the usual error still explains what is missing.
    """
    candidates = [Path(sys.executable)]
    for command in (['py', '-3.12'], ['py'], ['python'], ['python3']):
        if shutil.which(command[0]) is None:
            continue
        try:
            found = subprocess.run([*command, '-c', 'import sys; print(sys.executable)'], capture_output=True,
                                   text=True, timeout=60, check=True,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        if found and Path(found).is_file() and Path(found) not in candidates:
            candidates.append(Path(found))
    for candidate in candidates:
        if _has_model_packages(candidate):
            return candidate
    return Path(sys.executable)


def select_worker_python(root):
    """Keep Spyder's kernel separate from the scientific worker environment.

    An explicit configuration must be valid: never silently fall back to an
    incompatible environment. No packages are installed or environments changed.
    """
    root = Path(root)
    configured = os.environ.get('KOSOVO_PYTHON', '').strip()
    settings = root / 'python_environment.txt'
    if not configured and settings.is_file():
        configured = settings.read_text(encoding='utf-8-sig').strip()
    local = root / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    executable = Path(configured).expanduser() if configured else (local if local.is_file() else find_model_python())
    if not executable.is_absolute():
        executable = root / executable
    if not executable.is_file():
        raise RuntimeError(f'Configured Python does not exist: {executable}. '
                           'Set python_environment.txt to your Python 3.12 environment executable.')
    try:
        probe = subprocess.run([str(executable), '-c',
            'import json,sys; print(json.dumps(list(sys.version_info[:3])))'],
            capture_output=True, text=True, timeout=30, check=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        version = json.loads(probe.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError(f'Cannot start configured Python: {executable}. {exc}') from exc
    if tuple(version[:2]) < (3, 11):
        raise RuntimeError(f'Python {".".join(map(str, version))} at {executable} is too old. '
            'The fresh-process Monte Carlo scheduler requires Python >=3.11; this package was tested on 3.12. '
            'Put the full path of a Python 3.12 environment with requirements.txt installed '
            'in python_environment.txt beside main.py. Spyder itself can remain in its existing environment.')
    print(f'[ENVIRONMENT] Workers: Python {".".join(map(str, version))} | {executable}', flush=True)
    return str(executable)


def available_memory():
    if os.name == 'nt':
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in (
                    'total_physical', 'available_physical', 'total_page', 'available_page',
                    'total_virtual', 'available_virtual', 'extended_virtual')]
        status = MemoryStatus(); status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available_physical
    else:
        try:
            fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
            available = int(fields['MemAvailable'].split()[0]) * 1024
            # Account for container/service memory ceilings, including ancestors.
            for directory in cgroup_directories():
                maximum = (directory/'memory.max').read_text().strip() if (directory/'memory.max').is_file() else 'max'
                if maximum != 'max':
                    used = int((directory/'memory.current').read_text())
                    available = min(available, max(0, int(maximum)-used))
            return available
        except (OSError, ValueError, KeyError):
            pass
        try:
            return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        except (ValueError, OSError, AttributeError):
            pass
    return None


def cgroup_directories():
    """Current cgroup v2 and parents; read-only and optional on non-Linux hosts."""
    try:
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            if line.startswith('0::'):
                base = Path('/sys/fs/cgroup')
                path = base / line.split('::', 1)[1].lstrip('/')
                if not path.is_dir(): return []
                return [path, *[p for p in path.parents if p == base or base in p.parents]]
    except OSError:
        pass
    return []


def available_cpus():
    cpus = os.cpu_count() or 1
    try:
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    for directory in cgroup_directories():
        try:
            quota, period = (directory/'cpu.max').read_text().split()
            if quota != 'max': cpus = min(cpus, max(1, int(quota)//int(period)))
        except (OSError, ValueError):
            pass
    return cpus


def physical_cpus():
    """Count physical cores in this process's affinity mask; fail conservatively."""
    try:
        allowed = os.sched_getaffinity(0)
        cores = set()
        for cpu in allowed:
            topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            cores.add(((topology/'physical_package_id').read_text().strip(),
                       (topology/'core_id').read_text().strip()))
        return max(1, min(len(cores), available_cpus()))
    except (OSError, AttributeError, ValueError):
        return max(1, available_cpus()//2)


def worker_plan(requested=0, annual=False, *, adaptive=False, performance=None, solver_threads=None):
    """Plan a CPU ceiling; the adaptive queue separately admits each worker.

    server-max uses available logical CPUs, a 110 GB pool budget and 5 GB reserve.
    An explicit worker request can share CPUs up to a 1.5x solver-thread budget;
    automatic sizing retains one solver-thread allowance per logical CPU.
    Original profiles retain their 16 GiB annual reserve and CPU limits.
    """
    if requested < 0:
        raise ValueError('workers must be zero (automatic) or positive')
    cpus = available_cpus()
    profile = performance or os.environ.get('KOSOVO_EXECUTION_PROFILE', 'balanced')
    if profile not in ('balanced', 'maximum', 'server-max'):
        raise ValueError('Unknown execution performance profile')
    threads = solver_thread_count(solver_threads, profile)
    memory = available_memory()
    cpu_reserve = min(8, cpus // 4) if annual else 0
    cpu_limit = max(1, (cpus-cpu_reserve) // threads)
    budget = COLD_START_GIB if annual else 2
    reserve = (SERVER_MEMORY_RESERVE_GIB if adaptive and profile == 'server-max' else 16) if annual else 2
    memory_limit = max(1, int((memory - reserve*GIB) // (budget*GIB))) if memory is not None else 1
    workers = max(1, min(requested or (8 if annual else 4), cpu_limit, memory_limit))
    physical = physical_cpus() if annual and adaptive and profile in ('maximum', 'server-max') else None
    if physical is not None:
        # This is a ceiling, NOT simultaneous admission. The adaptive queue
        # checks RAM/CPU before every launch and can grow beyond startup RAM.
        # Most MIP root work uses one thread despite a four-thread allowance.
        # Explicit server-max requests may share CPUs, bounded to 1.5x the
        # logical-CPU budget. Automatic sizing and other profiles stay unchanged.
        # Every additional process still requires measured RAM/CPU admission.
        physical_reserve = min(4, physical//4)
        if profile == 'server-max':
            cpu_reserve = 0
            cpu_limit = max(1, cpus // threads)
            if requested:
                cpu_limit = max(cpu_limit, (3 * cpus) // (2 * threads))
        else:
            cpu_limit = min(max(1, cpus // threads), 16 if physical >= 32 else
                            max(1, (physical-physical_reserve)//threads))
        workers = min(requested or cpu_limit, cpu_limit)
    return dict(requested=requested, workers=workers, logical_cpus=cpus,
                available_memory_GiB=None if memory is None else round(memory/GIB, 2),
                solver_threads_per_worker=threads, solver_thread_ceiling=workers*threads,
                native_math_threads_per_worker=1,
                memory_budget_GiB_per_worker=budget, reserved_memory_GiB=reserve, annual=annual, reserved_cpu_threads=cpu_reserve,
                memory_budget_GB_total=SERVER_MEMORY_BUDGET_GB if adaptive and profile == 'server-max' else None,
                performance_profile=profile if adaptive else 'balanced', physical_cores=physical,
                admission_required=physical is not None,
                initial_memory_worker_limit=memory_limit)


def limit_math_threads():
    # Set before importing NumPy/SciPy in each isolated Monte Carlo process.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
