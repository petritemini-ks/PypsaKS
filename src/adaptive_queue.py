"""Admission and historical scheduling only; never stop an active solver."""
import math
import statistics
import time
from pathlib import Path
from parallel_runtime import (available_memory, process_tree_memory, GIB, SERVER_MEMORY_BUDGET_GIB,
                              COLD_START_GIB, ANNUAL_FLOOR_GIB, MAX_WARMING)
from .execution_metrics import read, save, active_status


def family(job):
    participation = job.get('case', {}).get('participation')
    return '|'.join(map(str, (job.get('group','case'), job['year'], job['season'], job['mode'], participation)))


class Admission:
    def __init__(self, reserve=16., budget=12., busy_limit=.90):
        self.reserve, self.budget, self.busy_limit = reserve, budget, busy_limit
        self.previous_cpu = None
        self.cpu_busy = None
        self.last = {}
        self.budget_for = None

    def case_budget(self, job):
        return self.budget_for(job) if self.budget_for and job is not None else self.budget

    def sample_cpu(self):
        try:
            values = [int(v) for v in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
            current = (sum(values), values[3]+values[4])
            if self.previous_cpu:
                total = current[0]-self.previous_cpu[0]
                if total > 0:
                    self.cpu_busy = 1-(current[1]-self.previous_cpu[1])/total
            self.previous_cpu = current
        except (OSError, ValueError, IndexError):
            pass

    def allow(self, active, candidate=None):
        memory = available_memory()
        # Reserve the unused portion of each active case's budget, including
        # workers which have been submitted but have not started reporting.
        outstanding = 0.
        for job in active:
            state = active_status(job)
            rss = state.get('rss_GiB') if state.get('status') == 'running' else None
            budget = self.case_budget(job)
            if self.budget_for:
                peak = state.get('peak_rss_GiB')
                if isinstance(peak, (int,float)) and math.isfinite(peak) and peak > 0:
                    budget = max(budget, 1.5*peak+1.)
            outstanding += max(0., budget-(rss or 0.))
        new_budget = self.case_budget(candidate)
        required = self.reserve+new_budget+outstanding
        reasons = []
        if memory is None:
            reasons.append('available memory cannot be measured')
        elif memory/GIB < required:
            reasons.append(f'RAM available {memory/GIB:.1f} GiB; need {required:.1f} GiB including reserves')
        if self.cpu_busy is not None and self.cpu_busy > self.busy_limit:
            reasons.append(f'CPU busy {self.cpu_busy:.0%}; waiting for below {self.busy_limit:.0%}')
        if self.previous_cpu is not None and self.cpu_busy is None:
            reasons.append('collecting initial CPU sample')
        self.last = dict(allowed=not reasons, reasons=reasons,
            available_memory_GiB=None if memory is None else memory/GIB,
            reserved_future_growth_GiB=outstanding, required_memory_GiB=required,
            next_case_budget_GiB=new_budget,
            cpu_busy_fraction=self.cpu_busy)
        return not reasons


class MeasuredAdmission(Admission):
    """Stagger launches using fresh live peaks, with conservative cold starts.

    Admission estimates are not hard memory limits. Existing solvers are never
    killed or suspended. Missing/stale telemetry restores the cold reservation.
    """
    warmup_seconds = 60.
    stale_seconds = 15.
    launch_spacing_seconds = 5.
    max_warming = 2
    peak_factor = 1.5
    peak_extra_gib = 1.
    annual_floor_gib = 6.

    def __init__(self, history):
        super().__init__()
        self.history = history
        self.next_launch = 0.
        self.live_peaks = {}
        self.use_individual_live_peaks = False
        self.total_budget_gib = None
        self.pool_memory_sample = None
        self.next_pool_memory_sample = 0.
        self.use_available_host_ram = False

    def use_server_max_memory(self):
        """Use more RAM while retaining measured growth and stale-data guards."""
        self.peak_factor = 1.15
        self.peak_extra_gib = .25
        self.annual_floor_gib = ANNUAL_FLOOR_GIB
        self.use_individual_live_peaks = True
        self.total_budget_gib = SERVER_MEMORY_BUDGET_GIB
        self.use_available_host_ram = True
        self.max_warming = MAX_WARMING

    def pool_memory_gib(self):
        # A blocked queue can inspect many candidate cases in one fill pass.
        # Sample the process tree at most once a second, not once per candidate.
        now = time.monotonic()
        if now >= self.next_pool_memory_sample:
            value = process_tree_memory()
            self.pool_memory_sample = value/GIB if value is not None else None
            self.next_pool_memory_sample = now+1.
        return self.pool_memory_sample

    def historical_budget(self, job):
        return self.history.measured_memory_budget(job, factor=self.peak_factor,
            extra=self.peak_extra_gib, annual_floor=self.annual_floor_gib)

    @staticmethod
    def positive(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value > 0)

    def observation(self, job):
        state = active_status(job)
        rss, peak = state.get('rss_GiB'), state.get('peak_rss_GiB')
        age = state.get('telemetry_age_seconds')
        fresh = (state.get('status') == 'running' and self.positive(rss)
                 and self.positive(peak) and isinstance(age, (int, float))
                 and math.isfinite(age) and 0 <= age <= self.stale_seconds)
        elapsed = state.get('elapsed_seconds', 0)
        mature = (fresh and isinstance(elapsed, (int, float))
                  and math.isfinite(elapsed) and elapsed >= self.warmup_seconds
                  and state.get('stage') not in (None, 'preparing model'))
        cold = COLD_START_GIB if job['season'] == 'annual' else 2.
        floor = self.annual_floor_gib if job['season'] == 'annual' else 2.
        historical = self.historical_budget(job)
        identity = (job['folder'], job.get('_submitted_unix'))
        if fresh:
            self.live_peaks[identity] = max(self.live_peaks.get(identity, 0.), rss, peak)
        observed_peak = self.live_peaks.get(identity, 0.)
        measured = self.peak_factor*observed_peak+self.peak_extra_gib if observed_peak else 0.
        # Server-max uses each mature worker's own peak plus its growth margin.
        # Do not charge the largest completed case to every established worker.
        # Keep that full-lifecycle history for new, warming or stale workers.
        individual = self.use_individual_live_peaks and mature
        budget = max(floor if mature else cold,
                     0. if individual else historical or 0., measured)
        return dict(budget=budget, rss=rss if fresh else 0., mature=mature,
                    family=self.history.memory_family(job))

    def admitted(self):
        self.next_launch = time.monotonic()+self.launch_spacing_seconds

    def allow(self, active, candidate=None):
        if candidate is None:
            raise ValueError('Measured admission requires a candidate case')
        memory = available_memory()
        observations = [self.observation(job) for job in active]
        outstanding = sum(max(0., item['budget']-item['rss']) for item in observations)
        family_key = self.history.memory_family(candidate)
        evidence = [item['budget'] for item in observations
                    if item['mature'] and item['family'] == family_key]
        historical = self.historical_budget(candidate)
        if historical is not None:
            evidence.append(historical)
        new_budget = max(evidence) if evidence else (COLD_START_GIB if candidate['season'] == 'annual' else 2.)
        # Server-max may use currently available host RAM for another case.
        # Keep the full active growth allowance in the 110 GB pool forecast,
        # but do not also hold that whole allowance out of host MemAvailable.
        # Missing/stale/preparing workers still hold their full reservation;
        # at most one new worker warms up before another can be admitted.
        host_growth = (sum(max(0., item['budget']-item['rss'])
                           for item in observations if not item['mature'])
                       if self.use_available_host_ram else outstanding)
        required = self.reserve+host_growth+new_budget
        reasons = []
        pool_memory = projected_pool_memory = None
        if self.total_budget_gib is not None:
            pool_memory = self.pool_memory_gib()
            if pool_memory is None:
                reasons.append('total PyPSA worker-pool memory cannot be measured')
            else:
                pool_memory = max(pool_memory, sum(item['rss'] for item in observations))
                projected_pool_memory = pool_memory+outstanding+new_budget
                if projected_pool_memory > self.total_budget_gib:
                    reasons.append(f'PyPSA projected RAM {projected_pool_memory*GIB/10**9:.1f} GB; '
                                   f'pool budget {self.total_budget_gib*GIB/10**9:g} GB')
        if memory is None:
            reasons.append('available memory cannot be measured')
        elif memory/GIB < required:
            reasons.append(f'RAM available {memory/GIB:.1f} GiB; need {required:.1f} GiB including reserves')
        warming = sum(not item['mature'] for item in observations)
        if warming >= self.max_warming:
            reasons.append(f'waiting for fresh RAM measurements: {warming} workers warming or unmeasured')
        if time.monotonic() < self.next_launch:
            reasons.append('staggering worker starts (5 seconds apart)')
        if self.cpu_busy is not None and self.cpu_busy > self.busy_limit:
            reasons.append(f'CPU busy {self.cpu_busy:.0%}; waiting for below {self.busy_limit:.0%}')
        if self.previous_cpu is not None and self.cpu_busy is None:
            reasons.append('collecting initial CPU sample')
        self.last = dict(allowed=not reasons, reasons=reasons,
            policy='measured_ram', available_memory_GiB=None if memory is None else memory/GIB,
            reserved_future_growth_GiB=outstanding, required_memory_GiB=required,
            reserved_host_growth_GiB=host_growth,
            host_memory_basis=('current_available' if self.use_available_host_ram
                               else 'available_after_active_growth_reserve'),
            next_case_budget_GiB=new_budget, cpu_busy_fraction=self.cpu_busy,
            warming_workers=warming, measured_workers=len(observations)-warming,
            reserved_system_GiB=self.reserve, peak_growth_factor=self.peak_factor,
            peak_growth_extra_GiB=self.peak_extra_gib, annual_worker_floor_GiB=self.annual_floor_gib,
            active_memory_basis=('individual_live_peaks' if self.use_individual_live_peaks
                                 else 'family_and_live_peaks'),
            pool_memory_GiB=pool_memory, projected_pool_memory_GiB=projected_pool_memory,
            pool_memory_budget_GB=None if self.total_budget_gib is None else self.total_budget_gib*GIB/10**9,
            reserved_system_GB=self.reserve*GIB/10**9)
        return not reasons


class RuntimeHistory:
    def __init__(self, path=None, memory_signature=None):
        self.path = Path(path) if path else None
        self.samples = {}
        self.memory_signature = memory_signature
        self.peaks = {}
        if self.path:
            # Each run owns its history file; separate runs never overwrite one
            # another. Use a bounded set of previous runs as scheduling hints.
            siblings = sorted(self.path.parent.parent.glob('*/runtime_history.json'),
                              key=lambda p:p.stat().st_mtime)[-20:]
            for previous in siblings:
                if previous != self.path:
                    data = read(previous)
                    for key, values in data.get('families', {}).items():
                        if isinstance(values, list): self.samples[key] = values[-20:]
                    self.load_peaks(data)
            data = read(self.path)
            self.samples.update(data.get('families', {}))
            self.load_peaks(data)

    def load_peaks(self, data):
        if self.memory_signature and data.get('memory_signature') == self.memory_signature:
            for key, values in data.get('peak_rss_samples_GiB', {}).items():
                if isinstance(values, list):
                    valid = [v for v in values if isinstance(v,(int,float)) and math.isfinite(v) and v > 0]
                    # Keep the conservative history with the highest observed
                    # peak, rather than letting a later easy run erase it.
                    if valid and max(valid) >= max(self.peaks.get(key,[0])):
                        self.peaks[key] = valid

    @staticmethod
    def memory_family(job):
        return '|'.join(map(str,(job['year'],job['season'],job['mode'])))

    def memory_budget(self, job):
        annual = job['season'] == 'annual'
        fallback = COLD_START_GIB if annual else 2.
        values = self.peaks.get(self.memory_family(job), [])
        if not values: return fallback
        measured = 1.5*max(values)+1.
        # Lower an annual reservation only after three completed comparable
        # cases. Increase it immediately if a large peak is observed.
        if len(values) < 3: return max(fallback, measured)
        return max(6. if annual else 2., measured)

    def measured_memory_budget(self, job, *, factor=1.5, extra=1., annual_floor=6.):
        """Full-lifecycle peaks from compatible successful cases only."""
        values = self.peaks.get(self.memory_family(job), [])
        if not values:
            return None
        return max(annual_floor if job['season'] == 'annual' else 2., factor*max(values)+extra)

    def order(self, jobs):
        # Preserve the existing heuristic for unseen families. Measured families
        # run longest first; estimates affect order only, never result reuse.
        def key(job):
            samples = self.samples.get(family(job), [])
            valid = [v for v in samples if isinstance(v,(int,float)) and math.isfinite(v) and v > 0]
            return (0, -statistics.median(valid)) if valid else (1, 0)
        return sorted(jobs, key=key)

    def record(self, job, action):
        if action != 'DONE': return
        state = read(Path(job['folder'])/'execution_metrics.json')
        seconds = state.get('elapsed_seconds')
        if state.get('status') != 'completed' or not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds <= 0:
            return
        key = family(job)
        self.samples[key] = (self.samples.get(key, [])+[seconds])[-20:]
        peak = state.get('peak_rss_GiB')
        if self.memory_signature and isinstance(peak,(int,float)) and math.isfinite(peak) and peak > 0:
            key = self.memory_family(job)
            self.peaks.setdefault(key, []).append(peak)
        if self.path:
            save(self.path, dict(updated_unix=time.time(), families=self.samples,
                                 memory_signature=self.memory_signature,
                                 peak_rss_samples_GiB=self.peaks,
                                 purpose='Scheduling estimates only; not scientific result caching'))
