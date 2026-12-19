"""Content-checked completion records; partial and changed cases are never reused."""
import hashlib
import json
from pathlib import Path
from functools import lru_cache

ARTIFACTS = ('result.json', 'hourly.csv.gz', 'validation.json',
             'solver_audit.json', 'parameters_used.json')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
        default=lambda v: v.item() if hasattr(v, 'item') else str(v)).encode()).hexdigest()


@lru_cache(maxsize=1)
def engine_digest():
    from run_all import fingerprint
    return digest(fingerprint())


PERMIT = 'reviewed_code_change.json'


def code_change_permit(folder):
    """The run's record of a reviewed correction, if it covers the code now running."""
    for parent in [Path(folder), *Path(folder).parents][:8]:
        path = parent/PERMIT
        if path.is_file():
            permit = json.loads(path.read_text())
            return permit if permit.get('current_engine') == engine_digest() else None
    return None


def affected_by_correction(folder):
    """True when any solved period of the saved case had unserved energy.

    The 15 December 2026 correction changes the cost stage only in periods
    where the adequacy stage left unserved energy (kept or look-ahead hours).
    A case without any such period poses the identical problem under both
    versions and is kept; a case with one is solved again.
    """
    audit = json.loads((Path(folder)/'solver_audit.json').read_text())
    return any(stage.get('stage') == 'minimum_domestic_unserved_MWh' and abs(stage.get('objective') or 0.) > 1e-6
               for stage in audit.get('stages', []))


def identity(job, context, engine=None):
    import pandas as pd
    profile = context['profiles'][job['year']]
    # Computed once per profile per worker, not for every draw.
    hashes = context.setdefault('_profile_hashes', {})
    if job['year'] not in hashes:
        hashes[job['year']] = hashlib.sha256(
            pd.util.hash_pandas_object(profile, index=True).values.tobytes()).hexdigest()
    mc = {k: v for k, v in context['mc'].items() if k != 'n_simulations'}
    record = dict(engine=engine or engine_digest(), profile=hashes[job['year']],
        job={k: job[k] for k in ('year', 'season', 'mode', 'draw')},
        assumptions=context['assumptions'], ev=context['ev'], uncertainty=mc,
        cost_gap=context['cost_gap'])
    if job.get('assumption_overrides'):  # e.g. a carbon-price scenario
        record['assumption_overrides'] = job['assumption_overrides']
    if job.get('availability_calendar'):  # 2025 validation against regulator data
        record['availability_calendar'] = True
    return digest(record)


def file_hashes(folder):
    if any(not (Path(folder)/name).is_file() for name in ARTIFACTS):
        raise ValueError(f'Saved case artifacts are incomplete: {folder}')
    return {name: hashlib.sha256((Path(folder)/name).read_bytes()).hexdigest()
            for name in ARTIFACTS}


def earlier_identities(folder, make):
    """Identities a finished case may carry from engines named in the run's
    recorded correction: (solve again if affected, keep unchanged)."""
    permit = code_change_permit(folder) or {}
    unchanged = set(permit.get('unchanged_engines', []))
    engines = permit.get('previous_engines', [])
    return ([make(e) for e in engines if e not in unchanged],
            [make(e) for e in engines if e in unchanged])


def reusable(folder, key, earlier=(), unchanged=()):
    folder = Path(folder)
    marker = folder/'case_complete.json'
    if not marker.exists():
        return False  # Interrupted output is solved again, never counted as completed.
    record = json.loads(marker.read_text())
    if record['identity'] != key and record['identity'] in unchanged:
        pass  # solved before a recorded correction that leaves every accepted case as it is
    elif record['identity'] != key and record['identity'] in earlier:
        # Solved before a reviewed correction recorded in this run. Kept only if
        # the correction cannot have changed it; otherwise solved again.
        if affected_by_correction(folder):
            return False
    elif record['identity'] != key:
        # A reviewed execution-only transition can retain the original result
        # bytes and identity. The permit binds this exact case, current engine
        # and artifacts; another code/input/accuracy change remains rejected.
        permit_path = folder/'execution_compatibility.json'
        permit = json.loads(permit_path.read_text()) if permit_path.is_file() else {}
        if not (permit.get('previous_identity') == record['identity']
                and permit.get('current_identity') == key
                and permit.get('current_engine') == engine_digest()
                and permit.get('artifacts') == record['artifacts']
                and permit.get('change') == 'parallel_search_and_memory_admission_only'):
            raise ValueError(f'Changed code, inputs or case settings: use a new output folder: {folder}')
    if record['artifacts'] != file_hashes(folder):
        raise ValueError(f'Saved case artifacts changed or are incomplete: {folder}')
    audit = json.loads((folder/'solver_audit.json').read_text())
    if not audit['stages'] or any((s['status'], s['termination']) != ('ok', 'optimal')
                                  for s in audit['stages']):
        raise ValueError(f'Non-optimal saved case: {folder}')
    return True


def complete(folder, key):
    from .research_cli import write_json
    write_json(Path(folder)/'case_complete.json',
               dict(identity=key, artifacts=file_hashes(folder)))
