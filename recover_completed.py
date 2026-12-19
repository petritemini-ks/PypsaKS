"""Import validated completed cases from the exact preceding MC10 release.

Read the old run only. Incomplete cases and all old figures are excluded.
"""
from pathlib import Path
import hashlib
import json
import math
import shutil


def recover(source, destination, package):
    source=Path(source).resolve();destination=Path(destination).resolve();package=Path(package)
    previous=json.loads((source/'run_manifest.json').read_text(encoding='utf-8'))
    expected=json.loads((package/'recovery_source_hashes.json').read_text(encoding='utf-8'))
    signature=previous['signature']
    candidates=expected if isinstance(expected,list) else [expected]
    expected=next((x for x in candidates if signature['hashes']==x),None)
    if expected is None or signature['n']!=10 or signature['verification'] or signature.get('weekly_only') or signature.get('studies_only'):
        raise ValueError('Recovery supports only an unmodified full MC10 release with N=10. Start a fresh run for other settings.')
    old_package=source.parent.parent
    for name,digest in expected.items():
        file=old_package/name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
            raise ValueError('Previous package was modified: '+name)
    if source==destination or source in destination.parents or destination in source.parents:
        raise ValueError('Recovery requires separate source and destination run folders.')
    def validated(folder):
        check=json.loads((folder/'validation.json').read_text())
        audit=json.loads((folder/'solver_audit.json').read_text())
        error=check['max_balance_error_MW']
        if not math.isfinite(error) or error>1e-4 or not audit['stages'] or not all(s['status']=='ok' and s['termination']=='optimal' for s in audit['stages']):
            raise ValueError('Only successfully validated cases may be recovered: '+str(folder))
    def copy(relative):
        old=source/relative;new=destination/relative
        if any(p.is_symlink() for p in old.rglob('*')):raise ValueError('Symlink in recovery source')
        shutil.copytree(old,new)
    imported=[];stages=[]
    if 'original_economics' in previous['completed_stages']:
        reference=source/'reference_without_ev/economics'
        for period in ('annual','winter_week','summer_week'):
            folder=reference/'base/scenario_2025'/period
            validated(folder)
            if not (folder/'hourly_dispatch_and_cost.csv').is_file():
                raise ValueError('Incomplete 2025 reference: '+period)
        copy(Path('reference_without_ev'))
        stages.append('original_economics')
    for year in (2030,2035):
        for period in ('annual','winter','summer'):
            relative=Path('scenarios_with_vehicles')/str(year)/'v2g'/period
            folder=source/relative
            if not (folder/'result.json').exists():continue
            for name in ('hourly.csv.gz','parameters_used.json','thermal_compliance.csv'):
                if not (folder/name).is_file():raise ValueError('Incomplete saved case: '+str(folder))
            validated(folder);copy(relative);imported.append(relative.as_posix())
    provenance=dict(source=str(source),imported_vehicle_cases=imported,completed_stages=stages,
                    note='Copied only validated completed results. Failed cases are solved with the numerical tolerance fix; original results are unchanged.')
    (destination/'recovery_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(f'[RECOVERY] Preserved {len(imported)} completed EV/V2G cases; 2025 reference reused: {bool(stages)}',flush=True)
    return stages
