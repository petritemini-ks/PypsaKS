"""Check actual input schemas and record the environment before optimization."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import sys

ROOT=Path(__file__).resolve().parent

def workbook_inventory(folder):
    import openpyxl
    result=[]
    for path in sorted(Path(folder).glob('*.xlsx')):
        book=openpyxl.load_workbook(path,read_only=True,data_only=True)
        sheets=[]
        for sheet in book:
            rows=[];dates=[];count=0
            for row in sheet.iter_rows(values_only=True):
                if not any(v is not None for v in row):continue
                count+=1
                if len(rows)<4:rows.append([str(v) if v is not None else None for v in row])
                for value in row:
                    if hasattr(value,'year') and hasattr(value,'month'):
                        dates.append(value.isoformat())
            sheets.append(dict(sheet=sheet.title,nonempty_rows=count,first_rows=rows,
                first_date=min(dates) if dates else None,last_date=max(dates) if dates else None))
        book.close()
        result.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),sheets=sheets))
    return result

def model_scope():
    return dict(
        spatial_model='National aggregate electricity balance; lines and transformers are not dispatch constraints',
        network_files_available=['Line.xlsx','Transformers.xlsx','Autotransformers.xlsx','Substation coordinates.xlsx','Connection with other Countries.xlsx'],
        network_activation_requires=['consistent electrical bus mapping and equipment status',
            'transformer impedances, taps and terminal mapping',
            'nodal demand and generator/storage allocation',
            'validated cross-border transfer limits and boundary representation',
            'reference power-flow validation; contingency specifications for N-1'],
        uncertainty='Illustrative perturbations of one source chronology, not observed multiple weather years',
        thermal='Unit commitment and output bounds; no empirically validated intertemporal unit parameters supplied to the default configuration',
        investment='Fixed capacity; operating benefits only, no optimized investment or owner return',
        emissions='Direct domestic emissions; imported electricity emissions excluded',
        foresight='Perfect foresight within each solve horizon; no forecast-error robustness claim')

def run(out):
    if sys.version_info < (3,11):
        raise RuntimeError(f'Worker is using Python {platform.python_version()} at {sys.executable}. '
            'Use main.py with python_environment.txt pointing to a Python 3.12 environment. '
            'Fresh-process scheduling requires Python 3.11 or newer.')
    from src.research_cli import parser,load_settings,write_json
    from src.data_io import read_all
    from src.scenarios import SCENARIOS
    import highspy
    packages=['pypsa','linopy','highspy','numpy','pandas','matplotlib','scipy','openpyxl','xarray','Pillow']
    versions={p:importlib.metadata.version(p) for p in packages}
    if versions['pypsa']!='1.0.2' or versions['linopy']!='0.9.1' or versions['highspy']!='1.15.1':
        raise RuntimeError(f'Optimization dependencies differ from requirements.txt. '
                           f'Install requirements.txt using the worker Python: {sys.executable}')
    config,a,ev,mc=load_settings(parser().parse_args([]))
    for year,wind,pv in ((2025,135.8,0),(2030,737,710),(2035,1200,1200)):
        s=SCENARIOS[year]
        if abs(s.wind_mw-wind)>1e-6 or abs(s.solar_mw-pv)>1e-6:
            raise ValueError(f'Unexpected {year} renewable portfolio')
    if SCENARIOS[2035].psh_mw!=250:raise ValueError('Expected 250 MW PSHP turbine scenario')
    source=read_all()
    if len(source)!=8760 or not source.index.is_unique or not source.index.is_monotonic_increasing:
        raise ValueError('Invalid annual model chronology')
    dest=Path(out)/'reproducibility';dest.mkdir(parents=True,exist_ok=True)
    from run_all import fingerprint
    write_json(dest/'source_input_hashes.json',fingerprint())
    write_json(dest/'environment.json',dict(python=platform.python_version(),executable=sys.executable,platform=platform.platform(),
        packages=versions,solver=highspy.Highs().version()))
    write_json(dest/'input_workbooks.json',workbook_inventory(ROOT/'data/raw'))
    write_json(dest/'model_scope.json',model_scope())
    write_json(dest/'configuration.json',dict(config=config,economics=a,vehicles=ev,uncertainty=mc))
    print('[PREFLIGHT] Dependencies, input profiles and portfolios checked; source timestamps and model scope recorded.',flush=True)
