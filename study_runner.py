"""Execute matched annual operation, storage and policy experiments."""
from pathlib import Path
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from parallel_runtime import worker_plan, limit_math_threads
limit_math_threads()
from annual_experiments import parser, plan, code_hash, execute, write_json

ROOT=Path(__file__).resolve().parent

def make_jobs(out, smoke=False):
    from analysis.solver_search import search_record
    args=parser().parse_args(['--stage','all'])
    jobs,mc=plan(args)
    current=code_hash()
    for job in jobs:
        job['case']['assumptions']['operation']['solver_search']=search_record()
        job.update(folder=str(Path(out)/'annual_studies/cases'/job['id']),
                   hours=72 if smoke else 8760,mc=mc,code_hash=current,cost_gap=.002)
    return jobs

def solve_job(job):
    from analysis.solver_search import install
    install(job['case']['assumptions']['operation']['solver_search'])
    return execute(job)

def stop_pool(pool):
    for process in list((getattr(pool,'_processes',None) or {}).values()):
        if process.is_alive():process.terminate()

def run(out,workers=0,smoke=False):
    import pandas as pd
    out=Path(out);base=out/'annual_studies';base.mkdir(parents=True,exist_ok=True)
    jobs=make_jobs(out,smoke);count=len(jobs)
    slots=min(2,worker_plan(workers,annual=True)['workers'])
    write_json(base/'plan.json',dict(cases=[dict(id=j['id'],family=j['family']) for j in jobs],
        count=count,hours=72 if smoke else 8760,workers=slots,cost_gap=.002,
        storage='optimized except explicitly labelled ablations',
        objective='adequacy then cost; renewable-priority sensitivity separately labelled',
        scope='fixed-capacity operation; no investment optimum',
        solver_time_limit_per_stage_seconds=1200))
    rows=[];failed=[];started=time.monotonic()
    pool=ProcessPoolExecutor(max_workers=slots,mp_context=multiprocessing.get_context('spawn'),max_tasks_per_child=1)
    pending={};iterator=iter(jobs)
    def fill():
        while len(pending)<slots:
            job=next(iterator,None)
            if job is None:break
            pending[pool.submit(solve_job,job)]=job
            print('[ANNUAL QUEUED] '+job['id'],flush=True)
    try:
        fill()
        while pending:
            done,_=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            if not done:print('[ANNUAL RUNNING] '+', '.join(j['id'] for j in pending.values())+f' | {(time.monotonic()-started)/60:.1f} min',flush=True)
            for future in done:
                job=pending.pop(future)
                try:
                    row,action=future.result();rows.append(row)
                    print(f'[ANNUAL {len(rows)+len(failed)}/{count}] {action} {job["id"]}',flush=True)
                except Exception as error:
                    failed.append(dict(case_id=job['id'],error=str(error),log=str(Path(job['folder'])/'worker.log')))
                    print(f'[ANNUAL {len(rows)+len(failed)}/{count}] FAILED {job["id"]}: {error}',flush=True)
                pd.DataFrame(rows).to_csv(base/'partial_results.csv',index=False)
                write_json(base/'progress.json',dict(completed=len(rows),failed=failed,total=count,elapsed_seconds=time.monotonic()-started))
            fill()
    except BaseException:
        stop_pool(pool)
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
    write_json(base/'completion.json',dict(status='failed' if failed else 'completed',cases=count,failed=failed,
        hours=72 if smoke else 8760,elapsed_seconds=time.monotonic()-started))
    if failed:raise RuntimeError(f'{len(failed)} annual studies failed; validated cases retained. See {base}/progress.json')
    pd.DataFrame(rows).sort_values('Case_ID').to_csv(base/('smoke_results.csv' if smoke else 'results.csv'),index=False)
    if not smoke:
        from analysis.cost_intervals import export
        export(base)
    print(f'[ANNUAL COMPLETE] {count} validated cases',flush=True)
