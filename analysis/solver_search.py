"""Explicit computational-search adapter; the physical engine stays frozen."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from parallel_runtime import limit_math_threads,worker_plan
limit_math_threads()
from annual_experiments import parser as engine_parser,plan,execute,code_hash,write_json


def search_record(seed=1,effort=.2):
    if not isinstance(seed,int) or not 0<=seed<=2147483647:raise ValueError('Invalid solver seed')
    if not 0<=effort<=1:raise ValueError('Invalid heuristic effort')
    return dict(random_seed=seed,mip_heuristic_effort=effort,
                applied_stage='net_variable_cost_EUR',
                adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def install(record):
    """Attach only recorded search settings; never change the MIP gap/physics."""
    from src import economics
    if record!=search_record(record['random_seed'],record['mip_heuristic_effort']):
        raise ValueError('Solver adapter source/options differ from the recorded protocol')
    original=economics._solve_stage
    def adapted(n,directory,log_name,options,attempts):
        settings=dict(options)
        if log_name=='02_cost_solver.log':
            settings.update(random_seed=record['random_seed'],mip_heuristic_effort=record['mip_heuristic_effort'])
            write_json(directory/'solver_search_application.json',dict(
                frozen_source_sha256=code_hash(),adapter=record,
                exact_cost_stage_options=settings,applied_at_unix=time.time(),
                physical_model_and_objective_unchanged=True))
        return original(n,directory,log_name,settings,attempts)
    economics._solve_stage=adapted


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case-id',default='2030_v2g_optimized')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--heuristic-effort',type=float,default=.2)
    p.add_argument('--time-limit',type=float,default=1200)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    a=p.parse_args(argv)
    record=search_record(a.seed,a.heuristic_effort)
    if a.time_limit<=0:p.error('The time allowance must be positive')
    output=a.output.resolve()
    if not output.is_relative_to(ROOT/'outputs') or output==ROOT/'outputs':p.error('Use a dedicated package output folder')
    args=engine_parser().parse_args(['--case-id',a.case_id,'--cost-gap','.002',
                                    '--solver-time-limit-seconds',str(a.time_limit)])
    jobs,mc=plan(args);job=jobs[0]
    job['case']['assumptions']['operation']['solver_search']=record
    job.update(folder=str(output/'cases'/job['id']),hours=8760,mc=mc,code_hash=code_hash(),cost_gap=.002)
    scheduling=worker_plan(1,annual=True)
    protocol=dict(case_id=job['id'],horizon_hours=8760,cost_gap_target=.002,
                  time_limit_per_stage_seconds=a.time_limit,search=record,
                  frozen_source_sha256=code_hash(),workers=1,memory_guard=scheduling,
                  no_physical_or_objective_change=True)
    if a.check:print(json.dumps(protocol,indent=2));return 0
    output.mkdir(parents=True,exist_ok=True);write_json(output/'search_protocol.json',protocol)
    install(record)
    print(f'[SEARCH ADAPTER] {job["id"]} | PID {os.getpid()} | seed {a.seed}, heuristic effort {a.heuristic_effort}; gap 0.2%',flush=True)
    started=time.monotonic()
    try:
        row,action=execute(job)
        write_json(output/'search_outcome.json',dict(status='completed',case_id=job['id'],
                   action=action,elapsed_seconds=time.monotonic()-started))
        print(f'[COMPLETE] {action} {job["id"]}; full annual and physical audits passed',flush=True)
    except BaseException as exc:
        write_json(output/'search_outcome.json',dict(status='failed',case_id=job['id'],
                   error=str(exc),elapsed_seconds=time.monotonic()-started,no_result_published=True))
        raise
    return 0


if __name__=='__main__':
    raise SystemExit(main())
