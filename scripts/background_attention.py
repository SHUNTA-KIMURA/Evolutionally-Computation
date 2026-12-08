"""Detached, non-notifying execution of the remaining attention pipeline.

No model/API polling: wait for the subprocess, then write success/failure status.
The caller wraps this process in caffeinate and starts a new OS session.
"""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.logging_utils import atomic_json

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'results/attention'

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def main():
    os.chdir(ROOT);OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=(OUTPUT/'background.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('An attention background job already holds the lock.',flush=True);return 0
    status={'status':'running','started_utc':utc(),'supervisor_pid':os.getpid(),'process_group':os.getpgrp(),
            'config':'configs/attention.json','log':'results/attention_background.log','notifications':False,
            'pipeline':['experiments','saved-result validation','neural causality validation','aggregation','figures','RESULTS_ATTENTION.md']}
    atomic_json(OUTPUT/'job_status.json',status)
    try:
        env=os.environ.copy()
        for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):env[name]='1'
        with (ROOT/'results/attention_background.log').open('ab',buffering=0) as log:
            child=subprocess.Popen(['/bin/sh','scripts/run_attention.sh'],cwd=ROOT,stdin=subprocess.DEVNULL,
                                   stdout=log,stderr=subprocess.STDOUT,env=env,close_fds=True)
            status['worker_pid']=child.pid;atomic_json(OUTPUT/'job_status.json',status)
            code=child.wait()
        status.update(finished_utc=utc(),exit_code=code)
        if code==0:
            completion=json.loads((OUTPUT/'completion.json').read_text())
            comparison=json.loads((OUTPUT/'comparison_complete.json').read_text())
            assert completion['completed']==completion['expected']==780 and not completion['missing']
            assert comparison['status']=='complete' and comparison['matched_triplets']==390
            status.update(status='complete',completed_trials=780,matched_triplets=390,
                          report='RESULTS_ATTENTION.md',figures='figures/attention_comparison')
        else:status.update(status='failed',message='Pipeline stopped; completed results and committed checkpoints are preserved. See log.')
        atomic_json(OUTPUT/'job_status.json',status)
        return code
    except KeyboardInterrupt:
        status.update(status='paused',finished_utc=utc(),message='Interrupted. Resume with the same background launcher; no automatic restart.')
        atomic_json(OUTPUT/'job_status.json',status);return 130
    except Exception as exc:
        status.update(status='failed',finished_utc=utc(),message=str(exc))
        atomic_json(OUTPUT/'job_status.json',status);traceback.print_exc();return 1

if __name__=='__main__':raise SystemExit(main())
