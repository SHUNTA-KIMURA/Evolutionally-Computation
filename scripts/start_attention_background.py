"""Start the CPU attention pipeline independently of this terminal/chat turn."""
import os
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[1]
log=ROOT/'results/attention_supervisor.log';log.parent.mkdir(exist_ok=True)
with log.open('ab',buffering=0) as output:
    p=subprocess.Popen(['/usr/bin/caffeinate','-is',str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/background_attention.py')],
        cwd=ROOT,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
        start_new_session=True,close_fds=True,env=os.environ.copy())
print(f'Detached attention supervisor started: PID {p.pid}; status: results/attention/job_status.json',flush=True)
