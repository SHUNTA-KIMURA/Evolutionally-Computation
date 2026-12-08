"""Serial runner: resume completed runs and generation checkpoints without a service."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from .evolution import run, ALGORITHMS
from .logging_utils import atomic_json

def hardware():
    info={'platform':platform.platform(),'machine':platform.machine(),'python':sys.version,
          'logical_cpus':os.cpu_count(),'processor':platform.processor()}
    for key in ('hw.model','hw.memsize','machdep.cpu.brand_string'):
        p=subprocess.run(['sysctl','-n',key],text=True,capture_output=True)
        info[key]=p.stdout.strip() if p.returncode==0 else 'unavailable in sandbox'
    return info

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True); parser.add_argument('--benchmarks',nargs='*')
    parser.add_argument('--algorithms',nargs='*',choices=ALGORITHMS)
    args=parser.parse_args(); config=json.loads(Path(args.config).read_text()); out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['config']!=config: raise ValueError('Manifest config mismatch')
    else: atomic_json(manifest,{'config':config,'hardware':hardware(),'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    benches=json.loads(Path('data/benchmarks.json').read_text())
    wanted=args.benchmarks or config['benchmarks']
    for mode in config['budget_modes']:
        settings={k:v for k,v in config.items() if k not in ('budget_modes','benchmarks','seeds')}; settings['budget_mode']=mode
        for b in benches:
            if b['id'] not in wanted: continue
            for seed in config['seeds']:
                for algorithm in args.algorithms or ALGORITHMS:
                    name=f'{mode}__{b["id"]}__{algorithm}__s{seed}'
                    r=run(b,algorithm,seed,settings,out/name)
                    print(json.dumps({'run':name,'energy':r['best']['energy'],'evals':r['evaluations'],
                          'seconds':round(r['elapsed_seconds'],3),'success':r['success']}),flush=True)
    print('ALL_RUNS_COMPLETE',flush=True)

if __name__=='__main__': main()
