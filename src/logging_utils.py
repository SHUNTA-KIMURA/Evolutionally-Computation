import gzip
import json
import os
from pathlib import Path

def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    temp.replace(path)

def write_events(path, events):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    with gzip.open(temp,'wt',encoding='utf8',compresslevel=3) as f:
        for event in events: f.write(json.dumps(event,separators=(',',':'))+'\n')
    temp.replace(path)

def tuples(value):
    if isinstance(value,list): return tuple(tuples(v) for v in value)
    return value
