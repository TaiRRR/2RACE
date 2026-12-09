from __future__ import annotations
import os
from pathlib import Path
import shutil
from .state import atomic, read, inside, utc


def _references(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key in ('checkpoint','model_checkpoint','pinned_checkpoint') and isinstance(item,str):
                yield item
            else:
                yield from _references(item)
    elif isinstance(value,list):
        for item in value:
            if isinstance(item,str):
                yield item
            else:
                yield from _references(item)


def retain(run,task,result,keep=3,recovered=None):
    run=Path(run).resolve()
    chain=run/'checkpoints/tmc'/task['environment']/f"seed_{task['victim_seed']}"
    register=chain/'retention.json'
    record=read(register) if register.is_file() else dict(complete=[],retired=[])
    item=dict(episode=task['episode_index']+1,checkpoint=result['checkpoint'],task_id=task['task_id'])
    if not any(row['checkpoint']==item['checkpoint'] for row in record['complete']):
        record['complete'].append(item)
    for row in recovered or []:
        if not any(old['checkpoint']==row['checkpoint'] for old in record['complete']):
            record['complete'].append(row)
    record['complete'].sort(key=lambda row:row['episode'])
    protected={row['checkpoint'] for row in record['complete'][-keep:]}
    for name in ('victim.json','victim_progress.json','PINNED.json'):
        p=chain/name
        if p.is_file():
            protected.update(_references(read(p)))
    pinned=run/'PINNED_CHECKPOINTS.json'
    if pinned.is_file():
        protected.update(_references(read(pinned)))
    protected={inside(run,value).relative_to(run).as_posix() for value in protected}
    retained=[]
    for row in record['complete']:
        if row['checkpoint'] in protected:
            retained.append(row);continue
        p=inside(run,row['checkpoint'])
        if p.is_symlink():
            raise ValueError('Training checkpoint cleanup cannot follow a symbolic link')
        if task['environment']=='edge':
            if p.name!='victim_boundary.pt' or run/'attempts' not in p.parents:
                raise ValueError('Unexpected EDGE checkpoint path')
            p.unlink(missing_ok=True)
        else:
            if p.parent!=chain or not p.name.startswith('victim_episode_'):
                raise ValueError('Unexpected LEO checkpoint path')
            if p.exists():
                if not (p/'COMPLETE.json').is_file():
                    raise ValueError('Only complete LEO checkpoint groups can be retired')
                shutil.rmtree(p)
        if not any(old['checkpoint']==row['checkpoint'] for old in record['retired']):
            record['retired'].append(dict(row,retired_utc=utc()))
    record.update(complete=retained,keep=keep,updated_utc=utc())
    atomic(register,record)
