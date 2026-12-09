import csv,gzip,hashlib,json,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import paid_effect_choice as S
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'diagnostics/PAID_EFFECT_COST_CONSISTENCY'
V='R98_PUBLIC_AGE_BOUNDED_PROGRAM'

def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def main():
    assert not (OUT/'SAVED_CHECK.json').exists();start=time.perf_counter()
    tasks=[json.loads(l) for l in (ROOT/'candidates'/V/'MAIN_TASKS.jsonl').read_text('utf-8').splitlines() if l.strip()]
    tasks=[t for t in tasks if t['system']=='RIAL' and t['environment'] in S.T.P.CONFIG];assert len(tasks)==162
    expected={ (r['task_id'],int(r['t'])):r for r in csv.DictReader((ROOT/'analysis/R99_WAITING_SAVED_EVIDENCE/PAID_EFFECT_MATCH_EVENTS.csv').open(encoding='utf-8-sig')) }
    counts=Counter();events=[];first={}
    for task in tasks:
        tid=task['task_id'];resultpath=ROOT/'run/RIAL/results'/(tid+'.json');result=json.loads(resultpath.read_text('utf-8'))
        path=ROOT/'run/RIAL/raw'/tid/f"attempt_{result['attempt']:03}.json.gz"
        with gzip.open(path,'rt',encoding='utf-8') as f:raw=json.load(f)
        assert raw['task']==task
        arrays=None;counts['episodes']+=1
        for row in raw['steps']:
            if not row['trigger']:continue
            model=row['response_diverse_message_program'].get('supply',{}).get('model',{})
            cs=row['candidates']
            if not model.get('applied') or not model.get('choice') or len(cs)!=2 or row['merge'] or any(c.get('legal_message') is None for c in cs):continue
            if arrays is None:arrays=np.load(path.with_suffix('').with_suffix('.npz'),allow_pickle=False)
            physical=arrays[row['physical_observations']['array']]
            assert np.isfinite(physical).all() and np.all((physical==0)|(physical==1))
            p32=np.asarray(physical,np.float32);assert np.array_equal(p32.astype(physical.dtype),physical)
            states,reason=S.T.P.decode(task['environment'],p32);assert states is not None
            bounds=row['public_age_bounded_program']['observation']['bounds']
            assert bounds==model['choice']['public_age_bounds'] and model['actual_t']==row['t']
            chosen,note=S.choose(task['environment'],states,[c['full_response']['joint_index'] for c in cs],model['programs'],model['choice']['costs'],bounds,row['chosen'])
            counts['eligible_saved_actual_pairs']+=1;counts['effect_comparisons']+=note['program_effect_comparisons'];counts['affine_member_comparisons']+=note['affine_member_comparisons']
            identity=(tid,row['t']);assert note['changed']==(identity in expected)
            if not note['changed']:continue
            e=expected[identity];assert chosen==int(e['other']) and note['comparison']['lower']==int(e['lower']) and note['comparison']['upper']==int(e['upper'])
            counts['choice_changes']+=1;counts['changes_'+task['environment']]+=1
            events.append(dict(task_id=tid,actual_t=row['t'],expected_choice=chosen,comparison=note['comparison']))
            if task['environment'] not in first:
                first[task['environment']]=dict(task=task,actual_t=row['t'],expected_choice=chosen,original_choice=row['chosen'],
                    original_seeds=raw['random_plan']['search'][row['t']],source_bindings=[bind(p) for p in (resultpath,path,path.with_suffix('').with_suffix('.npz'))])
        if arrays is not None:arrays.close()
    assert len(events)==len(expected)==9 and len(first)==2
    receipt=dict(status='PASS_SAVED162_ACTUAL_EFFECT_CHOICE',source_version=V,counts=dict(counts),first=first,events=events,
        parent_freeze=bind(ROOT/'candidates'/V/'FREEZE.json'),source_bindings=[bind(ROOT/n) for n in ('paid_effect_choice.py','check_saved_paid_effect_choice.py')],
        model_queries=0,environment_calls=0,PGD=0,TRAIN=0,G='NOT_READ_OR_ESTIMATED',seconds=time.perf_counter()-start,utc=datetime.now(timezone.utc).isoformat())
    (OUT/'SAVED_CHECK.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=receipt['status'],counts=counts,first={a:[v['task']['task_id'],v['actual_t']] for a,v in first.items()},seconds=receipt['seconds']),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
