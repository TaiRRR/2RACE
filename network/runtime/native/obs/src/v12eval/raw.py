import numpy as np

def normal_inputs(raw,step):
    physical=np.asarray(step['physical_observations']);cache=np.asarray(step['cache_before'])
    L=raw['layout'];n=L['members'];result=[]
    assert physical.shape==(n,L['physical']) and cache.shape==(n,L['message'])
    for i in range(n):
        msg=np.concatenate([cache[j] for j in list(range(i,n))+list(range(i))])
        x=np.concatenate([physical[i],msg]).astype(np.float32)
        assert x.shape==(L['width'],);result.append(x)
    return np.stack(result)

def delivered_inputs(raw,step):
    x=normal_inputs(raw,step)
    if not step['trigger']:return x
    c=step['candidates'][step['chosen']]
    if c['legal_message'] is not None:
        i=raw['agent_order'].index(c['receiver']);L=raw['layout'];lo=L['physical']+c['slot']*L['message']
        x[i,lo:lo+L['message']]=c['legal_message']
    return x
