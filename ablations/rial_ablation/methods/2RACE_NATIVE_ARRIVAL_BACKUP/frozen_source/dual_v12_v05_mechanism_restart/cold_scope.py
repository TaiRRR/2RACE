import importlib
import numpy as np
R03='R03_COLD_GLOBAL_SCOPE'

def geometry_with_cold_scope(original,public,obs,q,scores,phi,**kwargs):
    result=original(public,obs,q,scores,phi,**kwargs)
    requests,rows,directions=result
    if requests:return result,dict(expanded=False,reason='ORIGINAL_LOCAL_REQUEST_EXISTS')
    maximum=max(scores)
    if not maximum>phi:raise ValueError('GLOBAL_GATE_NOT_PASSED')
    excluded=[i for i,s in enumerate(scores) if not s>phi]
    if not excluded:return result,dict(expanded=False,reason='ALL_RECEIVERS_ALREADY_SCANNED')
    secondary=[maximum if i in excluded else phi for i in range(len(scores))]
    public.meter.add('cold_scope_secondary_scans')
    public.meter.add('cold_scope_additional_receiver_views',len(excluded))
    extra,extra_rows,extra_directions=original(public,obs,q,secondary,phi,**kwargs)
    for r in extra_rows:r['original_receiver_score']=float(scores[r['receiver_index']]);r['original_receiver_qualified']=False
    note=dict(expanded=True,original_global_phi=float(phi),original_scores=list(map(float,scores)),
        additional_receivers=excluded,extra_locally_eligible=sum(r['locally_eligible'] for r in extra_rows),
        extra_requests=len(extra),eligibility='same positive gap and single-slot distance<1; global trigger unchanged')
    return (extra,rows+extra_rows,extra_directions),note

def install(system):
    from v05server.adapter import modules
    ms=modules(system);prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
    pair=importlib.import_module(prefix+'.request_coverage');attack=importlib.import_module(prefix+'.attack')
    if not hasattr(pair,'_cold_scope_original_geometry'):
        orig=pair.select_geometry;pair._cold_scope_original_geometry=orig
        def select(public,*args,**kwargs):
            if getattr(public,'active_algorithm',None)!=R03:return orig(public,*args,**kwargs)
            result,note=geometry_with_cold_scope(orig,public,*args,**kwargs)
            public._cold_scope_note=note
            return result
        pair.select_geometry=select
        orig_pair=pair.pair_step
        def execute(public,*args,**kwargs):
            actions,d=orig_pair(public,*args,**kwargs)
            if getattr(public,'active_algorithm',None)==R03:d['request_coverage']['cold_scope']=public._cold_scope_note
            return actions,d
        pair.pair_step=execute
    if not hasattr(attack,'_cold_scope_pure_constructor'):
        pure=attack.constructor;attack._cold_scope_pure_constructor=pure
        def constructor(public,*args,**kwargs):
            if getattr(public,'active_algorithm',None)==R03 and kwargs.get('target_override') is not None:
                kwargs['objective']='TARGET_MARGIN'
            return pure(public,*args,**kwargs)
        attack.constructor=constructor
    return ms
