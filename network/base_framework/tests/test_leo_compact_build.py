import ast
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest

from suites.tmc_compact.profiles import resolve
from suites.tmc_compact import leo_backend as backend
from tmc_net.leo_compact import validate_profile, update_allowed, reduce_score, atomic_json, load_boundary
from tmc_net.leo_release import resolve_release
from tmc_net.leo_compact import release_config


def task(index=0, phase='train_victim', profile='compact_train', load=None):
    load = [.25, .5, .75][index % 3] if load is None else load
    return dict(task_id='fixture-%s-%d' % (phase, index), environment='leo', phase=phase,
                victim_seed=0, episode_index=index, random_seed=100 + index, load=load,
                method='CLEAN', profile=profile, resolved=resolve('leo', profile, load, 0))


@pytest.mark.parametrize('load', [.25, .5, .75])
def test_real_load_contract(load):
    p = validate_profile(resolve('leo', 'compact_train', load, 0))
    assert (p['horizon'],p['H'],p['D'],p['measurement_end'],p['block_size_bits']) == (8,80,1,7,518400)
    assert p['routing_decision_limit'] is None and p['victim_updates_per_episode'] is None
    assert p['train_batch_shuffle'] is False
    for training in [True,False]:
        r = resolve_release(release_config(p),horizon=8,training=training)
        assert r['flight_enabled'] and r['execution_version']=='PHYSICAL_FLIGHT_V2'


def test_none_caps_do_not_become_pilot_caps():
    assert update_allowed(True,500000,100000,None,None)
    assert not update_allowed(True,2000,19,2000,20)
    assert not update_allowed(True,1999,20,2000,20)
    assert not update_allowed(False,0,0,None,None)


@pytest.mark.parametrize('field,value', [('block_size_bits',64800),('horizon',4),('routing_decision_limit',2000),('victim_updates_per_episode',20)])
def test_wrong_compact_fields_fail(field,value):
    p = resolve('leo','compact_train',.5,0);p[field]=value
    with pytest.raises(ValueError):validate_profile(p)


def test_gate_undefined_is_not_synthetic_zero():
    assert reduce_score({'a':2.,'b':3.})==3
    assert reduce_score({'a':2.,'b':None}) is None
    assert reduce_score({}) is None
    assert reduce_score({'a':float('nan')}) is None


def test_wrong_profile_phase_or_seed_is_rejected():
    t=task();t['phase']='evaluate'
    with pytest.raises(ValueError):backend._profile(t)
    t=task();t['resolved']['victim_seed']=1
    with pytest.raises(ValueError):backend._profile(t)


class FakeWorker:
    def __init__(self, previous=0, fail_cycle=None):
        self.cycle=0;self.previous=previous;self.fail_cycle=fail_cycle
        self.initial={'receipt':{'source_commit':'fixture-only'}}
        self.calls=[]
    def call(self,op,**kwargs):
        self.calls.append(op)
        if op=='advance':
            self.cycle+=1
            if self.cycle==self.fail_cycle:raise RuntimeError('fixture transport failure')
            return {'cycle':self.cycle}
        if op=='finish':
            return {'status':'COMPLETE','time':8,'engineering_errors':[],
                    'routing_decisions':self.previous+9000,'optimizer_updates':self.previous+100,
                    'episode_routing_decisions':9000,'episode_optimizer_updates':100}
        if op=='save_checkpoint':
            p=Path(kwargs['path']);p.mkdir()
            (p/'identity.json').write_text('{"scope":"FIXTURE_ONLY_NOT_MODEL"}')
            (p/'training_state.pkl').write_bytes(b'fixture not a pickle')
            return str(p)
        if op=='rebind_model_checkpoint':return {}
        raise AssertionError(op)


def test_complete_training_transport_does_all_80_steps_and_resume_skips():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);out=root/'attempt1';out.mkdir();t=task();worker=FakeWorker()
        with patch.object(backend,'_acquire',return_value=worker):
            result=backend._train_victim(t,root,out)
        assert worker.calls.count('advance')==80
        assert result['completed_episodes']==1 and result['actual_physical_episode_complete']
        assert not (backend._directory(t,root)/'victim.json').exists()
        with patch.object(backend,'_acquire',side_effect=AssertionError('resume launched native')):
            assert backend._train_victim(t,root,root/'attempt2')==result


def test_failure_reservation_prevents_hidden_repeat():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);out=root/'attempt1';out.mkdir();t=task()
        with patch.object(backend,'_acquire',return_value=FakeWorker(fail_cycle=2)),patch.object(backend,'close_workers'):
            with pytest.raises(RuntimeError):backend._train_victim(t,root,out)
        p=backend._directory(t,root)/'victim_progress.json'
        value=json.loads(p.read_text())
        assert value['pending_episode']['index']==0 and value['next_episode']==0
        with pytest.raises(RuntimeError):load_boundary(p,seed=0,next_episode=0)


def test_full_endpoint_only_freezes_at_30_no_metric_selection():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);t=task(29);directory=backend._directory(t,root)
        p=backend._profile(t)
        atomic_json(directory/'victim_progress.json',dict(environment='leo',victim_seed=0,
            revision='RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2',next_episode=29,pending_episode=None,
            checkpoint='fixture_previous',load_schedule=[[.25,.5,.75][i%3] for i in range(30)],
            training_profile={k:v for k,v in p.items() if k!='load'}))
        out=root/'attempt30';out.mkdir()
        with patch.object(backend,'_acquire',return_value=FakeWorker(previous=100)):
            backend._train_victim(t,root,out)
        pointer=json.loads((directory/'victim.json').read_text())
        assert pointer['completed_episodes']==30 and pointer['selection']=='fixed episode 30'
        assert pointer['validation_selection'] is False


def test_pilot_shape_preserved_and_not_accepted_for_full_train():
    p=resolve('leo','pilot',.5,0)
    assert (p['horizon'],p['block_size_bits'])==(4,64800)
    with pytest.raises(ValueError):validate_profile(p)
    with pytest.raises(ValueError):backend._profile(task(profile='pilot'))


def test_native_source_has_one_parameter_for_all_bits_and_no_native_import_on_backend_import():
    root=Path(__file__).resolve().parents[1]
    source=(root/'src/tmc_net/leo_native.py').read_text(encoding='utf-8')
    ast.parse(source)
    assert "module.BLOCK_SIZE = self.compact['block_size_bits']" in source
    assert "block.size != owner.compact['block_size_bits']" in source
    assert 'model_cache=model_cache' in (root/'src/tmc_net/leo_worker.py').read_text()
    tree=ast.parse((root/'suites/tmc_compact/leo_backend.py').read_text())
    names=[n.module for n in tree.body if isinstance(n,ast.ImportFrom)]
    assert not any(name and name.startswith(('tensorflow','simpy')) for name in names)


def test_threshold_requires_exact_eight_clean_sources():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);t=task(phase='evaluate',profile='compact_eval',load=.5)
        p=root/'phi.json';t['calibration_checkpoint']=str(p)
        atomic_json(p,dict(model_seed=0,load=.5,sources=list(range(8)),test_data_used=False,
                          immutable=True,thresholds={'JM':2.}))
        assert backend._threshold(t,root,'JM')[0]==2.
        value=json.loads(p.read_text());value['sources']=list(range(7));atomic_json(p,value)
        with pytest.raises(RuntimeError):backend._threshold(t,root,'JM')


@pytest.mark.parametrize('complete',[True,False])
def test_recover_saved_native_boundary_without_repeat(complete):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);t=task();directory=backend._directory(t,root);p=backend._profile(t)
        prior=root/'attempt1';prior.mkdir();staging=directory/'victim_episode_001.pending';staging.mkdir(parents=True)
        atomic_json(prior/'leo_result.json',dict(status='COMPLETE',training=True,time=8,
            routing_decisions=9000,optimizer_updates=100,episode_routing_decisions=9000,episode_optimizer_updates=100))
        atomic_json(staging/'identity.json',dict(identity='LEO_COMPACT_ADAPTATION_BOUNDARY',victim_seed=0,
            native_routing_decisions=9000,optimizer_updates=100,
            source_receipt=dict(random_seed=100,source_commit='fixture-only'),
            last_reliable_boundary=dict(time=8.,cycle=80 if complete else 79,complete_episode=complete)))
        atomic_json(directory/'victim_progress.json',dict(environment='leo',victim_seed=0,
            revision='RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2',next_episode=0,checkpoint=None,
            pending_episode=dict(index=0,random_seed=100,attempt_dir='attempt1'),
            load_schedule=[[.25,.5,.75][i%3] for i in range(30)],
            training_profile={k:v for k,v in p.items() if k!='load'}))
        with patch.object(backend,'_checkpoint_files') as files,patch.object(backend,'_acquire',side_effect=AssertionError('must not repeat native')):
            if not complete:
                with pytest.raises(RuntimeError):backend._train_victim(t,root,root/'attempt2')
            else:
                result=backend._train_victim(t,root,root/'attempt2')
                assert result['recovered_without_new_physical_episode'] and result['physical_episode_completed']
                assert files.call_count==2
                assert (directory/'victim_episode_001').exists()
                assert json.loads((directory/'victim_progress.json').read_text())['next_episode']==1
