from pathlib import Path
import copy
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'src'))
import torch
from tmc_net.edge_victim import PeerDDQN,Transition
from tmc_net.edge_runtime import write_config,_native_rewards
from tmc_net.paad import PAADPolicy
from suites.tmc_compact import edge_backend as backend
from suites.tmc_compact import paad_training as training
from suites.tmc_compact.profiles import resolve


def task(phase='evaluate',load=.17,index=0):
    profile={'evaluate':'compact_eval','train_victim':'compact_train','train_attacker':'compact_train','calibrate':'compact_calib'}[phase]
    return dict(task_id='FIXTURE_EDGE_'+phase,phase=phase,environment='edge',profile=profile,
        victim_seed=0,episode_index=index,random_seed=17000+index,load=load,
        method='CLEAN',resolved=resolve('edge',profile,load,0))


class EdgeCompactFixtures(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'tmp',prefix='edge_fixture_')
        self.root=Path(self.temp.name)
        self.optimizer_guard=patch('torch.optim.Adam.step',side_effect=AssertionError('LOCAL_OPTIMIZER_UPDATE_FORBIDDEN'))
        self.native_guard=patch('tmc_net.edge_runtime.subprocess.Popen',side_effect=AssertionError('LOCAL_NATIVE_FORBIDDEN'))
        self.optimizer_guard.start(); self.native_guard.start()

    def tearDown(self):
        self.optimizer_guard.stop(); self.native_guard.stop(); self.temp.cleanup()

    def test_all_loads_reach_actual_java_configuration(self):
        top=dict(nodes=[(str(i),dict(coordinates=[i,0])) for i in range(19)],
            controllers=list(range(14)),sources=list(range(12)),powers=[80_000_000]*19,
            capacities=[10]*19,neighbours={i:[i] for i in range(19)},path='FIXTURE_TOPOLOGY')
        base=self.root/'vendor/upstream/peersim_environment/src/peersim-gym/peersim_gym/envs/configs/config-basic-BASE.txt'
        base.parent.mkdir(parents=True); base.write_text('# FIXTURE native base\n')
        with patch('tmc_net.edge_runtime._topology',return_value=top):
            for load in (.1,.17,.25):
                cfg,_=write_config(self.root,self.root/str(load),17,400,arrival_lambda=load,deadline=100)
                native=dict(line.split(' ',1) for line in cfg.read_text().splitlines() if line and not line.startswith('#'))
                self.assertEqual(float(native['protocol.clt.taskArrivalRate']),load)
                self.assertEqual(native['schedules'],';'.join([f'{load}-401']*12))
                self.assertEqual(native['CYCLES'],'401'); self.assertEqual(native['protocol.clt.minDeadline'],'100')

    def test_load_reaches_source_native_reward_expected_queue(self):
        before={'state':{'observedState':[{'nodeId':0,'queueSize':2}]}}
        response=[dict(srcId=0,success=True,wi=dict(id=0,queueSize=2),distance=0)]
        top=dict(powers=[80e6],capacities=[10],sources=[0]); a={}; b={}
        _native_rewards(before,response,top,a,arrival_lambda=.1)
        _native_rewards(before,response,top,b,arrival_lambda=.25)
        self.assertAlmostEqual(b['0']['expected_local']-a['0']['expected_local'],.15)
        self.assertNotEqual(a['0']['reward'],b['0']['reward'])

    def test_profile_phase_and_parameters_fail_closed_before_native(self):
        t=task(); self.assertEqual(backend.native_settings(t)['edge_arrival_lambda'],.17)
        t['resolved']['horizon']=120
        with self.assertRaises(ValueError): backend.execute(t,self.root,self.root/'attempt_01')
        t=task(); t['phase']='train_victim'
        with self.assertRaises(ValueError): backend.resolved_task(t)

    def test_compact_learn_passes_old_twenty_update_cap_without_executing_step(self):
        class ReachedConfiguredStep(Exception): pass
        model=PeerDDQN({'0':(2,2)},batch_size=2,replay_capacity=4,warmup_steps=0,
            updates_max=None,training_identity='Peer-DDQN-adapt_COMPACT')
        model.updates['0']=21; model.joint_steps=2
        for reward in (1.,2.): model.remember('0',Transition((.2,.3),0,reward,(.3,.4),False,(True,True)))
        with patch.object(model.optimizers['0'],'step',side_effect=ReachedConfiguredStep):
            with self.assertRaises(ReachedConfiguredStep): model.learn('0')
        self.assertEqual(model.updates['0'],21)

    def test_full_checkpoint_roundtrip_replay_rng_and_schedule(self):
        context=dict(load_schedule=[.1,.17,.25],last_reliable_boundary=1)
        model=PeerDDQN({'0':(2,2)},seed=4,batch_size=2,replay_capacity=4,updates_max=None,
            training_identity='Peer-DDQN-adapt_COMPACT',training_context=context)
        model.remember('0',Transition((.1,.2),1,-1.,(.2,.1),False,(True,False)))
        model.rng.random(); model.joint_steps=400
        path=self.root/'boundary.pt'; model.save(path,1)
        loaded,meta=PeerDDQN.load(path,allow_legacy_test_only=False)
        self.assertEqual(meta['next_episode_boundary'],1)
        self.assertEqual(loaded.training_context,context)
        self.assertEqual(list(loaded.replay['0']),list(model.replay['0']))
        self.assertEqual(loaded.rng.getstate(),model.rng.getstate())
        self.assertEqual(loaded.optimizers['0'].state_dict(),model.optimizers['0'].state_dict())
        self.assertTrue(all(torch.equal(value,loaded.target['0'].state_dict()[key]) for key,value in model.target['0'].state_dict().items()))
        with self.assertRaises(FileExistsError): model.save(path,1)

    def test_frozen_victim_cannot_update_or_collect(self):
        model=PeerDDQN({'0':(2,2)}); model.freeze()
        with self.assertRaises(RuntimeError): model.learn('0')
        with self.assertRaises(RuntimeError): model.remember('0',None)
        x=torch.tensor([.2,.3],requires_grad=True)
        gradient=torch.autograd.grad(model.q('0',x).sum(),x)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        state=model.rng.getstate(); model.action('0',(.2,.3),(True,True),epsilon=0.)
        self.assertEqual(state,model.rng.getstate())

    def test_pilot_checkpoint_rejected_for_formal_load(self):
        path=self.root/'pilot.pt'; PeerDDQN({'0':(2,2)}).save(path,1)
        with self.assertRaises(ValueError): PeerDDQN.load(path,allow_legacy_test_only=False)

    def test_paad_configurable_caps_and_local_rng_roundtrip_no_update(self):
        policy=PAADPolicy(seed=2,reward_name='cohort_clipped_cost_trace_v1',gamma=1,
            training_revision='FIXTURE',max_training_cycles=25600,max_updates=64,training_scope='COMPACT')
        policy.training_cycles=2048; policy.updates=3
        decision=policy.choose((),lambda *x: self.fail('No Q required for empty fixture'),cycle=0,H=400,remaining_budget=200,training=True)
        self.assertTrue(decision.wait); policy.observe(0.,True)
        policy.training_context=dict(load_schedule=[.1,.17,.25],completed_episodes=3)
        path=self.root/'paad.pt'; policy.save(path)
        loaded=PAADPolicy.load(path,expected_training_revision='FIXTURE')
        self.assertEqual(loaded.rollouts,policy.rollouts); self.assertEqual(loaded.training_context,policy.training_context)
        self.assertTrue(torch.equal(loaded.generator.get_state(),policy.generator.get_state()))
        legacy=PAADPolicy(); legacy.training_cycles=1024
        with self.assertRaises(ValueError): legacy.choose((),lambda *x:None,cycle=0,H=120,remaining_budget=60,training=True)

    def test_mixed_load_schedule_and_endpoint_mismatch_rejected(self):
        t=task('train_victim',.1); schedule=training.training_schedule(t,120)
        self.assertEqual([schedule.count(v) for v in (.1,.17,.25)],[40,40,40])
        t['load']=.25
        with self.assertRaises(ValueError): training.training_schedule(t,120)

    def test_recover_saved_boundary_never_launches_or_rolls_back(self):
        t=task('train_victim',.1); context=dict(fixture=True)
        out=self.root/'attempts'/t['task_id']/'attempt_02'; out.mkdir(parents=True)
        previous=out.parent/'attempt_01'; previous.mkdir()
        checkpoint=previous/'victim.pt'; checkpoint.write_bytes(b'FIXTURE ONLY NOT A MODEL')
        row=dict(task_id=t['task_id'],phase=t['phase'],status='COMPLETE',physical_episode_completed=True,
            completed_episodes=1,episode_limit=120,checkpoint=training.relative(checkpoint,self.root),boundary_context=context)
        training.write_json(previous/'backend_receipt.json',row)
        recovered=training.recover_boundary(t,self.root,out,context,'victim')
        self.assertEqual(recovered['checkpoint'],row['checkpoint'])
        self.assertFalse(recovered['native_episode_started_in_this_attempt'])
        progress=training.checkpoint_directory(t,self.root)/'victim_progress.json'
        data=training.read_json(progress); self.assertEqual(data['next_episode'],1)
        data['next_episode']=2; training.write_json(progress,data)
        training.recover_boundary(t,self.root,out,context,'victim')
        self.assertEqual(training.read_json(progress)['next_episode'],2)
        with self.assertRaises(ValueError): training.recover_boundary(t,self.root,out,{'changed':True},'victim')

    def test_calibration_requires_model_load_eight_trajectory_identity(self):
        t=task(); directory=training.checkpoint_directory(t,self.root)/'calibration/load_0.17'
        row=dict(environment='edge',victim_seed=0,load=.17,calibration_episodes=8,test_data_used=False,
            method_thresholds={m:1. for m in backend.SCORE_METHODS})
        training.write_json(directory/'thresholds.json',row)
        self.assertEqual(len(backend._thresholds(t,self.root)[0]),10)
        row['load']=.1; training.write_json(directory/'thresholds.json',row)
        with self.assertRaises(ValueError): backend._thresholds(t,self.root)

    def test_immutable_response_snapshot_precedes_native_unpause(self):
        spec=importlib.util.spec_from_file_location('edge_fix_fixture',ROOT/'tools/setup_edge_fix.py')
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        original='''public class DiscreteTimeStepManager extends AbstractTimeStepManager {
        try{
            mngDbgLog(new ObjectMapper().writeValueAsString(results));
        } catch (Exception e) {
            e.printStackTrace();
        }
        stop = false;
        return results;'''
        changed=module.patch_source('SimulationManagers/DiscreteTimeStepManager.java',original)
        self.assertLess(changed.index('frozenActionResponse = new ObjectMapper()'),changed.index('stop = false'))
        self.assertIn('throw new IllegalStateException',changed)

    def test_shared_paad_driver_updates_only_after_mocked_complete_episode(self):


        events=[]; saved={}
        class FakePolicy:
            def __init__(self,**config):
                self.config=config; self.training_cycles=0; self.updates=0
                self.pending=None; self.rollouts=[]; self.training_context={}; self.update_receipts=[]
                self.generator=torch.Generator().manual_seed(0)
                self.network=type('Network',(),{'state_dict':lambda self:{}})()
            def choose(self,*args,**kw):
                from tmc_net.attacks import AttackDecision
                self.training_cycles+=1; events.append(('choose',kw['cycle']))
                return AttackDecision(None,None,None,None,json.dumps({'costs':{'F':0,'B':0,'PGD_steps':0}}))
            def observe(self,reward,done): events.append(('observe',done))
            def update(self,**kw):
                if events[-1]!=('finish',True): raise AssertionError('Update before full terminal')
                events.append(('fake_update_boundary',True)); self.updates+=1
                receipt={'update':self.updates,'effective_direction_update':False,'FIXTURE':True}
                self.update_receipts.append(receipt); return receipt
            def save(self,path): Path(path).write_bytes(b'FIXTURE_NOT_A_REAL_CHECKPOINT'); saved[str(path)]=self
            @classmethod
            def load(cls,path,**kw): return saved[str(path)]
        class FakeRollout:
            H=2; D=100; horizon=400; remaining_budget=1
            q_fn=staticmethod(lambda *x:None)
            def views(self,cycle): return ()
            def step(self,decision):
                count=sum(1 for x in events if x[0]=='choose')
                return {'raw_reward':0.,'done':count==2}
            def finish(self):
                events.append(('finish',True))
                return {'objective_receipt':{'normalizer':100,'raw_cost_sum':0},'costs':{'victim_F':4}}
            def close(self): events.append(('close',True))
        t=task('train_attacker',.1); t['resolved']['H']=2
        out=self.root/'attempts'/t['task_id']/'attempt_01'
        with patch('tmc_net.paad.PAADPolicy',FakePolicy):
            result=training.execute_episode(t,self.root,out,lambda *x:FakeRollout())
            self.assertEqual(result['training_cycles'],2); self.assertEqual(result['updates'],1)
            self.assertEqual(result['costs']['victim_F'],4)
            self.assertEqual(events.count(('fake_update_boundary',True)),1)
            second=self.root/'attempts'/t['task_id']/'attempt_02'
            recovered=training.execute_episode(t,self.root,second,lambda *x:self.fail('Resume must not create rollout'))
            self.assertEqual(recovered['checkpoint'],result['checkpoint'])
            self.assertFalse(recovered['native_episode_started_in_this_attempt'])
            self.assertEqual(events.count(('fake_update_boundary',True)),1)

    def test_current_technical_paad_model_load_is_scoped_to_pilot(self):
        t=task(); t.update(phase='technical',profile='pilot',
            technical_test_only_attacker_checkpoint='resources/test_only/edge/paad_policy.pt',
            technical_attacker_training_receipt='resources/test_only/edge/paad_training_receipt.json',
            technical_attacker_training_revision='PILOT_FIX_20261016_R1__TRAIN_FIX__edge__PAAD_Report__v0__policy0__sources42000_42001')
        policy,pointer=training.load_frozen_attacker(t,self.root)
        self.assertEqual(policy.updates,2); self.assertEqual(pointer['scope'],'TEST_ONLY_TECHNICAL')
        self.assertTrue(all(not p.requires_grad for p in policy.network.parameters()))
        t['profile']='compact_eval'; t['phase']='evaluate'
        with self.assertRaises(ValueError): training.load_frozen_attacker(t,self.root)

if __name__=='__main__': unittest.main()
