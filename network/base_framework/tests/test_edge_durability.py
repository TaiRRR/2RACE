from pathlib import Path
import builtins
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'src'))
import torch
from tmc_net.edge_victim import PeerDDQN
from tmc_net.paad import PAADPolicy
from tmc_net.edge_runtime import _java_child_command, _LINUX_JAVA_CHILD_BOOTSTRAP
from suites.tmc_compact import paad_training as training
from suites.tmc_compact.profiles import resolve


class EdgeDurabilityFixtures(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'tmp',prefix='edge_durability_')
        self.root=Path(self.tmp.name)
        self.native=patch('tmc_net.edge_runtime.subprocess.Popen',side_effect=AssertionError('NATIVE_FORBIDDEN'))
        self.optimizer=patch('torch.optim.Adam.step',side_effect=AssertionError('OPTIMIZER_FORBIDDEN'))
        self.native.start(); self.optimizer.start()

    def tearDown(self):
        self.native.stop(); self.optimizer.stop(); self.tmp.cleanup()

    def savers(self):
        model=PeerDDQN({'0':(2,2)},training_identity='Peer-DDQN-adapt_COMPACT')
        policy=PAADPolicy()
        return [('victim',lambda path:model.save(path,1)),('attacker',policy.save)]

    def test_checkpoint_fsync_precedes_publication(self):
        for name,save in self.savers():
            with self.subTest(model=name):
                path=self.root/(name+'.pt'); events=[]
                real_sync=os.fsync; real_replace=os.replace
                def synced(fd): events.append('fsync'); return real_sync(fd)
                def replaced(source,target):
                    self.assertFalse(Path(target).exists())
                    self.assertEqual(events[-1],'fsync')
                    self.assertGreater(Path(source).stat().st_size,0)
                    events.append('replace'); return real_replace(source,target)
                with patch('os.fsync',side_effect=synced),patch('os.replace',side_effect=replaced): save(path)
                self.assertEqual(events[:2],['fsync','replace'])
                self.assertTrue(path.is_file()); self.assertFalse(path.with_name(path.name+'.pending').exists())
                self.assertIn('schema',torch.load(path,weights_only=True))

    def test_failed_serialization_preserves_private_pending_without_final(self):
        for name,save in self.savers():
            with self.subTest(model=name):
                path=self.root/(name+'.pt'); pending=path.with_name(path.name+'.pending')
                def broken(payload,stream): stream.write(b'PARTIAL_FIXTURE'); raise OSError('FIXTURE_DISK_FAILURE')
                with patch('torch.save',side_effect=broken):
                    with self.assertRaisesRegex(OSError,'FIXTURE_DISK_FAILURE'): save(path)
                self.assertFalse(path.exists()); self.assertEqual(pending.read_bytes(),b'PARTIAL_FIXTURE')
                with self.assertRaises(FileExistsError): save(path)
                self.assertEqual(pending.read_bytes(),b'PARTIAL_FIXTURE')

    def test_failed_sync_never_publishes_checkpoint(self):
        for name,save in self.savers():
            with self.subTest(model=name):
                path=self.root/(name+'.pt')
                with patch('os.fsync',side_effect=OSError('FIXTURE_SYNC_FAILURE')):
                    with self.assertRaisesRegex(OSError,'FIXTURE_SYNC_FAILURE'): save(path)
                self.assertFalse(path.exists()); self.assertGreater(path.with_name(path.name+'.pending').stat().st_size,0)

    def _driver(self,broken):
        class BoundaryOnlyPolicy(PAADPolicy):


            def choose(self,*a,**kw):
                from tmc_net.attacks import AttackDecision
                self.training_cycles+=1
                return AttackDecision(None,None,None,None,json.dumps({'costs':{'F':0,'B':0,'PGD_steps':0}}))
            def observe(self,*a,**kw): pass
            def update(self,**kw):
                self.updates+=1
                receipt={'update':self.updates,'effective_direction_update':False,'FIXTURE':True}
                self.update_receipts.append(receipt); return receipt
        class BoundaryOnlyRollout:
            H=2; D=100; horizon=400; remaining_budget=1
            q_fn=staticmethod(lambda *a:None)
            def __init__(self): self.cycles=0
            def views(self,cycle): return ()
            def step(self,decision): self.cycles+=1; return {'raw_reward':0.,'done':self.cycles==2}
            def finish(self): return {'objective_receipt':{'normalizer':100,'raw_cost_sum':0}}
            def close(self): pass
        task=dict(task_id='FIXTURE_DURABILITY',phase='train_attacker',environment='edge',profile='compact_train',
            victim_seed=0,episode_index=0,random_seed=17000,load=.1,resolved=resolve('edge','compact_train',.1,0))
        task['resolved']['H']=2
        out=self.root/'attempts'/task['task_id']/'attempt_01'
        original_write=training.write_json; events=[]
        def write(path,value):
            if Path(path).name=='backend_receipt.json':
                checkpoint=training.local_path(self.root,value['checkpoint'])
                self.assertTrue(checkpoint.is_file())
                self.assertFalse(checkpoint.with_name(checkpoint.name+'.pending').exists())
                self.assertEqual(torch.load(checkpoint,weights_only=True)['updates'],1)
                events.append('verified_checkpoint_before_receipt')
            return original_write(path,value)
        def fail_save(payload,stream): stream.write(b'FAILED_FIXTURE'); raise OSError('FIXTURE_CHECKPOINT_FAILURE')
        with patch('tmc_net.paad.PAADPolicy',BoundaryOnlyPolicy),patch.object(training,'write_json',side_effect=write):
            if broken:
                with patch('torch.save',side_effect=fail_save):
                    with self.assertRaisesRegex(OSError,'FIXTURE_CHECKPOINT_FAILURE'):
                        training.execute_episode(task,self.root,out,lambda *a:BoundaryOnlyRollout())
                self.assertFalse((out/'backend_receipt.json').exists())
                self.assertFalse((training.checkpoint_directory(task,self.root)/'attacker_progress.json').exists())
                self.assertTrue((out/'attacker_boundary.pt.pending').exists())
                self.assertEqual(events,[])
            else:
                result=training.execute_episode(task,self.root,out,lambda *a:BoundaryOnlyRollout())
                self.assertEqual(events,['verified_checkpoint_before_receipt'])
                self.assertTrue((out/'backend_receipt.json').is_file()); self.assertEqual(result['updates'],1)

    def test_driver_does_not_publish_receipt_after_partial_save(self): self._driver(True)

    def test_driver_publishes_receipt_only_after_readable_checkpoint(self): self._driver(False)

    def test_linux_wrapper_arms_only_direct_child_and_checks_parent_race(self):
        command=['/project/jdk/bin/java','-jar','/project/runtime/tmc.jar']
        with patch('tmc_net.edge_runtime.sys.platform','linux'),patch('tmc_net.edge_runtime.os.getpid',return_value=812):
            argv,guard=_java_child_command(command)
        self.assertEqual(argv[3:],[str(812),*command]); self.assertIn('PDEATHSIG',guard)
        with patch('tmc_net.edge_runtime.sys.platform','win32'):
            self.assertEqual(_java_child_command(command),(command,'EXACT_CHILD_HANDLE_ONLY'))
        class ParentGone(Exception): pass
        for parent,prctl_result in [(812,0),(1,0),(812,-1)]:
            with self.subTest(parent=parent,prctl=prctl_result):
                lib=types.SimpleNamespace(prctl=Mock(return_value=prctl_result))
                fake_os=types.SimpleNamespace(getppid=lambda:parent,execv=Mock(),_exit=Mock(side_effect=ParentGone))
                modules={'ctypes':types.SimpleNamespace(CDLL=Mock(return_value=lib),c_int=int,c_ulong=int,get_errno=lambda:1),
                    'os':fake_os,'signal':types.SimpleNamespace(SIGTERM=15),
                    'sys':types.SimpleNamespace(argv=['bootstrap','812',*command])}
                builtins_copy=dict(vars(builtins),__import__=lambda name,*a,**kw:modules[name])
                run=lambda:exec(compile(_LINUX_JAVA_CHILD_BOOTSTRAP,'fixture','exec'),{'__builtins__':builtins_copy})
                if prctl_result:
                    with self.assertRaises(OSError): run()
                    fake_os.execv.assert_not_called()
                elif parent!=812:
                    with self.assertRaises(ParentGone): run()
                    fake_os._exit.assert_called_once_with(125); fake_os.execv.assert_not_called()
                else:
                    run(); lib.prctl.assert_called_once_with(1,15,0,0,0)
                    fake_os.execv.assert_called_once_with(command[0],command)


if __name__=='__main__': unittest.main()
