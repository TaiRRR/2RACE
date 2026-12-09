import io
import json
import tempfile
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from launcher.common import atomic_json, read_json
from launcher.store import Store
from launcher.monitor import watch,Reader,lines
from launcher.plans import tmc_plan,obs_plan,technical_plan
from launcher.gpu import bind
from suites.tmc_compact.profiles import resolve

class TTY(io.StringIO):
    def isatty(self):return True

class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.tasks=[dict(task_id=f'FIXTURE-{i}',config_id='FIXTURE-C',suite='obs_rial',phase='evaluate',
            label='OBS/Nav/model_0/R04/q=0.2',random_seed=i,initial_id=f'FIXTURE-{i}') for i in range(3)]
        self.store=Store(self.root,self.tasks,fixture=True)
    def tearDown(self):self.tmp.cleanup()
    def test_failed_and_uncommitted_do_not_count_resume_deduplicates(self):
        d=self.store.begin(self.tasks[0]);self.store.failure(self.tasks[0],d,'FIXTURE failure')
        d=self.store.begin(self.tasks[0]);atomic_json(d/'result.json',{'task_id':'FIXTURE-0','status':'SUCCESS','fixture':True})
        self.assertEqual(Store(self.root,self.tasks,True).phase_done[('obs_rial','evaluate')],0)
        self.store.commit(self.tasks[0],d,{'value':1})
        self.assertFalse(self.store.commit(self.tasks[0],d,{'value':2}))
        resumed=Store(self.root,self.tasks,True)
        self.assertEqual(resumed.phase_done[('obs_rial','evaluate')],1)
        self.assertEqual(len(list((self.root/'attempts/FIXTURE-0').glob('*'))),2)
    def test_transient_truncated_snapshot_keeps_last_count(self):
        d=self.store.begin(self.tasks[0]);self.store.commit(self.tasks[0],d,{})
        reader=Reader(self.root/'progress.json');old=reader.read()
        (self.root/'progress.json').write_text('{broken',encoding='utf8')
        self.assertEqual(reader.read(),old)
        self.assertIn('1/3',lines(reader.read())[0])
    def test_default_two_lines_no_diagnostics_and_no_model_import(self):
        self.store.snapshot(self.tasks[0]);value=read_json(self.root/'progress.json')
        value.update(loss=9,elapsed=100,ETA=1,reward=8,GPU='secret')
        rendered='\n'.join(lines(value))
        for forbidden in ('loss','elapsed','ETA','reward','GPU','PGD','PID','S/Lcap'):self.assertNotIn(forbidden,rendered)
        self.assertEqual(len(lines(value)),2)
    def test_non_tty_watch_once_plain_no_sleep(self):
        self.store.snapshot(self.tasks[0]);stream=io.StringIO()
        watch(self.root/'progress.json',interval=5,stream=stream,sleep=lambda _:self.fail('must not wait'))
        self.assertNotIn('\x1b',stream.getvalue());self.assertEqual(len(stream.getvalue().splitlines()),2)
    def test_finite_fake_clock_in_place_and_ctrl_c_no_stop(self):
        self.store.snapshot(self.tasks[0]);stream=TTY();ticks=[]
        def fake_sleep(seconds):
            ticks.append(seconds)
            if len(ticks)==2:raise KeyboardInterrupt
        with patch('pathlib.Path.glob',side_effect=AssertionError('monitor must not scan results')):
            watch(self.root/'progress.json',interval=5,stream=stream,sleep=fake_sleep)
        self.assertEqual(ticks,[5,5]);self.assertIn('\x1b[2A',stream.getvalue())
        self.assertTrue(stream.getvalue().endswith('\x1b[?25h'))
        self.assertFalse((self.root/'STOP_REQUEST.json').exists())
    def test_terminal_state_third_line_and_finite_exit(self):
        self.store.snapshot(self.tasks[0],state='STOPPED')
        s=TTY();watch(self.root/'progress.json',interval=5,stream=s,sleep=lambda _:self.fail('terminal wait'))
        self.assertIn('已温和停止',s.getvalue())
    def test_no_snapshot_does_not_fake_zero(self):
        s=io.StringIO();watch(self.root/'absent.json',stream=s)
        self.assertNotIn('0/',s.getvalue());self.assertIn('等待进度',s.getvalue())
    def test_fixture_cannot_enter_production_store(self):
        d=self.store.begin(self.tasks[0]);self.store.commit(self.tasks[0],d,{})
        with self.assertRaises(RuntimeError):Store(self.root,self.tasks,fixture=False)
    def test_result_rollforward_after_second_attempt_needs_no_third_start(self):
        task=self.tasks[0];first=self.store.begin(task);self.store.failure(task,first,'FIXTURE')
        second=self.store.begin(task)
        from launcher import store as module
        real_atomic=module.atomic_json
        def crash_marker(path,value):
            if Path(path).parent.name=='commits':raise OSError('FIXTURE CRASH AFTER RESULT FSYNC')
            return real_atomic(path,value)
        with patch.object(module,'atomic_json',side_effect=crash_marker):
            with self.assertRaises(OSError):self.store.commit(task,second,{})
        resumed=Store(self.root,self.tasks,True)
        self.assertTrue(resumed.recover_result(task));self.assertEqual(len(resumed.committed),1)
        self.assertEqual(len(list((self.root/'attempts'/task['task_id']).glob('attempt_*'))),2)
    def test_resume_rejects_same_id_changed_scientific_seed(self):
        task=self.tasks[0];d=self.store.begin(task);self.store.commit(task,d,{})
        changed=[dict(t,random_seed=999) if t['task_id']==task['task_id'] else t for t in self.tasks]
        with self.assertRaises(RuntimeError):Store(self.root,changed,True)
    def test_committed_identity_cannot_start_again(self):
        task=self.tasks[0];d=self.store.begin(task);self.store.commit(task,d,{})
        with self.assertRaises(RuntimeError):self.store.begin(task)
    def test_ctrl_c_does_not_signal_separate_fake_worker(self):
        self.store.snapshot(self.tasks[0])
        child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(15)'],stdin=subprocess.DEVNULL)
        try:
            def interrupt(_):raise KeyboardInterrupt
            watch(self.root/'progress.json',interval=5,stream=TTY(),sleep=interrupt)
            self.assertIsNone(child.poll())
        finally:
            child.terminate();child.wait(timeout=10)

class LauncherTests(unittest.TestCase):
    def test_launch_guard_retains_inode_and_archives_prior_owner_fixture(self):
        from launcher import launch_guard
        calls=[];fake=types.SimpleNamespace(LOCK_EX=1,LOCK_NB=2,LOCK_UN=8,flock=lambda fd,operation:calls.append(operation))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch.object(launch_guard,'ROOT',root),patch.object(launch_guard.sys,'platform','linux'),patch.dict(sys.modules,{'fcntl':fake}),patch('launcher.coordinator.process_identity',return_value={'pid':123,'start_ticks':'FIXTURE','cmdline':'FIXTURE'}):
                with launch_guard.LaunchGuard():pass
                path=root/'runs/start.guard';self.assertTrue(path.is_file())
                with launch_guard.LaunchGuard():pass
                self.assertEqual(len(list((root/'runs/launch_history').glob('*.json'))),1)
                self.assertTrue(path.is_file());self.assertEqual(calls,[3,8,3,8])
    def test_smoke_resume_clears_only_own_stop_and_keeps_all_identities_fixture(self):
        from launcher import smoke
        from launcher.common import write_jsonl
        plan=technical_plan(obs_plan())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);write_jsonl(root/'manifests/SERVER_TECHNICAL_PLAN.jsonl',plan)
            ready=lambda:{x:{'ready':x=='obs_rial'} for x in ('obs_rial','edge','leo')}
            args=types.SimpleNamespace(suite='all_ready',resume=False)
            def fake_run(run_root):self.assertFalse((run_root/'STOP_REQUEST.json').exists())
            with patch.object(smoke,'ROOT',root):
                smoke._smoke_locked(args,lambda:None,ready,fake_run)
                campaign=root/'runs/SERVER_TECHNICAL';atomic_json(campaign/'STOP_REQUEST.json',{'fixture':True})
                args.resume=True
                smoke._smoke_locked(args,lambda:None,ready,fake_run)
                self.assertEqual(len(list(__import__('launcher.common',fromlist=['read_jsonl']).read_jsonl(campaign/'tasks.jsonl'))),38)
                self.assertEqual(len(list(campaign.glob('resumed_stop_*'))),1)
    def test_start_and_resume_accept_monitor_same_interface(self):
        from launcher import cli
        with patch.object(cli,'start') as start:
            cli.main(['start','--suite','all_ready','--confirm-server-run','--monitor'])
            args=start.call_args[0][0]
            self.assertTrue(args.monitor);self.assertTrue(args.confirm_server_run)
            cli.main(['resume','--suite','all_ready','--confirm-server-run','--monitor'])
            self.assertTrue(start.call_args[0][0].monitor);self.assertTrue(start.call_args[0][1])
    def test_spawn_detaches_only_fake_process_and_attaches_readonly_watch(self):
        from launcher import cli
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=root/'runs/fixture';run.mkdir(parents=True)
            with patch.object(cli,'ROOT',root),patch.object(cli.subprocess,'Popen') as popen,patch.object(cli,'process_identity',return_value={'pid':42}),patch.object(cli,'watch') as watcher:
                popen.return_value.pid=42
                cli.spawn(run,monitor=True)
                args,kwargs=popen.call_args
                self.assertEqual(args[0][0],'nohup');self.assertTrue(kwargs['start_new_session'])
                self.assertEqual(kwargs['stdin'],subprocess.DEVNULL)
                watcher.assert_called_once_with(run/'progress.json',interval=5)

class PlanTests(unittest.TestCase):
    def test_calibration_each_source_complete_not_just_union(self):
        from launcher.plans import tmc_task
        from suites.tmc_compact.runner import aggregate_calibration
        methods=['JM','JW','CBTS','MMR','ML','NS','VL','ST','R04_Report','R31_Report']
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);tasks={};committed={}
            for ep in range(8):
                t=tmc_task('leo',0,'calibrate',.5,ep);tid=t['task_id'];tasks[tid]=t
                atomic_json(root/f'cal{ep}.json',{m:[float(i+ep) for i in range(80)] for m in methods})
                atomic_json(root/f'result{ep}.json',dict(victim_checkpoint='fixed-final-victim',calibration_scores_path=f'cal{ep}.json'))
                committed[tid]={'result':f'result{ep}.json'}
            target=tmc_task('leo',0,'evaluate',.5,0,'JM')
            path=aggregate_calibration(root,target,committed,tasks)
            self.assertEqual(read_json(path)['calibration_episodes'],8)
            data=read_json(root/'cal7.json');data.pop('JM');atomic_json(root/'cal7.json',data)
            with self.assertRaises(RuntimeError):aggregate_calibration(root,target,committed,tasks)
    def test_manifest_configuration_contract_all_180(self):
        from suites.obs_rial.runner import configuration
        obs=obs_plan();seen=set()
        for task in obs:
            if task['config_id'] not in seen:
                row=configuration(task);self.assertEqual(row['config_id'],task['config_id']);seen.add(task['config_id'])
        self.assertEqual(len(seen),180)
    def test_technical_identity_same_with_and_without_ours(self):
        known={t['task_id']:t for t in tmc_plan() if t['phase']=='technical'}
        all_tasks={t['task_id']:t for t in tmc_plan(True) if t['phase']=='technical'}
        canonical={t['task_id']:t for t in technical_plan(obs_plan()) if t['technical_group']=='post_training'}
        for tid,t in known.items():
            self.assertEqual(t['random_seed'],all_tasks[tid]['random_seed'])
            self.assertEqual(t['random_seed'],canonical[tid]['random_seed'])
    def test_counts_pairing_and_independent_stages(self):
        obs=obs_plan();tmc=tmc_plan();all_tmc=tmc_plan(True)
        self.assertEqual(len(obs),45000);self.assertEqual(len({x['initial_id'] for x in obs}),7500)
        for tasks,n in [(tmc,3200),(all_tmc,3500)]:
            self.assertEqual(sum(t['phase']=='evaluate' for t in tasks),n)
            self.assertEqual(len({t['task_id'] for t in tasks}),len(tasks))
        self.assertEqual(sum(t['phase'].startswith('train_') for t in tmc),1390)
        self.assertEqual(sum(t['phase'].startswith('validate_') for t in tmc),120)
        self.assertEqual(sum(t['phase']=='calibrate' for t in tmc),240)
        self.assertEqual(len(technical_plan(obs)),64)
        phases={p:{t['random_seed'] for t in tmc if t['phase']==p} for p in ('train_victim','train_attacker','calibrate','evaluate')}
        for a,sa in phases.items():
            for b,sb in phases.items():
                if a!=b:self.assertTrue(sa.isdisjoint(sb))
    def test_native_parameters_and_no_pilot_caps(self):
        a=resolve('edge','compact_train',.25);b=resolve('leo','compact_train',.75)
        self.assertEqual((a['horizon'],a['H'],a['B'],a['measurement_end']),(400,400,200,300))
        self.assertEqual((b['horizon'],b['block_size_bits'],b['H'],b['B'],b['measurement_end']),(8,518400,80,40,7))
        self.assertIsNone(b['routing_decision_limit']);self.assertIsNone(b['victim_updates_per_episode'])
        self.assertEqual(resolve('leo','pilot',.5)['block_size_bits'],64800)
    def test_physical_gpu1_uuid_process_zero(self):
        env,binding=bind(environ={},query='0, GPU-zero\n1, GPU-one\n')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'GPU-one');self.assertEqual(binding['process_device'],'cuda:0')
        with self.assertRaises(RuntimeError):bind(environ={'CUDA_VISIBLE_DEVICES':'0'},query='0, GPU-zero\n1, GPU-one\n')

if __name__=='__main__':unittest.main()
