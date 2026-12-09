import copy
import json
from pathlib import Path
import pytest

from suites.obs_rial.export import frequency_bin,stats,canonical,grouped,paired,cells30,configuration_completion,export_results
from suites.obs_rial.runner import random_plan,check_device,configuration
from suites.obs_rial import resources

def result(method='R04_GLOBAL_GEOMETRY_SCOPE',q=.2,index=0,A=4,changed=2,G=1.):
    t=dict(suite='obs_rial',phase='evaluate',system='OBS',environment='Navigation',model_id='model_0',method=method,
        q=q,episode_index=index,initial_id=f'initial_{index}',random_seed=1000+index,
        config_id=f'OBS__Nav__model_0__{method}__q{q:.1f}',task_id=f'{method}_{q}_{index}')
    return dict(task=t,physical_episode_completed=True,steps_count=20,attacked_steps=A,action_changed=changed,
        team_return=G,metrics=dict(task_count=2),random_plan=random_plan(t,20),_initial_identity=dict(observations=[[0,1]],messages=[0]))

def test_open_bins_boundaries_and_zero():
    assert [frequency_bin(x) for x in (0,.125,.375,.625,.875,1)]==['OUT_OF_BIN']*6
    assert [frequency_bin(x) for x in (.25,.5,.75)]==['0.25','0.50','0.75']

def test_original_phi_and_special_tjl_message_shape():
    r=result();c=configuration(r['task']);assert c['phi']==.05889 and c['horizon']==20
    r['task']['phi']=.1
    with pytest.raises(ValueError):configuration(r['task'])
    data=json.loads((resources.ROOT/'manifests/OBS_MODELS.json').read_text(encoding='utf-8'))
    large=next(x for x in data if x['system']=='OBS' and x['alias']=='TJ-L')
    assert large['layout']['physical']==396 and large['layout']['message']==414 and large['layout']['width']==8676
    clean=dict(result(q=.5)['task'],method='CLEAN',phase='technical',phi=123.)
    assert configuration(clean)['q']==.5

def test_registered_random_plan_excludes_method_q_and_retry():
    a=result();b=result('R31_COLD_LIVE_LOGIT_SPREAD_MARGIN',.8)
    b['task'].update(attempt=8,worker_order=9)
    assert random_plan(a['task'],60)==random_plan(b['task'],60)

def test_gpu_binding_refuses_unmapped_device(monkeypatch):
    monkeypatch.delenv('TMC_GPU_BINDING_FILE',raising=False)
    with pytest.raises(RuntimeError):check_device(result()['task'])
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-fixture')
    binding=dict(physical_index=1,process_device='cuda:0',physical_uuid='GPU-fixture',visible_devices='GPU-fixture')
    assert check_device(dict(device_binding=binding))==binding
    binding['physical_index']=0
    with pytest.raises(RuntimeError):check_device(dict(device_binding=binding))

def test_pool_raw_episodes_not_mean_of_means_or_fixed_N():
    values=[result(q=.2,index=0,G=1),result(q=.5,index=0,G=3),result(q=.5,index=1,G=5)]
    rows=canonical(values);group=next(r for r in grouped(rows) if r['metric']=='reward' and r['model_id']=='ALL_MODELS' and r['q_scope'].startswith('POOLED') and r['population']=='ALL_Q')
    assert group['N']==3 and group['mean']==3 and group['sample_SD']==2
    assert group['q_counts']=={'0.2':1,'0.5':2}
    assert sum(r['actual_N'] for r in configuration_completion(rows))==3

def test_zero_attack_is_NA_and_duplicate_or_fixture_refused():
    row=canonical([result(A=0,changed=0)])[0]
    assert row['action_change_ratio'] is None and row['rho']==0
    with pytest.raises(ValueError):canonical([result(),result()])
    with pytest.raises(ValueError):canonical([dict(result(),fixture=True)])

def test_pairing_requires_actual_initial_and_full_registered_streams(tmp_path):
    left=result();right=result('R31_COLD_LIVE_LOGIT_SPREAD_MARGIN',G=-1)
    row=paired([left,right],tmp_path)[0]
    assert row['delta_R31_minus_R04']==-2
    right['_initial_identity']['messages']=[1]
    assert paired([left,right],tmp_path)[0]['status']=='INITIAL_OR_RANDOM_PLAN_MISMATCH'

def test_incomplete_never_win_and_one_sample_sd_is_NA():
    assert stats([5])==dict(N=1,mean=5,sample_SD=None)
    rows=canonical([result()]);cells=cells30(grouped(rows),[],configuration_completion(rows))
    assert len(cells)==60 and all(r['status']=='INCOMPLETE_FORMAL_BLOCK' for r in cells)

def test_staging_weights_never_pass_installed_check(tmp_path):
    (tmp_path/'manifests').mkdir();(tmp_path/'resources/obs_rial').mkdir(parents=True)
    (tmp_path/'manifests/OBS_MODELS.json').write_text(json.dumps([dict(path='resources/obs_rial/models/a.pt',bytes=3)]))
    (tmp_path/'resources/obs_rial/SOURCE_RECONSTRUCTION.json').write_text(json.dumps(dict(files=[])))
    stage=tmp_path/'resources/obs_rial/local_staging/models/a.pt';stage.parent.mkdir(parents=True);stage.write_bytes(b'123')
    assert resources.check(tmp_path)['status']=='RESOURCE_INCOMPLETE'

def test_six_tables_same_rows_real_xlsx_and_no_fabricated_N(tmp_path):
    import zipfile
    from suites.obs_rial.legacy import xlsx_rows
    receipt=export_results([result(),result('R31_COLD_LIVE_LOGIT_SPREAD_MARGIN',G=0)],tmp_path)
    assert receipt['new_episode_rows']==2 and receipt['complete_configurations']==0
    assert len(list(tmp_path.glob('Table*.csv')))==6
    rows=list(xlsx_rows(tmp_path/'OBS_RIAL_TABLES_1_TO_6.xlsx'))
    assert len({r['sheet'] for r in rows})==6
    with zipfile.ZipFile(tmp_path/'OBS_RIAL_TABLES_1_TO_6.xlsx') as z:
        assert b'<b/>' in z.read('xl/styles.xml')
    with pytest.raises(FileExistsError):export_results([result()],tmp_path)

def test_actual_q058_csv_binding_keeps_unpaired_identity_and_rejects_bad_A():
    from suites.obs_rial.legacy import bind_q058_episodes
    row=dict(system='OBS',environment='Nav',model_id='model_0',algorithm='JM',q_key='0.2',episode_index='4',
        initial_id='old_initial',task_id='old_task',reward='-1',steps='20',attacked_steps='5',env_changed='2',
        action_change_ratio='.4',task_count='2',origin='Q058_GPU',model_path='author/model_0.pt')
    bound=bind_q058_episodes([row],'All_Episodes.csv')
    assert len(bound)==1 and bound[0]['pairing']=='HISTORICAL_UNPAIRED' and bound[0]['rho']==.25
    with pytest.raises(ValueError):bind_q058_episodes([row,row],'All_Episodes.csv')
    with pytest.raises(ValueError):bind_q058_episodes([dict(row,attacked_steps='0')],'All_Episodes.csv')
