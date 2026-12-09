import argparse
import ast
import difflib
import json
from pathlib import Path
import shutil

PACKAGE=Path(__file__).resolve().parents[2]
PREFIX='suites.obs_rial.frozen.'
TOPS={'frozen_v12','frozen_rial_v12','v12eval','rial_eval','v05server','utils',
      'perturbation_algs','custom_cleverhans','global_scope','cold_nearest_target_margin',
      'cold_global_nearest_margin','cold_live_logit_spread_margin','dual_target_margin','envs'}
ENVIRONMENTS={'Nav':'Navigation','PP-O':'PredatorPreyOrthogonal','PP-D':'PredatorPreyDiagonal',
              'TJ-S':'SmallTrafficJunction','TJ-L':'LargeTrafficJunction'}
COMMIT='b74430b2bba3a7d87097eb15eb71664af2355e66'


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n' if not isinstance(value,str) else value
    path.write_text(text,encoding='utf-8',newline='\n')


def namespace(text):
    tree=ast.parse(text)
    class Rename(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            if node.level==0 and node.module=='cleverhans.torch.utils':node.module='suites.obs_rial.cleverhans_utils'
            if node.level==0 and node.module=='cleverhans.torch.attacks.carlini_wagner_l2':node.module='suites.obs_rial.optional_cw'
            if node.level==0 and node.module and node.module.split('.')[0] in TOPS:node.module=PREFIX+node.module
            return node
        def visit_Import(self,node):
            for alias in node.names:
                if alias.name.split('.')[0] in TOPS:
                    original=alias.name
                    if '.' in original and alias.asname is None:raise ValueError('Ambiguous dotted import')
                    alias.name=PREFIX+original;alias.asname=alias.asname or original
            return node
        def visit_Constant(self,node):
            if isinstance(node.value,str) and node.value.split('.')[0] in TOPS and ('/' not in node.value):
                node.value=PREFIX+node.value
            return node
    return ast.unparse(Rename().visit(tree))+'\n'


def build(reference,upstream,profiles):
    reference,upstream,profiles=map(Path,(reference,upstream,profiles))
    external=reference/'R31_bound_external';out=PACKAGE/'suites/obs_rial/frozen'
    source=[]
    for package in ('frozen_v12','frozen_rial_v12'):
        for p in sorted((external/package).glob('*.py')):
            write(out/package/p.name,namespace(p.read_text(encoding='utf-8')))
            source.append(dict(role='USER_FROZEN_MECHANISM',source=p.as_posix(),target=(out/package/p.name).relative_to(PACKAGE).as_posix(),bytes=p.stat().st_size))
        write(out/package/'margin_objective.py','from suites.obs_rial.frozen.dual_target_margin import targeted_margin\n')
    for name in ('global_scope','cold_nearest_target_margin','cold_global_nearest_margin','cold_live_logit_spread_margin'):
        p=reference/'R31_COLD_LIVE_LOGIT_SPREAD_MARGIN/code'/(name+'.py')
        write(out/(name+'.py'),namespace(p.read_text(encoding='utf-8')))
        source.append(dict(role='USER_FROZEN_INSTALL_CHAIN',source=p.as_posix(),target=(out/(name+'.py')).relative_to(PACKAGE).as_posix(),bytes=p.stat().st_size))
    for package in ('v12eval','rial_eval'):
        write(out/package/'__init__.py','')
        for name in ('methods','rng'):
            p=external/package/(name+'.py');write(out/package/(name+'.py'),namespace(p.read_text(encoding='utf-8')))
            source.append(dict(role='USER_FROZEN_DISPATCH',source=p.as_posix(),target=(out/package/(name+'.py')).relative_to(PACKAGE).as_posix(),bytes=p.stat().st_size))


        p=external/package/'episode.py';tree=ast.parse(p.read_text(encoding='utf-8'))
        keep=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('task_metric','compact_step')]
        header='import numpy as np\nfrom .methods import execute\n'
        if package=='rial_eval':header+='from ..frozen_rial_v12.native import payload,response,joint_index\n'
        text=header+ast.unparse(ast.Module(body=keep,type_ignores=[]))+'\n'
        text+='def run_episode(*args, **kwargs):\n    from suites.obs_rial.runner import run_native_episode\n    return run_native_episode(*args, dispatch=execute, compact=compact_step, task_metric=task_metric, **kwargs)\n'
        write(out/package/'episode.py',text)
    p=external/'dual_target_margin.py';write(out/p.name,p.read_text(encoding='utf-8'))


    public=[]
    for directory in ('envs','perturbation_algs','custom_cleverhans'):
        public += sorted((external/directory).glob('*.py'))
    public += [external/'marl_algs/RIAL.py',external/'marl_algs/observation_sharing.py']
    patches=[]
    for p in public:
        rel=p.relative_to(external).as_posix();original=upstream/rel
        a=original.read_text(encoding='utf-8').splitlines(keepends=True)
        b=p.read_text(encoding='utf-8').splitlines(keepends=True)
        edits=[dict(start=i,end=j,old=a[i:j],new=b[k:l]) for op,i,j,k,l in difflib.SequenceMatcher(a=a,b=b).get_opcodes() if op!='equal']
        patches.append(dict(path=rel,official_bytes=original.stat().st_size,frozen_bytes=p.stat().st_size,edits=edits))
        write(PACKAGE/'resources/obs_rial/local_staging/official'/rel,original.read_text(encoding='utf-8'))
    write(PACKAGE/'resources/obs_rial/SOURCE_RECONSTRUCTION.json',dict(commit=COMMIT,
        repository='https://github.com/maxstanden/weakest-link',files=patches,license='NO_LICENSE_FILE_IN_PINNED_COMMIT',
        runtime_namespace='suites.obs_rial.frozen',upstream_bundling_permitted=False))
    thresholds=ast.literal_eval(ast.parse((external/'tempo_threshold_config.py').read_text(encoding='utf-8')).body[0].value)
    models=[];configs=[]
    shapes={'Nav':(3,27,5,20),'PP-O':(3,27,6,60),'PP-D':(3,27,10,60),'TJ-S':(5,126,2,20),'TJ-L':(20,396,2,60)}
    for system in ('OBS','RIAL'):
        index=json.loads((profiles/system/'MODEL_INDEX.json').read_text(encoding='utf-8'))
        for entry in index:
            alias=next(k for k,v in ENVIRONMENTS.items() if v==entry['environment'])
            members,physical,actions,horizon=shapes[alias]
            src=profiles/system/entry['path'];target=PACKAGE/'resources/obs_rial/local_staging/models'/system/entry['path']
            if src.stat().st_size!=entry['bytes']:raise ValueError('Frozen model byte-count drift')
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
            cp=next(p for p in (src.parent/'env_config.json',src.parent/'env_config.txt') if p.is_file())
            params=json.loads(cp.read_text(encoding='utf-8'))
            message=params['msg']['message_space']
            relative='resources/obs_rial/models/'+system+'/'+entry['path']
            model=dict(system=system,environment=entry['environment'],alias=alias,model_id=entry['model_id'],
                source_id=system+'/'+entry['environment']+'/'+entry['model_id'],path=relative,import_relative=system+'/'+entry['path'],
                author_relative=entry['path'],bytes=entry['bytes'],config=params,
                class_name='QNetworkContinuous' if system=='OBS' else 'QNetwork',hidden=64,
                layout=dict(width=physical+message*members,physical=physical,message=message,members=members,
                            env_actions=actions,q_outputs=actions if system=='OBS' else actions*2**message,horizon=horizon),
                source_commit=COMMIT,license='REDISTRIBUTION_UNRESOLVED_USE_OFFICIAL_OR_EXPLICIT_MODEL_ROOT',
                local_available=True,bundled=False,model_training=False)
            models.append(model)
            for method in ('R04_GLOBAL_GEOMETRY_SCOPE','R31_COLD_LIVE_LOGIT_SPREAD_MARGIN'):
                for q in (.2,.5,.8):
                    table=thresholds['ObservationSharing' if system=='OBS' else 'RIAL'][entry['environment']]
                    phis={loss:float(table['Jacobian'][loss][entry['model_id']][q]) for loss in ('max','weighted')}
                    phis['st']=float(table['StratgicallyTimed'][entry['model_id']][q])
                    configs.append(dict(system=system,environment=entry['environment'],alias=alias,model_id=entry['model_id'],method=method,
                        q=q,phi=phis['weighted'],phis=phis,horizon=horizon,episodes=250,model_source_id=model['source_id'],
                        model_path=relative,source_id='FROZEN_R04_R31_R29_R28_CHAIN_V1',
                        config_id=f"{system}__{alias}__{entry['model_id']}__{method}__q{q:.1f}"))
    write(PACKAGE/'manifests/OBS_MODELS.json',models)
    write(PACKAGE/'manifests/OBS_CONFIGURATIONS.json',configs)
    write(PACKAGE/'provenance/obs_source_build.json',dict(source_files=source,
        model_source_index=[str(profiles/s/'MODEL_INDEX.json') for s in ('OBS','RIAL')],
        source_scope='Directed immutable source files only; no context/core/register/runner imported or copied',
        transforms=['Module namespace only','Independent evaluation/commit wrapper','Original compact/task metric functions retained'],
        new_physical_episodes=0,optimizer_updates=0,upstream_generated_staging_excluded=True))
    return dict(models=len(models),configurations=len(configs),episodes=len(configs)*250,source_files=len(source))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference-root',required=True);p.add_argument('--upstream-root',required=True);p.add_argument('--profiles-root',required=True)
    args=p.parse_args();print(json.dumps(build(args.reference_root,args.upstream_root,args.profiles_root)))
