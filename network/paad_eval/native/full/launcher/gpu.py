import os
import subprocess
from .common import atomic_json

def bind(run_root=None, environ=None, query=None):
    env=dict(os.environ if environ is None else environ)
    text=query if query is not None else subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    rows={int(x.split(',')[0].strip()):x.split(',')[1].strip() for x in text.strip().splitlines()}
    if 1 not in rows:raise RuntimeError('Physical GPU 1 is absent; no CPU fallback')
    uuid=rows[1];visible=env.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and visible.strip() not in ('1',uuid):
        raise RuntimeError('Existing CUDA_VISIBLE_DEVICES does not prove physical GPU 1: '+visible)
    if env.get('NVIDIA_VISIBLE_DEVICES') not in (None,'all','1',uuid):
        raise RuntimeError('Container GPU mapping requires explicit physical UUID verification')
    env['CUDA_DEVICE_ORDER']='PCI_BUS_ID';env['CUDA_VISIBLE_DEVICES']=uuid
    env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
        env[name]='1'
    binding=dict(physical_index=1,physical_uuid=uuid,visible_devices=uuid,process_device='cuda:0',source='nvidia-smi identity')
    if run_root is not None:
        path=run_root/'device_binding.json';atomic_json(path,binding);env['TMC_GPU_BINDING_FILE']=str(path)
    return env,binding
