import csv, json, os, platform, re, subprocess, sys
from pathlib import Path
from .storage import atomic,read,utc
from .plan import PACKAGE,RUN_ID

def host_gpu():
    query='index,uuid,pci.bus_id,name,driver_version,memory.total,memory.used,memory.free,compute_cap'
    out=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu='+query,'--format=csv,noheader,nounits'],text=True,timeout=20)
    lines=list(csv.reader(out.strip().splitlines()))
    if len(lines)!=1 or len(lines[0])!=9:raise RuntimeError('BLOCKED_HOST_GPU1_QUERY')
    vals=[x.strip() for x in lines[0]]
    if vals[0]!='1' or not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',vals[1]):raise RuntimeError('BLOCKED_FULL_GPU1_UUID')
    info=dict(zip(query.split(','),vals));info['index']=1
    info['compute_cap']=float(info['compute_cap'])

    mig=subprocess.run(['nvidia-smi','-i','1','--query-gpu=mig.mode.current','--format=csv,noheader'],capture_output=True,text=True,timeout=20)
    if mig.returncode==0 and 'Enabled' in mig.stdout:raise RuntimeError('BLOCKED_MIG_MAPPING')
    return info

def external_allocation(uuid,environ=None,container=None):
    e=os.environ if environ is None else environ
    c=Path('/.dockerenv').exists() if container is None else container
    cv=e.get('CUDA_VISIBLE_DEVICES','');nv=e.get('NVIDIA_VISIBLE_DEVICES','')
    scheduled=bool(e.get('SLURM_JOB_ID') or e.get('PBS_JOBID') or c)
    if scheduled:
        if cv!=uuid and nv!=uuid:raise RuntimeError('BLOCKED_EXTERNAL_ALLOCATION_AMBIGUOUS')
    elif cv not in ('','1',uuid):raise RuntimeError('BLOCKED_EXISTING_CUDA_ALLOCATION')

def preflight(run,bind=True):
    from .integrity import verify
    run=Path(run).resolve();verify(run if bind else None);g=host_gpu();external_allocation(g['uuid'])
    conda=Path('./miniconda3/bin/conda')
    if not conda.is_file():raise RuntimeError('BLOCKED_CONDA_NOT_FOUND')
    if platform.machine() not in ('x86_64','AMD64'):raise RuntimeError('BLOCKED_NON_X86_64_LOCK')
    for model in read(PACKAGE/'MODEL_INDEX.json'):
        p=PACKAGE/model['path']
        if not p.is_file() or p.stat().st_size!=model['bytes']:raise RuntimeError('BLOCKED_MODEL_FILE: '+str(p))
    path=run/'GPU_BINDING.json'
    if path.exists():
        old=read(path)
        if old['gpu_uuid']!=g['uuid'] or old['pci_bus_id']!=g['pci.bus_id'] or old['physical_gpu_index']!=1:
            raise RuntimeError('BLOCKED_GPU1_IDENTITY_CHANGED')
        binding=old
    else:
        binding=dict(run_id=RUN_ID,run_path=str(run),physical_gpu_index=1,gpu_uuid=g['uuid'],pci_bus_id=g['pci.bus_id'],logical_device='cuda:0',
                     device_binding_id='host-index1-'+g['uuid'],locked_utc=utc(),driver=g['driver_version'],compute_cap=g['compute_cap'],gpu_name=g['name'])
        if bind:atomic(path,binding)
    receipt=dict(status='PREFLIGHT_ONLY_NO_CUDA_CONTEXT',checked_utc=utc(),gpu=g,os=platform.platform(),libc=platform.libc_ver(),python=sys.version,
                 protected_environment='./miniconda3/envs/rscigoff',model_files=15)
    if bind:atomic(run/'PREFLIGHT.json',receipt)
    return binding

def verify_launch_env(binding,env=None):
    e=os.environ if env is None else env
    if e.get('CUDA_VISIBLE_DEVICES')!=binding['gpu_uuid']:raise RuntimeError('GPU_UUID_VISIBILITY_NOT_SET')
    if e.get('CUDA_DEVICE_ORDER')!='PCI_BUS_ID':raise RuntimeError('CUDA_DEVICE_ORDER_NOT_SET')
    if binding['physical_gpu_index']!=1 or binding['logical_device']!='cuda:0':raise RuntimeError('INVALID_DEVICE_IDENTITY')
    if e.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise RuntimeError('CUBLAS_CONFIG_NOT_SET_BEFORE_IMPORT')

def guard(run):
    from .integrity import verify
    verify(run)
    from .installation import verify as verify_installation
    verify_installation(run)
    binding=read(Path(run)/'GPU_BINDING.json');verify_launch_env(binding)
    now=host_gpu()
    if now['uuid']!=binding['gpu_uuid'] or now['pci.bus_id']!=binding['pci_bus_id']:raise RuntimeError('GPU1_DRIFT')
    import torch
    if not torch.cuda.is_available() or torch.version.cuda is None:raise RuntimeError('CUDA_REQUIRED_NO_CPU_FALLBACK')
    if torch.cuda.device_count()!=1:raise RuntimeError('EXACTLY_ONE_VISIBLE_GPU_REQUIRED')
    torch.cuda.set_device(0)
    prop=torch.cuda.get_device_properties(0)
    actual=str(getattr(prop,'uuid',''))
    if not actual.startswith('GPU-') and re.fullmatch(r'[0-9a-fA-F-]{36}',actual):actual='GPU-'+actual
    if actual.lower()!=binding['gpu_uuid'].lower():raise RuntimeError('ACTUAL_CUDA_UUID_NOT_VERIFIED: '+actual)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    arches=torch.cuda.get_arch_list();cap=(prop.major,prop.minor)
    supported=[(int(x[3:-1]),int(x[-1])) for x in arches if re.fullmatch('sm_[0-9]+',x)]
    if not any(a==cap[0] and b<=cap[1] for a,b in supported):raise RuntimeError('BLOCKED_CUDA_BUILD_ARCHITECTURE')
    selected=read(Path(run)/'CUDA_BUILD_SELECTION.json')
    if torch.__version__.split('+')[0]!=selected['torch_version'] or torch.version.cuda!=selected['cuda_version']:
        raise RuntimeError('TORCH_BUILD_NOT_LOCKED_SELECTION')
    result=dict(binding,actual_gpu_uuid=actual,visible_devices=1,torch_version=torch.__version__,torch_cuda_build=torch.version.cuda,
                current_driver=now['driver_version'],precision_flags=dict(dtype='float32',AMP=False,TF32=False,compile=False),architecture=list(cap),arch_list=arches,verified_utc=utc())
    backend={k:result[k] for k in ('actual_gpu_uuid','torch_version','torch_cuda_build','current_driver','precision_flags','architecture')}
    bp=Path(run)/'EXECUTION_BACKEND.json'
    if bp.exists() and read(bp)!=backend:raise RuntimeError('EXECUTION_BACKEND_CHANGED_DO_NOT_MIX')
    if not bp.exists():atomic(bp,backend)
    return result

def select_build(run):
    run=Path(run);b=read(run/'GPU_BINDING.json');g=host_gpu()
    if g['uuid']!=b['gpu_uuid']:raise RuntimeError('GPU_UUID_DRIFT')
    driver=tuple(map(int,g['driver_version'].split('.')));cc=g['compute_cap']
    libc=tuple(map(int,platform.libc_ver()[1].split('.')))
    if libc<(2,17):raise RuntimeError('BLOCKED_GLIBC')
    if cc in (6.0,6.1,7.0,7.5,8.0,8.6,8.9,9.0) and driver>=(520,61,5):
        build='cu118';cuda='11.8';version='2.7.1' if libc>=(2,28) else '2.5.1'
    elif cc in (10.0,12.0) and driver>=(570,26) and libc>=(2,28):build='cu128';cuda='12.8';version='2.7.1'
    else:raise RuntimeError('BLOCKED_CUDA_BUILD_SELECTION: unsupported driver/architecture, do not install latest')
    sel=dict(torch_version=version,cuda_version=cuda,build=build,index_url='https://download.pytorch.org/whl/'+build,
             GPU=b['gpu_uuid'],driver=g['driver_version'],compute_cap=cc,selection_basis='fixed compatibility table; no outcome/performance selection')
    p=run/'CUDA_BUILD_SELECTION.json'
    if p.exists() and read(p)!=sel:raise RuntimeError('BUILD_SELECTION_DRIFT')
    atomic(p,sel)

    from .storage import atomic_bytes
    wheel=next(r for r in read(PACKAGE/'runtime/TORCH_WHEEL_METADATA.json') if r['version']==version and r['build']==build)
    atomic_bytes(run/'requirements-torch-cuda.lock.txt',('torch @ '+wheel['url']+'\n').encode())
    atomic_bytes(run/'requirements-cuda-deps.lock.txt',(PACKAGE/'runtime'/f'deps-torch-{version}-{build}.lock.txt').read_bytes())
    atomic_bytes(run/'TORCH_INDEX_URL.txt',(sel['index_url']+'\n').encode())
    return sel
