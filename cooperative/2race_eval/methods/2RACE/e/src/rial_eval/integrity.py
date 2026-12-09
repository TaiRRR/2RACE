import zlib
from pathlib import Path
from .plan import PACKAGE
from .storage import read,atomic

def entry(path,base=PACKAGE):
    crc=0
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):crc=zlib.crc32(block,crc)
    return dict(path=Path(path).relative_to(base).as_posix(),bytes=Path(path).stat().st_size,crc32=f'{crc:08x}')

def build_inventory():
    paths=[]
    for folder in ('src','data','configs','deploy','runtime'):
        paths.extend(p for p in (PACKAGE/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    paths.extend(PACKAGE/x for x in ('MODEL_INDEX.json','SOURCE_INDEX.json'))
    result=dict(scope='runtime sources, weights, configuration, installation locks',algorithm='CRC32_ONE_TIME_NOT_SHA',files=[entry(p) for p in sorted(paths)])
    atomic(PACKAGE/'RUNTIME_INVENTORY.json',result);return result

def verify(run=None):
    expected=read(PACKAGE/'RUNTIME_INVENTORY.json')
    for old in expected['files']:
        p=PACKAGE/old['path']
        if not p.is_file() or entry(p)!=old:raise RuntimeError('PACKAGED_FILE_DRIFT: '+old['path'])
    if run is not None:
        frozen=Path(run)/'RUNTIME_IDENTITY.json'
        if frozen.exists() and read(frozen)!=expected:raise RuntimeError('RUN_CODE_OR_MODEL_IDENTITY_CHANGED')
        if not frozen.exists():atomic(frozen,expected)
    return expected
