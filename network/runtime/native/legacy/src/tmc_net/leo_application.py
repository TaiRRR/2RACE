from pathlib import Path
import os


def inherited_lock_fds(environ=None):
    env = os.environ if environ is None else environ
    raw = env.get('TMC_APP_LOCK_FDS', '')
    if not raw:
        raise RuntimeError('Application scientific worker requires inherited lock descriptors')
    values = tuple(int(v) for v in raw.split(','))
    if len(set(values)) != len(values) or any(v < 3 for v in values):
        raise ValueError('Invalid inherited application lock descriptors')
    if os.name != 'posix':
        raise RuntimeError('Application native execution is Linux server only')
    for fd in values:
        os.fstat(fd)
    return values


def child_environment(baseline_root, output, base_env):
    root, out = Path(baseline_root).resolve(), Path(output).resolve()
    source = Path(__file__).resolve().parents[1]
    derived = source.parent
    release = derived.parents[1]
    if out == root or root in out.parents:
        raise ValueError('Application output must not be inside the read-only baseline')
    env = dict(base_env)
    env.update(PYTHONPATH=os.pathsep.join((str(source), str(derived), str(release), str(root))),
        PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
        TMC_APP_BASELINE_ROOT=str(root), TMC_APP_OUTPUT=str(out),
        TMC_PROJECT_ROOT=str(root))

    for variable, suffix in (('MPLCONFIGDIR','matplotlib'), ('IPYTHONDIR','ipython'),
        ('KERAS_HOME','keras'), ('NUMBA_CACHE_DIR','numba'), ('PYTHONPYCACHEPREFIX','pycache'),
        ('CUDA_CACHE_PATH','cuda'), ('XDG_CACHE_HOME','xdg'),
        ('TMP','tmp'), ('TEMP','tmp'), ('TMPDIR','tmp')):
        path = out / '_runtime' / suffix
        path.mkdir(parents=True, exist_ok=True)
        env[variable] = str(path)
    if env.get('TMC_NETWORK_SUPPLEMENT') != '2RACE_NETWORK_SUPPLEMENT_R1':
        env.pop('TMC_RUN_ROOT', None)
    return env
