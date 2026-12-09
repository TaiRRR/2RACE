import importlib

def modules(system):
    prefix='suites.obs_rial.frozen.'+('v12eval' if system=='OBS' else 'rial_eval')
    return {key:importlib.import_module(prefix+'.'+key) for key in ('methods','episode','rng')}
