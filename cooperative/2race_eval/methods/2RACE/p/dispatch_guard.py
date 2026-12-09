from pathlib import Path


def verify(ms, expected_module, expected_qualname, expected_file):
    handler=ms['methods'].execute
    actual=ms['episode'].run_episode.__globals__.get('execute')
    if actual is not ms['episode'].execute or actual is not handler:
        raise ValueError('DISPATCH_OLD_EPISODE_REFERENCE')
    if handler.__module__!=expected_module or handler.__qualname__!=expected_qualname:
        raise ValueError('DISPATCH_OLD_CALLABLE_DESPITE_LABEL')
    if Path(handler.__code__.co_filename).resolve()!=Path(expected_file).resolve():
        raise ValueError('DISPATCH_SOURCE_FILE_MISMATCH')
    return dict(status='PASS_REAL_EPISODE_CALLABLE',module=handler.__module__,qualname=handler.__qualname__,
                source=str(Path(handler.__code__.co_filename).resolve()),global_and_methods_same_object=True)


def install_checked(installer, expected_module, expected_qualname, expected_file):
    def install(system):
        ms=installer(system)
        verify(ms,expected_module,expected_qualname,expected_file)
        return ms
    return install
