from __future__ import annotations
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid
import urllib.request
import zipfile
import http.client


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def git(args: list[str], cwd: Path, log: Path, timeout: int) -> str:
    if shutil.which('git') is None:
        raise RuntimeError('Git transport/checkout requires git; archive/raw transport needs no Git installation.')
    env = os.environ.copy()
    env['GIT_TERMINAL_PROMPT'] = '0'
    result = subprocess.run(['git', *args], cwd=str(cwd), env=env,
                            capture_output=True, text=True, encoding='utf-8',
                            errors='replace', timeout=timeout, check=False)
    with log.open('a', encoding='utf-8') as f:
        f.write('\n$ git ' + ' '.join(args) + '\n')
        f.write(result.stdout + result.stderr)
        f.write('\nexit=' + str(result.returncode) + '\n')
    if result.returncode:
        raise RuntimeError('git returned %s; see %s' % (result.returncode, log))
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--only', nargs='+', help='One or more names from configs/sources.json')
    p.add_argument('--fetch', action='store_true', help='Actually fetch (default: show plan only)')
    p.add_argument('--timeout', type=int, default=900, help='Per Git command timeout, seconds')
    p.add_argument('--transport', choices=['git', 'archive'], default='git', help='Official commit-pinned codeload fallback; never fabricates a Git checkout')
    a = p.parse_args(argv)
    root = a.root.resolve()
    if not (root / '.TMC_NETWORK_PILOT').is_file():
        p.error('Project marker missing; choose the separate TMC pilot root.')
    spec = json.loads((root / 'configs/sources.json').read_text(encoding='utf-8'))
    allowed = {r['name']: r for r in spec['repos']}
    names = a.only or list(allowed)
    if set(names) - set(allowed):
        p.error('Unknown source name: ' + str(set(names) - set(allowed)))
    for n in names:
        r = allowed[n]
        if not re.fullmatch(r'https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git', r['url']):
            p.error('Not an approved public GitHub HTTPS URL: ' + r['url'])
        print(n, r['url'], '->', root / 'vendor/upstream' / n)
    if not a.fetch:
        print('PLAN ONLY. Add --fetch to download; nothing was changed.')
        return 0
    if a.timeout <= 0:
        p.error('--timeout must be positive')
    out = root / 'vendor/upstream'
    out.mkdir(parents=True, exist_ok=True)
    prov = root / 'provenance'
    prov.mkdir(exist_ok=True)
    guard = prov / '.source_fetch.lock'
    try:
        fd = os.open(str(guard), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        print('Another fetch lock exists. Inspect its owner before manually resolving: ' + str(guard), file=sys.stderr)
        return 2
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(json.dumps({'pid': os.getpid(), 'started_utc': dt.datetime.now(dt.timezone.utc).isoformat()}))
    lockfile = prov / 'UPSTREAM_LOCK.json'
    lock = json.loads(lockfile.read_text(encoding='utf-8')) if lockfile.exists() else {'schema': 'UPSTREAM_LOCK_V1', 'repos': {}}
    errors = []
    try:
        for n in names:
            r = allowed[n]; dest = out / n; log = prov / (n + '_fetch.log')
            try:
                if dest.exists():
                    prior = lock['repos'].get(n)
                    if not prior:
                        raise RuntimeError('Directory exists without a recorded lock; not overwritten: ' + str(dest))
                    if prior.get('file_sizes') is not None and prior.get('transport') != 'git':
                        inventory = prior['file_sizes']
                        actual = {p.relative_to(dest).as_posix(): p.stat().st_size for p in dest.rglob('*') if p.is_file()}
                        if actual != inventory:
                            raise RuntimeError('Archive inventory differs from source lock; not overwritten.')
                        print('REUSED_LOCKED_FILES', n, prior['commit'][:12], flush=True)
                        continue
                    head = git(['rev-parse', 'HEAD'], dest, log, a.timeout)
                    origin = git(['remote', 'get-url', 'origin'], dest, log, a.timeout)
                    if head != prior['commit'] or origin.rstrip('/') != r['url'].rstrip('/'):
                        raise RuntimeError('Existing checkout differs from recorded commit/origin; kept unchanged.')
                    dirty = git(['status', '--porcelain'], dest, log, a.timeout)
                    if dirty:
                        raise RuntimeError('Upstream checkout is modified; preserve it and use a separate patch worktree/copy.')
                    print('REUSED', n, head[:12]); continue
                stage = out / (n + '.partial-' + uuid.uuid4().hex[:8])
                prior = lock['repos'].get(n, {})
                if prior.get('repository_complete') is False and prior.get('files'):
                    recorded = prior['files']
                    items = [dict(v, path=k) for k, v in recorded.items()] if isinstance(recorded, dict) else recorded
                    stage.mkdir()
                    for item in items:
                        target = (stage / item['path']).resolve()
                        if not target.is_relative_to(stage.resolve()):
                            raise RuntimeError('Unsafe locked source path')
                        expected = 'https://raw.githubusercontent.com/' + r['repository'] + '/' + prior['commit'] + '/'
                        if not item['url'].startswith(expected):
                            raise RuntimeError('Source URL does not match recorded repository and commit')
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with urllib.request.urlopen(item['url'], timeout=a.timeout) as response, target.open('xb') as f:
                            shutil.copyfileobj(response, f)
                        if target.stat().st_size != item['bytes']:
                            raise RuntimeError('Locked file size mismatch: ' + item['path'])
                    stage.rename(dest)
                    print('DOWNLOADED_LOCKED_SUBSET', n, prior['commit'], flush=True)
                    continue
                if a.transport == 'archive':
                    api = 'https://api.github.com/repos/' + r['repository'] + '/commits/' + (lock['repos'].get(n, {}).get('commit') or r.get('ref') or 'HEAD')
                    with urllib.request.urlopen(api, timeout=a.timeout) as response:
                        head = json.load(response)['sha']
                    if not re.fullmatch('[0-9a-f]{40}', head):
                        raise RuntimeError('Invalid commit from official API')
                    archive_url = 'https://codeload.github.com/' + r['repository'] + '/zip/' + head
                    download = root / '.cache' / 'sources' / (n + '-' + head + '.zip')
                    download.parent.mkdir(parents=True, exist_ok=True)
                    if not download.exists():
                        partial = download.with_suffix('.zip.partial-' + uuid.uuid4().hex[:8])
                        with urllib.request.urlopen(archive_url, timeout=a.timeout) as response, partial.open('wb') as f:
                            shutil.copyfileobj(response, f)
                        partial.rename(download)
                    stage.mkdir()
                    with zipfile.ZipFile(download) as z:
                        for item in z.infolist():
                            parts = item.filename.split('/')[1:]
                            if not parts or not any(parts):
                                continue
                            target = stage.joinpath(*parts).resolve()
                            if not target.is_relative_to(stage.resolve()) or item.external_attr >> 16 & 0o170000 == 0o120000:
                                raise RuntimeError('Unsafe archive member: ' + item.filename)
                            if item.is_dir():
                                target.mkdir(parents=True, exist_ok=True)
                            else:
                                target.parent.mkdir(parents=True, exist_ok=True)
                                with z.open(item) as src, target.open('xb') as dst:
                                    shutil.copyfileobj(src, dst)
                    stage.rename(dest)
                    lock['repos'][n] = {'url': r['url'], 'commit': head, 'relative_path': dest.relative_to(root).as_posix(),
                        'fetched_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'transport': 'github_commit_archive',
                        'archive_url': archive_url, 'commit_api': api, 'git_history_included': False,
                        'file_sizes': {p.relative_to(dest).as_posix(): p.stat().st_size for p in dest.rglob('*') if p.is_file()},
                        'status': 'SOURCE_DOWNLOADED_NOT_INSTALLED', 'assets_and_lfs_verified': False}
                    atomic_json(lockfile, lock)
                    print('DOWNLOADED_ARCHIVE', n, head, flush=True)
                    continue
                git(['clone', '--depth', '1', '--no-tags', r['url'], str(stage)], root, log, a.timeout)
                locked_ref = lock['repos'].get(n, {}).get('commit') or r.get('ref')
                if locked_ref:
                    git(['fetch', '--depth', '1', 'origin', locked_ref], stage, log, a.timeout)
                    git(['checkout', '--detach', 'FETCH_HEAD'], stage, log, a.timeout)
                head = git(['rev-parse', 'HEAD'], stage, log, a.timeout)
                branch = git(['branch', '--show-current'], stage, log, a.timeout)
                stage.rename(dest)
                lock['repos'][n] = {'url': r['url'], 'commit': head, 'branch_at_fetch': branch,
                                    'relative_path': dest.relative_to(root).as_posix(),
                                    'fetched_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                                    'status': 'SOURCE_DOWNLOADED_NOT_INSTALLED',
                                    'assets_and_lfs_verified': False}
                atomic_json(lockfile, lock)
                print('DOWNLOADED', n, head[:12])
            except (OSError, RuntimeError, subprocess.SubprocessError, http.client.HTTPException, zipfile.BadZipFile) as exc:
                errors.append({'source': n, 'error': str(exc)})
                with log.open('a', encoding='utf-8') as f:
                    f.write('\n' + dt.datetime.now(dt.timezone.utc).isoformat() + ' ' + type(exc).__name__ + ': ' + str(exc) + '\n')
                print('NOT_COMPLETE', n, str(exc), file=sys.stderr)
        atomic_json(prov / 'DOWNLOAD_RESULT.json', {'complete': not errors,
                   'requested': names, 'errors': errors, 'installed': False, 'experiments_started': False})
    finally:

        guard.unlink(missing_ok=True)
    return 2 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
