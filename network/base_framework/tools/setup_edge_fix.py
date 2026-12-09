from pathlib import Path
import argparse
import datetime as dt
import difflib
import json
import os
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'PILOT_FIX_20261016_R1'


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Source binding mismatch: ' + old[:100])
    return text.replace(old, new, 1)


def patch_source(relative, text):
    if relative.endswith('SimulationManagers/DiscreteTimeStepManager.java'):
        text = replace_once(text, 'public class DiscreteTimeStepManager extends AbstractTimeStepManager {',
            'public class DiscreteTimeStepManager extends AbstractTimeStepManager {\n'
            '    private String frozenActionResponse;\n'
            '    public String getFrozenActionResponse() { return frozenActionResponse; }')
        text = replace_once(text, '''        try{
            mngDbgLog(new ObjectMapper().writeValueAsString(results));
        } catch (Exception e) {
            e.printStackTrace();
        }
        stop = false;
        return results;''', '''        // Freeze every response field while the simulator remains at its barrier.
        // BasicSimulationData.wi aliases mutable controller WorkerInfo objects.
        try {
            frozenActionResponse = new ObjectMapper().writeValueAsString(results);
        } catch (Exception e) {
            throw new IllegalStateException("Cannot snapshot paused action response", e);
        }
        stop = false;
        return results;''')
    if relative.endswith('SimulationManagers/MdpApi.java'):
        text = replace_once(text, '''    @PostMapping("/action")
    public List<SimulationData> postAction(@RequestBody List<Action> a) {

        AbstractTimeStepManager dtm = (AbstractTimeStepManager) Network.get(0).getProtocol(AbstractTimeStepManager.getPid());
        List<SimulationData> lsd = dtm.sendAction(a);
        return lsd;
    }''', '''    @PostMapping(value="/action", produces="application/json")
    public synchronized String postAction(@RequestBody List<Action> a) {
        DiscreteTimeStepManager dtm = (DiscreteTimeStepManager) Network.get(0).getProtocol(AbstractTimeStepManager.getPid());
        dtm.sendAction(a);
        return dtm.getFrozenActionResponse();
    }''')
    return text


def build(root=ROOT):
    root = Path(root)
    out = root/'runtime/edge_fix'/REVISION
    if out.exists():
        receipt=out/'build_receipt.json'
        if receipt.is_file():
            previous=json.loads(receipt.read_text(encoding='utf-8'))
            if (previous.get('status')=='COMPILED' and previous.get('response_snapshot_before_unpause') is True
                    and (out/'tmc-peersim.jar').is_file()):
                return previous
        raise FileExistsError('Independent build exists; preserve it and inspect build_receipt.json')
    out.mkdir(parents=True)
    source = out/'java'
    diffs = []
    for item in sorted((root/'runtime/edge/java').rglob('*.java')):
        relative = item.relative_to(root/'runtime/edge/java')
        original = item.read_text(encoding='utf-8')
        changed = patch_source(relative.as_posix(), original)
        target = source/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(changed, encoding='utf-8')
        if original != changed:
            diffs.extend(difflib.unified_diff(original.splitlines(True), changed.splitlines(True),
                'legacy_bound/'+relative.as_posix(), 'snapshot_fix/'+relative.as_posix()))
    (out/'RESPONSE_SNAPSHOT.patch').write_text(''.join(diffs), encoding='utf-8')
    suffix = '.exe' if os.name == 'nt' else ''
    compiler = next((root/'tools/edge_runtime').glob('jdk-17*/bin/javac'+suffix), None)
    compiler = compiler or (Path(os.environ['JAVA_HOME'])/'bin'/('javac'+suffix) if os.environ.get('JAVA_HOME') else None)
    compiler = compiler or shutil.which('javac')
    if not compiler: raise FileNotFoundError('Project Java17 compiler required')
    classes = out/'classes'; classes.mkdir()
    sources = sorted(source.rglob('*.java'))
    argsfile = out/'javac-sources.txt'
    argsfile.write_text('\n'.join('"'+str(p).replace('\\','/')+'"' for p in sources), encoding='utf-8')
    command = [str(compiler), '-J-XX:ActiveProcessorCount=1', '-J-Xmx512m', '-encoding', 'UTF-8',
               '--release', '17', '-cp', str(root/'runtime/edge/dependencies/*'), '-d', str(classes), '@'+str(argsfile)]
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=240)
    (out/'compile.log').write_text(result.stdout+result.stderr, encoding='utf-8')
    receipt = dict(revision=REVISION, status='COMPILED' if result.returncode == 0 else 'BUILD_FAILED',
        source_files=len(sources), exit_code=result.returncode, command=command,
        source_base='runtime/edge/java', legacy_jar='runtime/edge/tmc-peersim.jar',
        physics_event_scheduler_changed=False, response_snapshot_before_unpause=True,
        timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(), simulation_started=False)
    if result.returncode == 0:
        jar = out/'tmc-peersim.jar'
        with zipfile.ZipFile(root/'runtime/edge/tmc-peersim.jar') as zin, zipfile.ZipFile(jar, 'w') as zout:
            for info in zin.infolist():
                if info.filename.startswith('BOOT-INF/classes/') and info.filename.endswith('.class'): continue
                zout.writestr(info, zin.read(info.filename))
            for file in classes.rglob('*.class'):
                zout.write(file, 'BOOT-INF/classes/'+file.relative_to(classes).as_posix())
        receipt['jar'] = jar.relative_to(root).as_posix()
    (out/'build_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    receipt = build()
    print(json.dumps(receipt, indent=2))
    raise SystemExit(receipt['exit_code'])
