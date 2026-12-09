from pathlib import Path
import datetime as dt
import difflib
import json
import os
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / 'vendor/upstream/peersim_environment'
OUT = ROOT / 'runtime/edge'


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Expected one source binding: ' + old[:100])
    return text.replace(old, new, 1)


def patches(relative, text):
    if relative.endswith('Nodes/Clients/AbstractClient.java'):
        text = replace_once(text, 'protected double taskArrivalRate;', 'protected double taskArrivalRate;\n    private java.util.Random pilotArrivals;')
        start = text.index('        if (!active) return;', text.index('public void nextCycle('))
        end = text.index('\n    private void sendTaskAndDecideNextEventTime', start)
        text = text[:start] + '''        if (!active) return;
        if (clientIsSelf != 1) throw new IllegalStateException("Pilot requires self-only source");
        if (pilotArrivals == null) pilotArrivals = new java.util.Random(
            Configuration.getLong("random.seed") + 1000003L * (id + 1));
        int linkableID = FastConfig.getLinkable(protocolID);
        Linkable linkable = (Linkable) node.getProtocol(linkableID);
        if (nextArrival == null) {
            nextArrival = new ArrayList<>(); amountToGenerate = new ArrayList<>();
            for (int i=0;i<linkable.degree();i++) { nextArrival.add(0L); amountToGenerate.add(0); }
        }
        // Exact Poisson count per source per simulation time unit; RNG private
        // to source, so routing/attacks cannot change the external arrival stream.
        double limit = Math.exp(-taskArrivalRate / scale), product = 1.0;
        int count = -1;
        do { count++; product *= pilotArrivals.nextDouble(); } while(product > limit);
        amountToGenerate.set(0, count);
        if(count > 0) sendTaskAndDecideNextEventTime(node, linkable, 0);
        droppedTasks += cleanUpTasks();
        taskArrivalRate = schedule.getCurrentTaskArrivalRate();
    }
''' + text[end:]
        text = replace_once(text, '            totalTasks++;', '            totalTasks++;\n            PeersimSimulator.peersim.env.Util.PilotLedger.record("generated", app.getAppID(), id);')
        text = replace_once(text, 'if (t.timeSent + t.deadline < now)', 'if (t.deadline < now)')
        text = replace_once(text, '            long endTick = CommonState.getTime();', '            long endTick = CommonState.getTime();\n            PeersimSimulator.peersim.env.Util.PilotLedger.record("delivered", ev.getTaskId(), id);')
        text = replace_once(text, '(-Math.log(CommonState.r.nextDouble()) / (taskArrivalRate /scale))', '(-Math.log(pilotArrivals.nextDouble()) / (taskArrivalRate /scale))')
    if relative.endswith('Nodes/Clients/BasicClient.java'):
        text = replace_once(text, 'public class BasicClient  extends AbstractClient {', 'public class BasicClient  extends AbstractClient {\n    private long pilotSequence = 0;')
        text = replace_once(text, 'String appID = UUID.randomUUID().toString();', 'String appID = "source-" + this.getId() + "-object-" + (pilotSequence++);')
        text = replace_once(text, 'CommonState.getTime() + CommonState.r.nextInt(minDeadline, minDeadline * 2)', 'CommonState.getTime() + minDeadline')
    if relative.endswith('Tasks/ITask.java'):
        text = replace_once(text, 'this.id = UUID.randomUUID().toString();', 'this.id = applicationID + "-task-" + vertice;')
    if relative.endswith('Transport/MaxCapacityTransport.java'):

        text = text.replace('snrCalc.getSNR_dB(srcProps, dstProps, T)', 'snrCalc.getSNR_dB(srcProps, dstProps, W)')
    if relative.endswith('edsim/Heap.java'):
        text = replace_once(text, 'add(time,event,node,pid,CommonState.r.nextInt(1 << pbits));', '''// Fixed event order: physical events first, report/control barrier last.
    long priority = node == null ? 0 : (node.getID() * 32 + Byte.toUnsignedInt(pid));
    if (node != null && event instanceof NextCycleEvent &&
        node.getProtocol(pid) instanceof PeersimSimulator.peersim.env.SimulationManagers.AbstractTimeStepManager)
        priority = (1L << pbits) - 1;
    add(time,event,node,pid,priority);''')
    if relative.endswith('env/Util/Log.java'):
        text = replace_once(text, 'private static final int on = 0;', 'private static final int on = 2; // retain errors, suppress per-event debug')
    if relative.endswith('Nodes/Workers/AbstractWorker.java'):
        text = replace_once(text, 'this.failedOnArrivalToNode+= app.applicationSize();', 'this.failedOnArrivalToNode+= app.applicationSize();\n            PeersimSimulator.peersim.env.Util.PilotLedger.record("refused", app.getAppID(), this.id);')
        text = replace_once(text, '        app.setHandlerID(this.id);', '        PeersimSimulator.peersim.env.Util.PilotLedger.record("arrival", app.getAppID(), this.id);\n        app.setHandlerID(this.id);')
        text = text.replace('                expiredTasksInNode++;', '                expiredTasksInNode++;\n                PeersimSimulator.peersim.env.Util.PilotLedger.record("expired", t.getAppID(), this.id);')
    if relative.endswith('Nodes/Workers/BasicWorker.java'):
        text = replace_once(text, '            this.failedOnArrivalToNode++;', '            this.failedOnArrivalToNode++;\n            PeersimSimulator.peersim.env.Util.PilotLedger.record("dropped", offloadedTask.getAppID(), this.id);')
    if relative.endswith(('SimulationManagers/DiscreteTimeStepManager.java', 'SimulationManagers/MdpApi.java')):
        text = text.replace('Thread.onSpinWait()', 'java.util.concurrent.locks.LockSupport.parkNanos(1000000L)')
    return text


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    previous=ROOT/'provenance/EDGE_BUILD.json'
    if previous.exists():
        stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        history=OUT/'build_history'/stamp
        history.mkdir(parents=True,exist_ok=False)
        for old in (previous,ROOT/'provenance/EDGE_SOURCE.patch',OUT/'compile.log',OUT/'tmc-peersim.jar'):
            if old.exists(): shutil.copyfile(old,history/old.name)
    source = OUT / 'java'
    source.mkdir(exist_ok=True)
    diffs = []
    for item in (UP/'src/main/java').rglob('*.java'):
        relative = item.relative_to(UP/'src/main/java')
        original = item.read_text(encoding='utf-8')
        changed = patches(relative.as_posix(), original)
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(changed, encoding='utf-8')
        if changed != original:
            diffs.extend(difflib.unified_diff(original.splitlines(True), changed.splitlines(True),
                          'upstream/'+relative.as_posix(), 'tmc/'+relative.as_posix()))
    helper = source/'PeersimSimulator/peersim/env/Util/PilotLedger.java'
    shutil.copyfile(ROOT/'src/tmc_net/edge_java/PilotLedger.java', helper)
    (ROOT/'provenance/EDGE_SOURCE.patch').write_text(''.join(diffs), encoding='utf-8')
    upstream_jar = UP/'src/peersim-gym/peersim_gym/envs/Environment/peersim-srv-0.0.1-SNAPSHOT.jar'
    libs = OUT/'dependencies'
    libs.mkdir(exist_ok=True)
    with zipfile.ZipFile(upstream_jar) as z:
        for name in z.namelist():
            if name.startswith('BOOT-INF/lib/') and name.endswith('.jar'):
                (libs/Path(name).name).write_bytes(z.read(name))
    suffix = '.exe' if os.name == 'nt' else ''
    bundled = next((ROOT/'tools/edge_runtime').glob('jdk-17*/bin/javac'+suffix), None)
    javac = bundled or (Path(os.environ['JAVA_HOME'])/'bin'/('javac'+suffix) if os.environ.get('JAVA_HOME') else None)
    javac = javac or shutil.which('javac')
    if not javac: raise FileNotFoundError('Java17 compiler required: project tools or local JAVA_HOME')
    classes = OUT/'classes'
    classes.mkdir(exist_ok=True)
    sources = sorted(source.rglob('*.java'))
    argsfile = OUT/'javac-sources.txt'
    argsfile.write_text('\n'.join('"'+str(p).replace('\\','/')+'"' for p in sources), encoding='utf-8')
    command = [str(javac), '-J-XX:ActiveProcessorCount=1', '-J-Xmx512m',
               '--release', '17', '-encoding', 'UTF-8', '-cp', str(libs/'*'), '-d', str(classes), '@'+str(argsfile)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=240)
    (OUT/'compile.log').write_text(result.stdout+result.stderr, encoding='utf-8')
    receipt = {'status': 'COMPILED' if result.returncode == 0 else 'BUILD_FAILED', 'exit_code': result.returncode,
               'command': command, 'source_files': len(sources), 'source_commit': 'aff22865faeb2ac840c225da833e28c89227ecc8',
               'dependency_source': str(upstream_jar.relative_to(ROOT)), 'compile_log':'runtime/edge/compile.log',
               'timestamp_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'simulation_started':False}
    if result.returncode == 0:
        destination = OUT/'tmc-peersim.jar'

        with zipfile.ZipFile(upstream_jar) as zin, zipfile.ZipFile(destination,'w') as zout:
            for info in zin.infolist():
                if info.filename.startswith('BOOT-INF/classes/') and info.filename.endswith('.class'):
                    continue
                zout.writestr(info, zin.read(info.filename))
            for file in classes.rglob('*.class'):
                zout.write(file, 'BOOT-INF/classes/'+file.relative_to(classes).as_posix())
        receipt['jar'] = str(destination.relative_to(ROOT))
    (ROOT/'provenance/EDGE_BUILD.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
