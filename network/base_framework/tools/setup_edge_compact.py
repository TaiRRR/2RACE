from pathlib import Path
import argparse
import importlib.util
import json
import os
import shutil

ROOT=Path(__file__).resolve().parents[1]
JAR='runtime/edge_fix/PILOT_FIX_20261016_R1/tmc-peersim.jar'
REQUIRED=(
    'vendor/upstream/peersim_environment/src/main/java/PeersimSimulator/peersim/env/SimulationManagers/DiscreteTimeStepManager.java',
    'vendor/upstream/peersim_environment/src/peersim-gym/peersim_gym/envs/configs/config-basic-BASE.txt',
    'vendor/upstream/peersim_environment/src/peersim-gym/peersim_gym/envs/Environment/peersim-srv-0.0.1-SNAPSHOT.jar',
    'vendor/upstream/peersim_agents/EetherTopologies/network_2_clusters.json',
    'src/tmc_net/edge_java/PilotLedger.java')


def inspect(root=ROOT):
    root=Path(root); missing=[name for name in REQUIRED if not (root/name).is_file()]
    suffix='.exe' if os.name=='nt' else ''
    compiler=next((root/'tools/edge_runtime').glob('jdk-17*/bin/javac'+suffix),None)
    compiler=compiler or (Path(os.environ['JAVA_HOME'])/'bin'/('javac'+suffix) if os.environ.get('JAVA_HOME') else None)
    compiler=compiler or shutil.which('javac')
    if not compiler or not Path(compiler).is_file(): missing.append('project or explicit JAVA_HOME Java17 javac')
    receipt=root/'runtime/edge_fix/PILOT_FIX_20261016_R1/build_receipt.json'
    build=json.loads(receipt.read_text(encoding='utf-8')) if receipt.is_file() else {}
    compiled=(root/JAR).is_file() and build.get('status')=='COMPILED' and build.get('response_snapshot_before_unpause') is True
    return dict(status='RESOURCE_READY' if not missing and compiled else 'RESOURCE_INCOMPLETE',
        missing=missing,compiled_snapshot_jar=compiled,jar=JAR,compiler=str(compiler) if compiler else None,
        native_episodes=0,optimizer_updates=0,linux_status='NOT_RUN',RTX3090_SERVER_status='NOT_RUN')


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--build',action='store_true')
    args=parser.parse_args(); state=inspect()
    if args.build:
        if state['missing']: raise RuntimeError('Fetch locked sources and project Java17 first: '+repr(state['missing']))
        for filename in ('setup_edge_source.py','setup_edge_fix.py'):
            spec=importlib.util.spec_from_file_location(filename[:-3],ROOT/'tools'/filename)
            module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            if filename=='setup_edge_source.py':
                path=ROOT/'provenance/EDGE_BUILD.json'
                previous=json.loads(path.read_text()) if path.is_file() else {}
                if previous.get('status')!='COMPILED' or not (ROOT/'runtime/edge/tmc-peersim.jar').is_file():
                    if module.main()!=0: raise RuntimeError('Base Java compilation failed; inspect retained receipt')
            else:
                if module.build()['status']!='COMPILED': raise RuntimeError('Snapshot Java compilation failed')
        state=inspect()
    print(json.dumps(state,indent=2)); return 0 if state['status']=='RESOURCE_READY' else 2

if __name__=='__main__': raise SystemExit(main())
