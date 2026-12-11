"""Reproducible local-only verification with an isolated demo server."""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_OUT=ROOT/'artifacts/offline-evidence'


def resolve_output_dir(cli_output_dir=None):
    raw=cli_output_dir or os.environ.get('STUDIO_OFFLINE_EVIDENCE_DIR')
    if not raw:
        return DEFAULT_OUT
    path=Path(raw)
    return path if path.is_absolute() else (ROOT/path)


def clean_environment(out_dir):
    env={k:v for k,v in os.environ.items() if not k.startswith(('GOOGLE_','GPU_','STUDIO_','DATABASE_','DATA_','ENCRYPTION_','SESSION_','ATELIER_'))}
    env.update(
        GPU_REAL_ENABLED='0',
        GPU_STORAGE='local',
        ENVIRONMENT='offline-test',
        STUDIO_OFFLINE_EVIDENCE_DIR=str(out_dir),
    )
    return env


def run(command,env,log,*,cwd=ROOT):
    with log.open('w') as handle:
        result=subprocess.run(command,cwd=cwd,env=env,stdout=handle,stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text()[-12000:])
        raise RuntimeError(f'check failed: {command}; log={log}')
    print(f'PASS {command}; log={log}',flush=True)


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        return sock.getsockname()[1]


def browser_group(fault,checks,env,out_dir):
    port=free_port()
    base=f'http://127.0.0.1:{port}'
    env={**env,'OFFLINE_BROWSER_BASE':base,'STUDIO_OFFLINE_AUDIT_PATH':str(out_dir/('fault-network-audit.json' if fault else 'normal-network-audit.json'))}
    command=[sys.executable,'scripts/offline_server.py','--port',str(port)]
    if fault:
        command.append('--fail-first-start')
    with tempfile.TemporaryFile(mode='w+') as output:
        server=subprocess.Popen(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+25
            with httpx.Client(trust_env=False,timeout=1) as client:
                while True:
                    if server.poll() is not None:
                        output.seek(0)
                        raise RuntimeError('demo server exited: '+output.read()[-4000:])
                    try:
                        if client.get(base+'/api/health').status_code==200:
                            break
                    except httpx.HTTPError:
                        pass
                    if time.monotonic()>deadline:
                        raise RuntimeError('demo readiness timed out')
                    time.sleep(0.1)
            for script in checks:
                run([sys.executable,'scripts/'+script+'.py'],env,out_dir/(script+'.log'))
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


def main():
    parser=argparse.ArgumentParser(description='Run isolated local offline verification.')
    parser.add_argument('--output-dir',default=None,help='Directory for logs, audits, reports, and screenshots (default: artifacts/offline-evidence).')
    args=parser.parse_args()
    out_dir=resolve_output_dir(args.output_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    env=clean_environment(out_dir)
    # A failed run must never leave an older success marker or audit behind.
    for name in ('verification-run.json','network-audit.json','normal-network-audit.json','fault-network-audit.json'):
        (out_dir/name).unlink(missing_ok=True)
    run([sys.executable,'-m','ruff','check','api','packages/studio-client/src','tests'],env,out_dir/'ruff.log')
    run([sys.executable,'-m','pytest','-q'],env,out_dir/'pytest.log')
    run(['npm','--prefix','web','run','test:contract'],env,out_dir/'frontend-contract.log')
    web_dir=ROOT/'web'
    run(['node','--test',*(str(p) for p in sorted((web_dir/'tests').glob('*.test.mjs')))],env,out_dir/'frontend-unit.log',cwd=web_dir)
    run(['npm','--prefix','web','run','build'],env,out_dir/'frontend-build.log')
    browser_group(False,['offline_browser_check'],env,out_dir)
    audit_files=['network-audit.json','normal-network-audit.json']
    audits={}
    for name in audit_files:
        audit_path=out_dir/name
        if not audit_path.is_file():
            continue
        value=json.loads(audit_path.read_text())
        assert not value.get('blocked_attempts'),value
        assert all(value.get(key,0)==0 for key in ('real_runtime_create_count','real_runtime_delete_count','real_mcp_call_count','real_colab_oauth_call_count')),value
        audits[name]=value
    (out_dir/'verification-run.json').write_text(json.dumps({'passed':True,'fresh_servers':1,'audits':audits},indent=2))
    print(f'PASS: fresh-server offline verification; no real API attempts; output={out_dir}',flush=True)


if __name__=='__main__':
    main()
