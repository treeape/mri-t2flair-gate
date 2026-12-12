"""Measure an explicitly supplied command with a monotonic clock; preserve raw output."""
import argparse,hashlib,json,subprocess,time
from datetime import datetime,timezone
from pathlib import Path

def measure(command,output,timeout=240,cwd=None,stdin=None):
    output=Path(output)
    if output.exists():raise ValueError('New measurement directory required')
    output.mkdir(parents=True)
    if not command:raise ValueError('No command provided')
    begin=datetime.now(timezone.utc).isoformat();start=time.perf_counter()
    code=None;timed_out=False;error=None
    try:
        result=subprocess.run(command,cwd=cwd,input=stdin,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
        code,stdout,stderr=result.returncode,result.stdout,result.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out=True;stdout=exc.stdout or b'';stderr=exc.stderr or b''
    except OSError as exc:
        stdout=b'';stderr=str(exc).encode('utf-8');error=str(exc)
    elapsed=time.perf_counter()-start
    (output/'stdout.bin').write_bytes(stdout);(output/'stderr.bin').write_bytes(stderr)
    receipt=dict(started_at=begin,finished_at=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=elapsed,clock='time.perf_counter',command=command,cwd=str(Path(cwd or '.').resolve()),
        returncode=code,timed_out=timed_out,error=error,timeout_seconds=timeout,
        stdout_sha256=hashlib.sha256(stdout).hexdigest(),stderr_sha256=hashlib.sha256(stderr).hexdigest(),
        cost=None,tokens=None,human_intervention_count=None,
        note='Command duration only; human actions, model usage and semantic quality require separate evidence.')
    (output/'measurement.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--timeout',type=float,default=240)
    p.add_argument('--cwd');p.add_argument('--stdin-file');p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args();cmd=a.command[1:] if a.command[:1]==['--'] else a.command
    r=measure(cmd,a.output,a.timeout,a.cwd,Path(a.stdin_file).read_bytes() if a.stdin_file else None)
    print(json.dumps(r,ensure_ascii=False,indent=2));raise SystemExit(0 if r['returncode']==0 else 1)
