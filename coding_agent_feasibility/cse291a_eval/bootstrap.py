#!/usr/bin/env python3
"""Generate calibration trace, run a mixed-burst calibration, generate dev/test suite."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from run_evaluation import alive,port_busy,stop_server,MODEL
HERE=Path(__file__).resolve().parent

def prepare(a,mode,target,rate=None):
    url=f'http://127.0.0.1:{a.port}'
    if port_busy(a.port): raise SystemExit('Stop existing llama-server before bootstrap')
    log=a.out/f'tokenizer_{mode}.log'; proc=None
    cmd=[str(a.server.resolve()),'-hf',MODEL,'-ngl','99','-c','32768','-np','16','--kv-unified','--kv-unified-per-slot','12288','--cache-ram','0','--no-cache-idle-slots','--host','127.0.0.1','--port',str(a.port)]
    try:
        with log.open('w') as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT); start=time.monotonic()
            while not alive(url):
                if proc.poll() is not None or time.monotonic()-start>180: raise RuntimeError(f'Tokenizer server failed: {log}')
                time.sleep(.5)
            if proc.poll() is not None: raise RuntimeError('Tokenizer server exited')
            args=[sys.executable,str(HERE/'workload_generator.py'),'--mode',mode,'--out',str(target),'--repo',str(a.repo),'--url',url,'--dev-agents',str(a.dev_agents),'--test-agents',str(a.test_agents)]
            if rate is not None:args+=['--rate-scale',str(rate)]
            subprocess.run(args,check=True,timeout=300)
    finally:stop_server(proc)

def main(a):
    if a.out.exists():raise SystemExit('Use a new output root')
    if not a.server.is_file():raise SystemExit('Run from project root; llama-server binary not found')
    a.out.mkdir(parents=True)
    prepare(a,'calibration',a.out/'pilot_traces')
    subprocess.run([sys.executable,str(HERE/'run_evaluation.py'),'--stage','calibration','--traces',str(a.out/'pilot_traces'),'--out',str(a.out/'calibration'),'--server',str(a.server),'--port',str(a.port)],check=True)
    rate=json.loads((a.out/'calibration/rate_scale.json').read_text())['rate_scale']
    prepare(a,'suite',a.out/'traces',rate)
    print('BOOTSTRAP COMPLETE:',a.out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--server',type=Path,default=Path('llama.cpp/build/bin/llama-server'));p.add_argument('--repo',type=Path,default=Path('coding-repos/click'));p.add_argument('--port',type=int,default=8080);p.add_argument('--dev-agents',type=int,default=12);p.add_argument('--test-agents',type=int,default=12);main(p.parse_args())
