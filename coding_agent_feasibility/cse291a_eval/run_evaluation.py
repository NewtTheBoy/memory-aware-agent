#!/usr/bin/env python3
"""Fresh-server evaluation harness; execute from project root. Standard library only."""
import argparse, csv, json, socket, statistics, subprocess, sys, time
from pathlib import Path
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
MODEL='Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M'

def readrow(path):
    with path.open() as f: return next(csv.DictReader(f))

def stop_server(proc):
    if proc is None: return
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def port_busy(port):
    with socket.socket() as sock:
        sock.settimeout(.5)
        return sock.connect_ex(('127.0.0.1',port))==0

def alive(url):
    try:
        with urlopen(url+'/health',timeout=1) as f: return f.status==200
    except Exception: return False

def run_one(a, trace, label, policy, cap, cache, rep):
    d=a.out/trace.stem/label/f'rep{rep}'; d.mkdir(parents=True); state=d/'states'; state.mkdir(); status=dict(trace=trace.stem,config=label,policy=policy,cap=cap,host_cache_mib=cache,rep=rep,status='starting')
    def save_status(): (d/'status.json').write_text(json.dumps(status,indent=2))
    proc=None; url=f'http://127.0.0.1:{a.port}'; save_status()
    try:
        if port_busy(a.port): raise RuntimeError('Port already in use; stop existing server before starting')
        cmd=[str(a.server.resolve()),'-hf',MODEL,'-ngl','99','-c',str(a.pool),'-np',str(a.slots),'--kv-unified','--kv-unified-per-slot',str(a.per_slot),'--cache-type-k','f16','--cache-type-v','f16','--cache-ram',str(cache),'--cache-prompt','--no-context-shift','--slot-save-path',str(state.resolve())+'/','--metrics','--slots','--verbose','--host','127.0.0.1','--port',str(a.port)]
        # Native host-cache baseline keeps default idle-saving policy; other policies disable it explicitly.
        if cache==0: cmd+=['--no-cache-idle-slots']
        status['server_cmd']=cmd; save_status(); start=time.monotonic()
        with (d/'server.log').open('w') as log:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            while not alive(url):
                if proc.poll() is not None: raise RuntimeError(f'Server exited {proc.returncode}')
                if time.monotonic()-start>180: raise RuntimeError('Server startup timeout')
                time.sleep(.5)
            if proc.poll() is not None: raise RuntimeError('Server exited during startup')
            status['startup_s']=time.monotonic()-start
            client=[sys.executable,str(HERE/'phase2_eval_scheduler.py'),'--trace',str(trace.resolve()),'--url',url,'--pool',str(a.pool),'--budget',str(a.budget),'--per-slot',str(a.per_slot),'--slots',str(a.slots),'--active-limit',str(cap),'--inflight',str(a.slots),'--policy',policy,'--host-cache-mib',str(cache),'--state-dir',str(state.resolve()),'--server-log',str((d/'server.log').resolve()),'--server-pid',str(proc.pid),'--out',str((d/'workload').resolve()),'--stream','--sample-interval',str(a.sample_interval)]
            if policy=='static-bound': client+=['--static-bound',str(a.per_slot)]
            status['client_cmd']=client; status['status']='running'; save_status()
            with (d/'client.log').open('w') as log2:
                cp=subprocess.run(client,stdout=log2,stderr=subprocess.STDOUT,timeout=a.timeout)
            status['returncode']=cp.returncode
            status['status']='ok' if cp.returncode==0 and (d/'workload/summary.csv').is_file() else 'client_failed'
    except Exception as exc: status['status']='error'; status['error']=repr(exc)
    finally:
        stop_server(proc); save_status(); time.sleep(a.cooldown)
    row={**{k:v for k,v in status.items() if k not in ('server_cmd','client_cmd')},'path':str(d)}
    if (d/'workload/summary.csv').is_file(): row.update(readrow(d/'workload/summary.csv'))
    print(f'{trace.stem} {label} rep{rep}: {status["status"]}, completed={row.get("completed_agents","?")}/{row.get("agents","?")}, throughput={row.get("completed_agents_per_s","?")}',flush=True)
    return row

def write_rows(path, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def good(row):
    try: return row['status']=='ok' and int(row['completed_agents'])==int(row['agents']) and int(row['successful_output_tokens'])==int(row['expected_output_tokens']) and int(row['output_length_mismatches'])==0
    except (KeyError,ValueError): return False

def tune(rows,caps,dev_names,repeats):
    scores=[]
    for cap in caps:
        # Strong fixed baseline: same pinned+erase mechanism as dynamic, no token-budget control/suspension.
        rr=[r for r in rows if r['config']==f'fixed_cap{cap}']; valid=len(rr)==len(dev_names)*repeats and all(good(r) for r in rr)
        scores.append(dict(cap=cap,eligible=valid,complete_runs=sum(good(r) for r in rr),total_runs=len(rr),throughput=sum(int(r['completed_agents']) for r in rr)/sum(float(r['makespan_s']) for r in rr) if valid else None))
    valid=[s for s in scores if s['eligible']]
    best=max(valid,key=lambda x:(x['throughput'],-x['cap']))['cap'] if valid else None
    return dict(best_fixed_cap=best,criterion='All dev runs must complete and generate exact expected output; maximize sum(completed agents)/sum(makespan); ties choose smaller cap. No test data used.',scores=scores,dev_traces=dev_names,repeats=repeats)

def main(a):
    if a.out.exists(): raise SystemExit('Use a new --out directory')
    if not a.server.is_file(): raise SystemExit('llama-server binary not found; run from project root')
    if not 0<a.budget<=a.pool or a.per_slot>a.budget or min(a.caps)<1 or max(a.caps)>a.slots: raise SystemExit('Invalid capacity settings')
    if a.stage=='test':
        if a.tuning is None: raise SystemExit('--tuning is required for test')
        tuning=json.loads(a.tuning.read_text()); cap=tuning['best_fixed_cap']
        if cap is None: raise SystemExit('No eligible fixed cap from dev; inspect tuning results')
        if tuning.get('runtime')!=dict(pool=a.pool,budget=a.budget,per_slot=a.per_slot,slots=a.slots): raise SystemExit('Dev/test runtime settings differ')
    patterns={'calibration':'calibration.json','smoke':'smoke.json','growth':'growth.json','dev':'dev*.json','test':'test*.json','isolated':'iso*.json'}
    traces=sorted(a.traces.glob(patterns[a.stage]));
    if not traces: raise SystemExit('No traces found')
    if a.only:
        traces=[t for t in traces if t.stem in a.only]
        if not traces: raise SystemExit('--only matched no traces')
    if a.stage=='dev' and a.only: raise SystemExit('Do not tune on a partial dev suite')
    if a.stage=='calibration': configs=[('calibration','fixed',min(3,a.slots),0)]
    elif a.stage=='smoke': configs=[('fixed_cap2','fixed',2,0),('dynamic','dynamic',a.slots,0),('request_fifo','native-fifo',a.slots,0),('native_host_cache','native-fifo',a.slots,8192)]
    elif a.stage=='growth': configs=[('dynamic','dynamic',a.slots,0)]
    elif a.stage=='dev': configs=[(f'fixed_cap{c}','fixed',c,0) for c in a.caps]+[('dynamic','dynamic',a.slots,0)]
    elif a.stage=='isolated': configs=[('isolated','fixed',1,0)]
    else:
        configs=[('request_fifo','native-fifo',a.slots,0),('best_fixed','fixed',cap,0),('native_host_cache','native-fifo',a.slots,8192),('dynamic','dynamic',a.slots,0)]
        if a.include_oracle: configs.append(('static_oracle','static-oracle',a.slots,0))
        if a.include_static: configs.append(('static_bound','static-bound',a.slots,0))
        if a.include_native_fixed: configs.append(('native_fixed_at_tuned_cap','native-fixed',cap,0))
    a.out.mkdir(parents=True); rows=[]
    for rep in range(1,a.repeats+1):
        for j,trace in enumerate(traces):
            # Rotate within trace so configurations are close in time.
            shift=(rep-1+j)%len(configs); order=configs[shift:]+configs[:shift]
            for label,policy,cap,cache in order:
                rows.append(run_one(a,trace,label,policy,cap,cache,rep)); write_rows(a.out/'runs.csv',rows)
                # A failed trial stays in results; fresh server for next trial.
    if a.stage=='dev':
        result=tune(rows,a.caps,[t.stem for t in traces],a.repeats); result['runtime']=dict(pool=a.pool,budget=a.budget,per_slot=a.per_slot,slots=a.slots); (a.out/'tuning.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
    if a.stage=='smoke':
        if not all(good(r) for r in rows): raise SystemExit('Smoke validation failed; inspect runs.csv and logs')
        print('Smoke validation passed.')
    if a.stage=='growth':
        if not all(good(r) and int(r['suspensions'])>0 and r['suspensions']==r['resumes'] and int(r['final_reserved_estimate'])==0 and int(r['final_free_slots'])==a.slots and int(r['quarantined_slots'])==0 and int(r['final_checkpoints'])==0 for r in rows): raise SystemExit('Growth validation failed; inspect lifecycle and summary')
        print('Growth validation passed.')
    if a.stage=='calibration':
        if not all(good(r) for r in rows): raise SystemExit('Calibration failed; inspect runs.csv')
        rate=statistics.mean(float(r['completed_agents_per_s']) for r in rows); (a.out/'rate_scale.json').write_text(json.dumps({'rate_scale':rate},indent=2)); print('Measured rate scale:',rate)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=['calibration','smoke','growth','dev','test','isolated'],required=True); p.add_argument('--traces',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--server',type=Path,default=Path('llama.cpp/build/bin/llama-server')); p.add_argument('--pool',type=int,default=32768); p.add_argument('--budget',type=int,default=30720); p.add_argument('--per-slot',type=int,default=12288); p.add_argument('--slots',type=int,default=16); p.add_argument('--port',type=int,default=8080); p.add_argument('--caps',type=int,nargs='+',default=[2,3,4,6,8,12]); p.add_argument('--repeats',type=int,default=1); p.add_argument('--timeout',type=float,default=1800); p.add_argument('--cooldown',type=float,default=5); p.add_argument('--sample-interval',type=float,default=.25); p.add_argument('--tuning',type=Path); p.add_argument('--only',nargs='+'); p.add_argument('--include-oracle',action='store_true'); p.add_argument('--include-static',action='store_true'); p.add_argument('--include-native-fixed',action='store_true'); a=p.parse_args()
    if a.repeats<1 or a.timeout<=0 or a.cooldown<0: p.error('Invalid run settings')
    main(a)
