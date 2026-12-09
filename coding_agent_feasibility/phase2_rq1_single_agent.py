#!/usr/bin/env python3
"""Single-sequence growing-prefix baseline; Python standard library only."""
import argparse, csv, json, statistics, subprocess, threading, time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

p = argparse.ArgumentParser()
p.add_argument('--url', default='http://127.0.0.1:8080')
p.add_argument('--repo', type=Path, default=Path('coding-repos/click'))
p.add_argument('--lengths', nargs='+', type=int, default=[1024,2048,4096,8192,12288,15360,16320,17408])
p.add_argument('--predict', type=int, default=64)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()

def api(path, data=None):
    req = Request(a.url+path, data=None if data is None else json.dumps(data).encode(), headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=300) as r:
        return json.loads(r.read())

def gpu():
    try:
        s = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,utilization.memory','--format=csv,noheader,nounits','-i','0'], text=True, timeout=5).strip().splitlines()[0]
        return [float(x.strip()) if x.strip().replace('.','',1).isdigit() else None for x in s.split(',')]
    except (OSError, subprocess.SubprocessError, IndexError):
        return [None,None,None]

def avg(samples,i):
    vals=[s['values'][i] for s in samples if s['values'][i] is not None]
    return round(statistics.mean(vals),3) if vals else None

def peak(samples,i):
    vals=[s['values'][i] for s in samples if s['values'][i] is not None]
    return max(vals) if vals else None

slots=api('/slots')
if len(slots)!=1 or slots[0].get('is_processing'):
    raise SystemExit('Expected exactly one idle server slot; stop other workloads first.')
if slots[0].get('n_ctx')!=16384:
    raise SystemExit(f'Expected slot capacity 16384, got {slots[0]}')
if a.out.exists():
    raise SystemExit('Choose a new --out directory (avoid mixing runs).')
files=sorted((a.repo/'src'/'click').glob('*.py'))
if not files:
    raise SystemExit('Click source not found; set --repo to its repository root.')
text='Analyze the following Python source code and explain its behavior.\n'+ '\n'.join(f'# {f.name}\n'+f.read_text(encoding='utf-8') for f in files)
ids=api('/tokenize',{'content':text,'add_special':True})['tokens']
if len(ids)<max(a.lengths):
    raise SystemExit('Not enough source tokens for requested lengths.')
a.out.mkdir(parents=True)
# Clear the old smoke-test state before measuring the first cold request.
api('/slots/0?action=erase',{})
rows=[]
raw=[]
for length in a.lengths:
    before=gpu(); stop=threading.Event(); samples=[]
    def sample():
        while not stop.is_set():
            t=time.monotonic(); values=gpu(); samples.append({'t_monotonic':t,'values':values}); stop.wait(.2)
    th=threading.Thread(target=sample); th.start()
    start=time.perf_counter(); result={}; status='ok'; error=None
    try:
        result=api('/completion',{'prompt':ids[:length],'n_predict':a.predict,'temperature':0,'seed':42,'ignore_eos':True,'cache_prompt':True,'id_slot':0,'stream':False})
        if 'error' in result: status='error'; error=result['error']
        elif result.get('truncated'): status='truncated'
        elif result.get('tokens_predicted')!=a.predict: status='short_generation'
    except HTTPError as e:
        status=f'http_{e.code}'; error=e.read().decode(errors='replace')
    except Exception as e:
        status='exception'; error=str(e)
    finally:
        elapsed=time.perf_counter()-start; stop.set(); th.join()
    after=gpu(); slot=api('/slots')[0]; t=result.get('timings',{}); cached=result.get('tokens_cached')
    row={'target_input':length,'status':status,'prompt_evaluated_field':result.get('tokens_evaluated'),'prefix_reused':t.get('cache_n'),'prefill_tokens':t.get('prompt_n'),'generated':result.get('tokens_predicted'),'tokens_cached':cached,'slot_tokens':slot.get('n_prompt_tokens'),'kv_used_est_mib':round(cached*36/1024,3) if isinstance(cached,int) else None,'prefill_ms':t.get('prompt_ms'),'decode_ms':t.get('predicted_ms'),'decode_tps':t.get('predicted_per_second'),'request_ms':round(elapsed*1000,3),'vram_before_mib':before[0],'vram_after_mib':after[0],'vram_peak_sampled_mib':peak(samples,0),'gpu_util_avg_pct':avg(samples,1),'mem_activity_avg_pct':avg(samples,2),'gpu_sample_count':len(samples),'stop_type':result.get('stop_type'),'truncated':result.get('truncated')}
    rows.append(row); raw.append({'row':row,'response':result,'slot':slot,'gpu_samples':samples,'error':error})
    with (a.out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(rows)
    (a.out/'raw.json').write_text(json.dumps(raw,indent=2),encoding='utf-8')
    print(f"L={length:5d} status={status:16s} cached={cached} prefill_ms={t.get('prompt_ms')} decode_tps={t.get('predicted_per_second')} VRAM={after[0]}",flush=True)
    if status=='exception': break
    time.sleep(1)
