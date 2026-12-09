#!/usr/bin/env python3
"""Instrumented controlled agent serving runner. Standard library only."""
import argparse
import asyncio
import csv
import itertools
import json
import math
import os
import re
import random
import statistics
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def api(url, path, data=None, timeout=300):
    req = Request(url + path, data=None if data is None else json.dumps(data).encode(),
                  headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


GPU_FIELDS = ['memory.used','utilization.gpu','utilization.memory','clocks.sm',
              'clocks.mem','temperature.gpu','power.draw']
GPU_KEYS = ['vram_mib','gpu_util_pct','mem_activity_pct','sm_clock_mhz',
            'mem_clock_mhz','temperature_c','power_w']

def gpu():
    def query(fields):
        try:
            line = subprocess.check_output(['nvidia-smi','-i','0',
                '--query-gpu='+','.join(fields),'--format=csv,noheader,nounits'],
                text=True,timeout=5,stderr=subprocess.DEVNULL).strip().splitlines()[0]
            def number(x):
                try: return float(x.strip())
                except ValueError: return None
            vals = [number(x) for x in line.split(',')]
            return vals if len(vals)==len(fields) else [None]*len(fields)
        except (OSError,subprocess.SubprocessError,IndexError):
            return [None]*len(fields)
    vals=query(GPU_FIELDS)
    if vals[0] is None: vals=query(GPU_FIELDS[:3])+[None]*4
    return vals

def host(pid):
    def read_kib(path,key):
        try:
            for line in Path(path).read_text().splitlines():
                if line.startswith(key+':'): return int(line.split()[1])/1024
        except (OSError,ValueError,IndexError): pass
        return None
    return {'host_available_mib':read_kib('/proc/meminfo','MemAvailable'),
            'host_total_mib':read_kib('/proc/meminfo','MemTotal'),
            'server_rss_mib':read_kib(f'/proc/{pid}/status','VmRSS') if pid else None}

def completion(a,payload,events=None):
    if not a.stream:
        return api(a.url,'/completion',payload),None
    payload={**payload,'stream':True}
    req=Request(a.url+'/completion',data=json.dumps(payload).encode(),
                headers={'Content-Type':'application/json'})
    start=time.perf_counter(); first=None; final=None; pieces=[]
    with urlopen(req,timeout=300) as r:
        for line in r:
            if not line.startswith(b'data:'): continue
            data=line[5:].strip()
            if data==b'[DONE]': break
            event=json.loads(data)
            if 'error' in event: return event,first
            if event.get('content'):
                if events is not None: events.append({'wall_s':time.time(),'mono_s':time.perf_counter(),'chunk_index':len(events)})
                if first is None: first=(time.perf_counter()-start)*1000
                pieces.append(event['content'])
            if event.get('stop'): final=event
    if final is None: raise RuntimeError('Stream ended without final completion event')
    final['content']=''.join(pieces)+final.get('content','')
    return final,first

def capture_log(path, offset, out):
    if path is None: return None
    with path.open('rb') as f:
        f.seek(offset); data=f.read()
    (out/'server.log').write_bytes(data)
    pattern=re.compile(r'cache|restore|saving|loading|memory slot|context size',re.I)
    lines=[line for line in data.decode(errors='replace').splitlines() if pattern.search(line)]
    (out/'cache_log_candidates.txt').write_text('\n'.join(lines)+'\n')
    return len(lines)

def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def pct(xs, p):
    xs = sorted(xs)
    return xs[max(0, math.ceil(p*len(xs))-1)] if xs else None


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def prepare(a):
    # Reuse genuine source code, but vary the leading token sequence across agents.
    files = sorted((a.repo/'src'/'click').glob('*.py'))
    if not files:
        raise SystemExit('Click source not found; use --repo.')
    corpus = '\n'.join(f'# {f.name}\n'+f.read_text(encoding='utf-8') for f in files)
    ids = api(a.url, '/tokenize', {'content': corpus, 'add_special': False})['tokens']
    if len(ids) < max(a.lengths + (a.long_lengths or [])):
        raise SystemExit('Source corpus is too short.')
    rng = random.Random(a.seed)
    starts = rng.sample(range(len(ids)), max(a.agents))
    prompts = []
    for i, start in enumerate(starts):
        header = api(a.url, '/tokenize', {'content': f'{i:04d}: Investigate the following Python code.\n', 'add_special': True})['tokens']
        # Circular source windows allow arbitrarily many agents without requiring new repositories.
        window = (ids+ids)[start:start+max(a.lengths + (a.long_lengths or []))]
        prompts.append((header+window)[:max(a.lengths + (a.long_lengths or []))])
    return prompts


async def run_trial(a, n, rep, prompts, out):
    slots = await asyncio.to_thread(api, a.url, '/slots')
    if len(slots) != a.slots or any(s.get('is_processing') for s in slots):
        raise RuntimeError('Expected the configured number of idle slots; stop other clients.')
    if any(s.get('n_ctx', 0) < max(a.lengths + (a.long_lengths or []))+a.predict for s in slots):
        raise RuntimeError('Per-slot context limit too small; do not confound it with shared KV pressure.')
    for s in slots:
        await asyncio.to_thread(api, a.url, f"/slots/{s['id']}?action=erase", {})
    # Identical cold starting state for each trial; model warmup is handled separately.
    log_offset = a.server_log.stat().st_size if a.server_log else 0
    metrics_before = await asyncio.to_thread(get_metrics, a.url)
    gpu_before = gpu()
    stop = threading.Event(); samples = []
    wall0 = time.time(); t0 = time.perf_counter()
    def sample():
        while not stop.is_set():
            samples.append({'t_s': time.perf_counter()-t0, 'gpu': gpu(), **host(a.server_pid)})
            stop.wait(a.sample_interval)
    monitor = threading.Thread(target=sample); monitor.start()
    queue = asyncio.Queue()
    requests = []; tasks = []; raw = []; stream_events = []
    lifecycle = []
    free_slots = {int(slot['id']) for slot in slots}
    owners = {}
    quarantined = set()
    abort_reason = None
    def record(event, i, **fields):
        lifecycle.append(dict(event=event, agent=i, t_s=time.perf_counter()-t0, **fields))

    async def worker():
        while True:
            job = await queue.get()
            if job is None:
                queue.task_done(); return
            agent, step, length, enqueued, fut = job
            assigned_slot = owners.get(agent)
            started = time.perf_counter(); result = {}; error = None; status = 'ok'; ttft = None; chunks = []
            try:
                result, ttft = await asyncio.to_thread(completion, a, {
                    'prompt': prompts[agent][:length], 'n_predict': a.predict,
                    'temperature': 0, 'seed': a.seed, 'ignore_eos': True,
                    'cache_prompt': True, 'stream': False,
                    **({'id_slot': assigned_slot} if a.slot_affinity else {})}, chunks)
                if 'error' in result: status = 'error'; error = result['error']
                elif result.get('truncated'): status = 'truncated'
                elif result.get('tokens_predicted') != a.predict: status = 'short_generation'
                elif a.slot_affinity and result.get('id_slot') != assigned_slot:
                    status = 'slot_mismatch'; error = 'Unexpected or missing response id_slot'
            except HTTPError as e:
                status = f'http_{e.code}'; error = e.read().decode(errors='replace')
            except Exception as e:
                status = 'exception'; error = str(e)
            ended = time.perf_counter(); t = result.get('timings', {})
            row = {'agent':agent, 'step':step, 'input_tokens':length, 'status':status,
                   'slot_id':result.get('id_slot'), 'assigned_slot':assigned_slot, 'prefix_reused':t.get('cache_n'),
                   'prefill_tokens':t.get('prompt_n'), 'tokens_cached':result.get('tokens_cached'),
                   'generated':result.get('tokens_predicted'), 'prefill_ms':t.get('prompt_ms'),
                   'decode_ms':t.get('predicted_ms'), 'decode_tps':t.get('predicted_per_second'),
                   'client_queue_ms':(started-enqueued)*1000, 'request_ms':(ended-started)*1000,
                   'ready_t_s':enqueued-t0, 'dispatch_t_s':started-t0, 'finish_t_s':ended-t0,
                   'stop_type':result.get('stop_type'), 'ttft_client_ms':ttft,
                   'unattributed_request_ms':(ended-started)*1000-t['prompt_ms']-t['predicted_ms'] if isinstance(t.get('prompt_ms'),(int,float)) and isinstance(t.get('predicted_ms'),(int,float)) else None}
            stream_events.extend({'agent':agent,'step':step,'slot_id':row['slot_id'],**c} for c in chunks)
            requests.append(row); raw.append({'row':row, 'response':result, 'error':error})
            fut.set_result(row); queue.task_done()

    active_now = 0
    active_peak = 0
    reserved = 0
    peak_reserved = 0
    next_agent = 0
    condition = asyncio.Condition()
    kinds = ['short']*n
    if a.long_lengths:
        kinds = ['long' if i % 2 else 'short' for i in range(n)]
        random.Random(a.seed).shuffle(kinds)
    def lengths_for(i):
        return a.long_lengths if kinds[i]=='long' else a.lengths

    async def agent(i):
        nonlocal active_now,active_peak,reserved,peak_reserved,next_agent,abort_reason
        demand=max(lengths_for(i))+a.predict
        async with condition:
            await condition.wait_for(lambda: abort_reason is not None or (
                i==next_agent and active_now<a.active_limit
                and (not a.slot_affinity or bool(free_slots))
                and (a.token_budget is None or reserved+demand<=a.token_budget)))
            if abort_reason is not None:
                now=time.perf_counter()-t0
                tasks.append(dict(agent=i,kind=kinds[i],status='admission_aborted',
                    steps_completed=0,latency_s=now,admission_wait_s=now,execution_s=0,
                    admitted_t_s=None,finish_t_s=now,tool_wait_s=0,assigned_slot=None,
                    release_status='not_admitted',release_ms=None))
                return
            if a.slot_affinity:
                slot=min(free_slots); free_slots.remove(slot); owners[i]=slot
            else:
                slot=None
            active_now+=1; reserved+=demand; next_agent+=1
            active_peak=max(active_peak,active_now); peak_reserved=max(peak_reserved,reserved)
            record('admit',i,slot=slot,demand=demand,reserved=reserved,active=active_now)
            condition.notify_all()
        start=time.perf_counter(); done=0; status='ok'; tool_wait=0
        release_status='not_requested'; release_ms=None
        try:
            for step,length in enumerate(lengths_for(i),1):
                if step>1:
                    before=time.perf_counter(); await asyncio.sleep(a.tool_delay)
                    tool_wait+=time.perf_counter()-before
                fut=asyncio.get_running_loop().create_future()
                await queue.put((i,step,length,time.perf_counter(),fut))
                row=await fut
                if row['status']!='ok': status=row['status']; break
                done+=1
        except Exception as e:
            status='exception'
            record('agent_exception',i,error=str(e))
        finally:
            # An ambiguous request failure may leave server-side work running.
            # Do not return such a slot or its reservation to the free pool.
            unsafe=a.slot_affinity and (status in ('exception','slot_mismatch') or status.startswith('http_') or status=='error')
            if a.erase_on_completion and not unsafe:
                before=time.perf_counter()
                try:
                    result=await asyncio.to_thread(api,a.url,f'/slots/{slot}?action=erase',{})
                    if result.get('id_slot') != slot or not isinstance(result.get('n_erased'),int) or result['n_erased'] < 0:
                        raise RuntimeError(f'Unexpected erase response: {result}')
                    release_status='erased'
                    record('erase',i,slot=slot,n_erased=result['n_erased'])
                except Exception as e:
                    unsafe=True; release_status='erase_failed'
                    record('erase_failed',i,slot=slot,error=str(e))
                release_ms=(time.perf_counter()-before)*1000
            async with condition:
                active_now-=1
                if unsafe:
                    quarantined.add(slot)
                    abort_reason=f'Unsafe slot release: agent {i}, slot {slot}, status {status}, cleanup {release_status}'
                    if release_status!='erase_failed': release_status='quarantined'
                    if status=='ok': status='cleanup_failed'
                    record('quarantine',i,slot=slot,reserved=reserved,reason=abort_reason)
                else:
                    reserved-=demand
                    if a.slot_affinity:
                        del owners[i]; free_slots.add(slot)
                    record('release',i,slot=slot,reserved=reserved,active=active_now,release_status=release_status)
                condition.notify_all()
            finish=time.perf_counter()
            tasks.append({'agent':i,'kind':kinds[i],'status':status,'steps_completed':done,
                          'latency_s':finish-t0,'admission_wait_s':start-t0,
                          'execution_s':finish-start,'admitted_t_s':start-t0,
                          'finish_t_s':finish-t0,'tool_wait_s':tool_wait,
                          'assigned_slot':slot,'release_status':release_status,'release_ms':release_ms})

    workers = [asyncio.create_task(worker()) for _ in range(a.inflight)]
    try:
        await asyncio.gather(*(agent(i) for i in range(n)))
        await queue.join()
    finally:
        for _ in workers: await queue.put(None)
        await asyncio.gather(*workers)
        elapsed = time.perf_counter()-t0
        stop.set(); monitor.join()
    slots_after = await asyncio.to_thread(api, a.url, '/slots')
    metrics_after = await asyncio.to_thread(get_metrics, a.url)
    gpu_after = gpu()
    completed = [t for t in tasks if t['status']=='ok']
    good = [r for r in requests if r['status']=='ok']
    hits = sum(r['prefix_reused'] or 0 for r in good)
    evaluated = sum(r['prefill_tokens'] or 0 for r in good)
    vram = [s['gpu'][0] for s in samples if s['gpu'][0] is not None]
    row = {'agents':n, 'repeat':rep, 'slots':a.slots, 'max_inflight':a.inflight,
           'configured_pool':a.pool, 'active_limit':a.active_limit, 'peak_active_agents':active_peak, 'attempted_requests':len(requests), 'successful_requests':len(good),
           'completed_agents':len(completed), 'failed_agents':n-len(completed),
           'makespan_s':elapsed, 'completed_agents_per_s':len(completed)/elapsed,
           'p95_completed_task_s':pct([t['latency_s'] for t in completed],.95),
           'p95_admission_wait_s':pct([t['admission_wait_s'] for t in tasks],.95),
           'p95_completed_execution_s':pct([t['execution_s'] for t in completed],.95),
           'p95_request_ms':pct([r['request_ms'] for r in requests],.95),
           'p95_client_queue_ms':pct([r['client_queue_ms'] for r in requests],.95),
           'mean_prefill_ms':mean([r['prefill_ms'] for r in good]),
           'mean_request_decode_tps':mean([r['decode_tps'] for r in good]),
           'generated_tokens_per_wall_s':sum(r['generated'] or 0 for r in good)/elapsed,
           'prefix_reused_tokens':hits, 'prefill_evaluated_tokens':evaluated,
           'prefix_hit_fraction':hits/(hits+evaluated) if hits+evaluated else None,
           'vram_before_mib':gpu_before[0], 'vram_after_mib':gpu_after[0],
           'vram_peak_sampled_mib':max(vram) if vram else None,
           'gpu_util_mean_pct':mean([s['gpu'][1] for s in samples]),
           'mem_activity_mean_pct':mean([s['gpu'][2] for s in samples]),
           'gpu_samples':len(samples), 'token_budget':a.token_budget, 'peak_reserved_estimate':peak_reserved,
           'host_cache_mib_label':a.host_cache_mib,
           'slot_affinity':a.slot_affinity,'erase_on_completion':a.erase_on_completion,
           'erase_count':sum(t['release_status']=='erased' for t in tasks),
           'mean_erase_ms':mean([t['release_ms'] for t in tasks if t['release_status']=='erased']),
           'quarantined_slots':len(quarantined),'admission_abort_reason':abort_reason,
           'final_reserved_estimate':reserved,
           'p50_completed_task_s':pct([t['latency_s'] for t in completed],.50),
           'p99_completed_task_s':pct([t['latency_s'] for t in completed],.99),
           'mean_decode_ms':mean([r['decode_ms'] for r in good]),
           'p50_ttft_client_ms':pct([r['ttft_client_ms'] for r in good if r['ttft_client_ms'] is not None],.50),
           'p95_ttft_client_ms':pct([r['ttft_client_ms'] for r in good if r['ttft_client_ms'] is not None],.95),
           'host_available_min_mib':min((s['host_available_mib'] for s in samples if s['host_available_mib'] is not None),default=None),
           'server_rss_peak_mib':max((s['server_rss_mib'] for s in samples if s['server_rss_mib'] is not None),default=None)}
    for j,key in enumerate(GPU_KEYS): row['mean_'+key]=mean([s['gpu'][j] for s in samples])
    out.mkdir()
    (out/'lifecycle.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in lifecycle))
    (out/'clock_anchor.json').write_text(json.dumps({'wall_s':wall0,'mono_s':t0}))
    with (out/'stream_events.jsonl').open('w') as f:
        for event in sorted(stream_events,key=lambda x:x['mono_s']): f.write(json.dumps(event)+'\n')
    row['cache_log_candidate_lines']=capture_log(a.server_log,log_offset,out)
    write_csv(out/'resources.csv',[{'t_s':s['t_s'], **dict(zip(GPU_KEYS,s['gpu'])), **{k:v for k,v in s.items() if k not in ('gpu','t_s')}} for s in samples])
    write_csv(out/'requests.csv', sorted(requests,key=lambda r:(r['agent'],r['step'])))
    write_csv(out/'tasks.csv', sorted(tasks,key=lambda r:r['agent']))
    (out/'raw.json').write_text(json.dumps({'summary':row, 'requests':raw, 'gpu_samples':samples,
        'slots_before':slots,'slots_after':slots_after,'metrics_before':metrics_before,'metrics_after':metrics_after},indent=2))
    print(f"N={n:2} cap={a.active_limit:2} rep={rep} done={len(completed)}/{n} makespan={elapsed:.2f}s throughput={row['completed_agents_per_s']:.3f} agents/s peak_VRAM={row['vram_peak_sampled_mib']} cache_hit={row['prefix_hit_fraction']}",flush=True)
    return row


def get_metrics(url):
    with urlopen(url+'/metrics',timeout=30) as r:
        return r.read().decode()


async def main(a):
    if min(a.agents)<1 or min(a.lengths)<1 or sorted(a.lengths)!=a.lengths or a.inflight<1 or a.slots<1 or a.repeats<1 or a.predict<1 or a.tool_delay<0 or a.sample_interval<=0 or a.inflight>a.slots:
        raise SystemExit('Invalid settings.')
    if min(a.active_limits)<1 or len(set(a.active_limits))!=len(a.active_limits):
        raise SystemExit('Active limits must be distinct positive integers.')
    if a.long_lengths and (min(a.long_lengths)<1 or sorted(a.long_lengths)!=a.long_lengths or len(a.long_lengths)!=len(a.lengths)): raise SystemExit('Invalid long lengths.')
    if a.token_budget is not None and not max(a.lengths+(a.long_lengths or []))+a.predict <= a.token_budget <= a.pool: raise SystemExit('Token budget must fit largest agent and not exceed pool.')
    if a.erase_on_completion and not a.slot_affinity: raise SystemExit('--erase-on-completion requires --slot-affinity.')
    if a.host_cache_mib != 0 and (a.repeats!=1 or len(a.active_limits)!=1 or len(a.agents)!=1): raise SystemExit('Host-cache runs require one trial per fresh server: restart server between trials; slot erase is not a verified host cache reset.')
    if a.server_log and not a.server_log.is_file(): raise SystemExit('Server log not found.')
    if a.out.exists(): raise SystemExit('Use a new output directory.')
    slots = api(a.url,'/slots')
    if len(slots)!=a.slots or any(s.get('is_processing') or s.get('n_ctx',0)<max(a.lengths + (a.long_lengths or []))+a.predict for s in slots):
        raise SystemExit('Server slot count/capacity mismatch or busy server.')
    prompts = prepare(a)
    overlap = max((lcp(x,y) for x,y in itertools.combinations(prompts,2)),default=0)
    a.out.mkdir(parents=True)
    (a.out/'config.json').write_text(json.dumps({**vars(a),'repo':str(a.repo),'out':str(a.out),'server_log':str(a.server_log) if a.server_log else None,
        'max_initial_pairwise_lcp_tokens':overlap,'pool_note':'user-supplied; verify actual KV cells in startup log',
        'workload':'controlled source-token trace; fixed tool delay; no generated-output feedback or correctness claim',
        'policy':('FIFO lifecycle admission; '+('explicit slot ownership' if a.slot_affinity else 'native slot selection')+'; '+('erase before release' if a.erase_on_completion else 'no completion erase')+'; same request-level FIFO workers; all tasks arrive together'),
        'metric_notes':'cache_n includes any runtime-reported reuse; host/GPU split not inferred. Unattributed time includes server queue, transport and other overhead; not exact server queue. GPU utilization is sampled, not compute saturation. Host RSS is total process RSS, not cache-only. Host cache label and pool are not independently validated. Restart for every host-cache trial; warmup may leave a small host entry.'},indent=2))
    print(f'Max cross-agent shared prefix: {overlap} tokens; verify pool={a.pool} from startup log.',flush=True)
    # Warm up model/graphs before the cold-cache trials.
    warm = api(a.url,'/completion',{'prompt':'Warmup: count from one.', 'n_predict':a.warmup_predict,
        'ignore_eos':True,'cache_prompt':True,'temperature':0,'stream':False})
    if warm.get('tokens_predicted')!=a.warmup_predict or warm.get('truncated'):
        raise SystemExit('Warmup did not complete normally.')
    rows=[]
    for rep in range(1,a.repeats+1):
        # Rotate cap order between repetitions to reduce systematic time drift.
        caps = a.active_limits[(rep-1)%len(a.active_limits):]+a.active_limits[:(rep-1)%len(a.active_limits)]
        for n in a.agents:
            for cap in caps:
                a.active_limit = cap
                rows.append(await run_trial(a,n,rep,prompts,a.out/f'n{n}_cap{cap}_r{rep}'))
                write_csv(a.out/'summary.csv',rows)
                if rows[-1]['admission_abort_reason']:
                    raise SystemExit('Unsafe slot cleanup; trial aborted. Restart server before retrying.')
                await asyncio.sleep(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',default='http://127.0.0.1:8080')
    p.add_argument('--repo',type=Path,default=Path('coding-repos/click'))
    p.add_argument('--agents',type=int,nargs='+',default=[32])
    p.add_argument('--active-limits',type=int,nargs='+',default=[4,8,12,16,24,32])
    p.add_argument('--lengths',type=int,nargs='+',default=[4096,4608,5120])
    p.add_argument('--slots',type=int,default=16)
    p.add_argument('--pool',type=int,default=65536)
    p.add_argument('--inflight',type=int,default=16)
    p.add_argument('--warmup-predict',type=int,default=8)
    p.add_argument('--predict',type=int,default=64)
    p.add_argument('--tool-delay',type=float,default=1)
    p.add_argument('--sample-interval',type=float,default=.25)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--long-lengths',type=int,nargs='+')
    p.add_argument('--token-budget',type=int,help='Optional static worst-case reservation; strict FIFO, no bypass')
    p.add_argument('--slot-affinity',action='store_true',help='Assign one exclusive slot per admitted agent')
    p.add_argument('--erase-on-completion',action='store_true',help='Erase owned KV before releasing reservation and slot')
    p.add_argument('--stream',action='store_true',help='Enable client TTFT measurement; keep identical across compared runs')
    p.add_argument('--server-log',type=Path)
    p.add_argument('--server-pid',type=int)
    p.add_argument('--host-cache-mib',type=int,default=0,help='Metadata only: actual cache configured at server startup')
    p.add_argument('--out',type=Path,required=True)
    asyncio.run(main(p.parse_args()))
