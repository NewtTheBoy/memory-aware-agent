#!/usr/bin/env python3
"""Agent-level FIFO admission control experiment. Standard library only."""
import argparse
import asyncio
import csv
import itertools
import json
import math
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


def gpu():
    try:
        s = subprocess.check_output(['nvidia-smi', '-i', '0',
             '--query-gpu=memory.used,utilization.gpu,utilization.memory',
             '--format=csv,noheader,nounits'], text=True, timeout=5).strip().splitlines()[0]
        return [float(x.strip()) if x.strip().replace('.', '', 1).isdigit() else None for x in s.split(',')]
    except (OSError, subprocess.SubprocessError, IndexError):
        return [None]*3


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
    if len(ids) < max(a.lengths):
        raise SystemExit('Source corpus is too short.')
    rng = random.Random(a.seed)
    starts = rng.sample(range(len(ids)), max(a.agents))
    prompts = []
    for i, start in enumerate(starts):
        header = api(a.url, '/tokenize', {'content': f'{i:04d}: Investigate the following Python code.\n', 'add_special': True})['tokens']
        # Circular source windows allow arbitrarily many agents without requiring new repositories.
        window = (ids+ids)[start:start+max(a.lengths)]
        prompts.append((header+window)[:max(a.lengths)])
    return prompts


async def run_trial(a, n, rep, prompts, out):
    slots = await asyncio.to_thread(api, a.url, '/slots')
    if len(slots) != a.slots or any(s.get('is_processing') for s in slots):
        raise RuntimeError('Expected the configured number of idle slots; stop other clients.')
    if any(s.get('n_ctx', 0) < max(a.lengths)+a.predict for s in slots):
        raise RuntimeError('Per-slot context limit too small; do not confound it with shared KV pressure.')
    for s in slots:
        await asyncio.to_thread(api, a.url, f"/slots/{s['id']}?action=erase", {})
    # Identical cold starting state for each trial; model warmup is handled separately.
    metrics_before = await asyncio.to_thread(get_metrics, a.url)
    gpu_before = gpu()
    stop = threading.Event(); samples = []
    t0 = time.perf_counter()
    def sample():
        while not stop.is_set():
            samples.append({'t_s': time.perf_counter()-t0, 'gpu': gpu()})
            stop.wait(a.sample_interval)
    monitor = threading.Thread(target=sample); monitor.start()
    queue = asyncio.Queue()
    requests = []; tasks = []; raw = []

    async def worker():
        while True:
            job = await queue.get()
            if job is None:
                queue.task_done(); return
            agent, step, length, enqueued, fut = job
            started = time.perf_counter(); result = {}; error = None; status = 'ok'
            try:
                result = await asyncio.to_thread(api, a.url, '/completion', {
                    'prompt': prompts[agent][:length], 'n_predict': a.predict,
                    'temperature': 0, 'seed': a.seed, 'ignore_eos': True,
                    'cache_prompt': True, 'stream': False})
                if 'error' in result: status = 'error'; error = result['error']
                elif result.get('truncated'): status = 'truncated'
                elif result.get('tokens_predicted') != a.predict: status = 'short_generation'
            except HTTPError as e:
                status = f'http_{e.code}'; error = e.read().decode(errors='replace')
            except Exception as e:
                status = 'exception'; error = str(e)
            ended = time.perf_counter(); t = result.get('timings', {})
            row = {'agent':agent, 'step':step, 'input_tokens':length, 'status':status,
                   'slot_id':result.get('id_slot'), 'prefix_reused':t.get('cache_n'),
                   'prefill_tokens':t.get('prompt_n'), 'tokens_cached':result.get('tokens_cached'),
                   'generated':result.get('tokens_predicted'), 'prefill_ms':t.get('prompt_ms'),
                   'decode_ms':t.get('predicted_ms'), 'decode_tps':t.get('predicted_per_second'),
                   'client_queue_ms':(started-enqueued)*1000, 'request_ms':(ended-started)*1000,
                   'ready_t_s':enqueued-t0, 'dispatch_t_s':started-t0, 'finish_t_s':ended-t0,
                   'stop_type':result.get('stop_type')}
            requests.append(row); raw.append({'row':row, 'response':result, 'error':error})
            fut.set_result(row); queue.task_done()

    admission = asyncio.Semaphore(a.active_limit)
    active_now = 0
    active_peak = 0

    async def agent(i):
        nonlocal active_now, active_peak
        # All tasks arrive at t0; hold the permit across inference AND tool waits.
        async with admission:
            active_now += 1
            active_peak = max(active_peak, active_now)
            try:
                await execute_agent(i)
            finally:
                active_now -= 1

    async def execute_agent(i):
        start = time.perf_counter(); done = 0; status = 'ok' 
        for step, length in enumerate(a.lengths, 1):
            if step > 1:
                await asyncio.sleep(a.tool_delay)
            fut = asyncio.get_running_loop().create_future()
            await queue.put((i, step, length, time.perf_counter(), fut))
            row = await fut
            if row['status'] != 'ok':
                status = row['status']; break
            done += 1
        finish = time.perf_counter()
        tasks.append({'agent':i, 'status':status, 'steps_completed':done,
                      'latency_s':finish-t0, 'admission_wait_s':start-t0,
                      'execution_s':finish-start, 'admitted_t_s':start-t0,
                      'finish_t_s':finish-t0})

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
           'gpu_samples':len(samples)}
    out.mkdir()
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
    if a.out.exists(): raise SystemExit('Use a new output directory.')
    slots = api(a.url,'/slots')
    if len(slots)!=a.slots or any(s.get('is_processing') or s.get('n_ctx',0)<max(a.lengths)+a.predict for s in slots):
        raise SystemExit('Server slot count/capacity mismatch or busy server.')
    prompts = prepare(a)
    overlap = max((lcp(x,y) for x,y in itertools.combinations(prompts,2)),default=0)
    a.out.mkdir(parents=True)
    (a.out/'config.json').write_text(json.dumps({**vars(a),'repo':str(a.repo),'out':str(a.out),
        'max_initial_pairwise_lcp_tokens':overlap,'pool_note':'user-supplied; verify actual KV cells in startup log',
        'workload':'controlled source-token trace; fixed tool delay; no generated-output feedback or correctness claim',
        'policy':'FIFO lifecycle admission; no slot pinning; same request-level FIFO workers; all tasks arrive together'},indent=2))
    print(f'Max cross-agent shared prefix: {overlap} tokens; verify pool={a.pool} from startup log.',flush=True)
    # Warm up model/graphs before the cold-cache trials.
    warm = api(a.url,'/completion',{'prompt':prompts[0][:min(512,a.lengths[0])], 'n_predict':a.predict,
        'ignore_eos':True,'cache_prompt':True,'temperature':0,'stream':False})
    if warm.get('tokens_predicted')!=a.predict or warm.get('truncated'):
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
    p.add_argument('--predict',type=int,default=64)
    p.add_argument('--tool-delay',type=float,default=1)
    p.add_argument('--sample-interval',type=float,default=.25)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',type=Path,required=True)
    asyncio.run(main(p.parse_args()))
