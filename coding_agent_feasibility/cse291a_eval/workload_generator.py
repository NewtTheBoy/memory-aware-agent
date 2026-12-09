#!/usr/bin/env python3
"""Generate immutable, tokenized controlled agent traces using local llama.cpp tokenizer."""
import argparse, hashlib, json, random, math, sys
from pathlib import Path
from phase2_eval_scheduler import api

LENGTHS={'short':[2048,2560,3072], 'medium':[4096,4608,5120], 'long':[8192,9216,10240]}
MODEL='Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M'

def write_trace(out, name, split, seed, pairs, rate, delay, corpus, url, source_hash, warm_headers=None):
    rng=random.Random(seed); pairs=list(pairs); rng.shuffle(pairs)
    arrivals=[0.0]; ar=random.Random(seed+2)
    for _ in pairs[1:]: arrivals.append(arrivals[-1]+ar.expovariate(rate) if rate else 0.0)
    starts=rng.sample(range(len(corpus)),len(pairs)); doubled=corpus+corpus
    rows=[]
    for i,((kind,predict),start,arrival) in enumerate(zip(pairs,starts,arrivals)):
        # Distinct headers across agents, stable across policies. Token IDs are saved, not regenerated.
        header=warm_headers[i] if warm_headers is not None else api(url,'/tokenize',{'content':f'{i:04d}: Investigate the following Python code.\n','add_special':True})['tokens']
        ls=LENGTHS[kind]; toks=(header+doubled[start:start+max(ls)])[:max(ls)]
        assert len(toks)==max(ls)
        rows.append(dict(agent=i,kind=kind,arrival_s=arrival,lengths=ls,predict=predict,tool_delay=delay,tokens=toks))
    data=dict(schema=1,name=name,split=split,seed=seed,arrival_rate=rate,tool_delay=delay,model=MODEL,source_sha256=source_hash,workload='controlled nested source-token prefixes; no generated-output feedback; tool waits simulated; first arrival anchored at zero',agents=rows)
    path=out/f'{name}.json'; path.write_text(json.dumps(data,separators=(',',':'))+'\n')
    print(f'{name}: n={len(rows)}, rate={rate:.4f}, arrival_span={arrivals[-1]:.2f}s, output={sum(r["predict"]*len(r["lengths"]) for r in rows)}, sha256={hashlib.sha256(path.read_bytes()).hexdigest()[:12]}')
    return path

def balanced(n):
    return [(k,p) for k in LENGTHS for p in (64,512)]*(n//6)+[(k,p) for k in LENGTHS for p in (64,512)][:n%6]

def long_heavy(n):
    pattern=[('short',64),('medium',64),('long',64),('long',512),('long',64),('long',512)]
    return (pattern*(n//6+1))[:n]

def generate(a):
    if a.out.exists(): raise SystemExit('Use a new output directory')
    files=sorted((a.repo/'src'/'click').glob('*.py'))
    if not files: raise SystemExit('Click source missing; use --repo')
    text='\n'.join(f'# {f.name}\n'+f.read_text(encoding='utf-8') for f in files)
    source_hash=hashlib.sha256(text.encode()).hexdigest()
    corpus=api(a.url,'/tokenize',{'content':text,'add_special':False})['tokens']
    if len(corpus)<10240: raise SystemExit('Corpus too short')
    headers=[api(a.url,'/tokenize',{'content':f'{i:04d}: Investigate the following Python code.\n','add_special':True})['tokens'] for i in range(max(a.dev_agents,a.test_agents,8))]
    a.out.mkdir(parents=True)
    emit=lambda name,split,seed,pairs,rate,delay:write_trace(a.out,name,split,seed,pairs,rate,delay,corpus,a.url,source_hash,headers)
    if a.mode=='calibration':
        # Small mixed burst, only development data. Rate scale is measured throughput.
        emit('calibration','calibration',1001,balanced(6),0,1)
        emit('smoke','smoke',1002,[('short',64),('short',512),('medium',64),('long',64)],0.5,1)
        LENGTHS['growth']=[3712,6144,7168]
        try: emit('growth','smoke',1003,[('growth',64)]*8,0,1)
        finally: del LENGTHS['growth']
    else:
        if a.rate_scale is None or not math.isfinite(a.rate_scale) or a.rate_scale<=0: raise SystemExit('--rate-scale must be positive measured calibration throughput')
        low,mid,high=(a.rate_scale*x for x in (.25,.8,1.5))
        n,m=a.dev_agents,a.test_agents
        emit('dev1_short','dev',2101,[('short',64)]*n,mid,1)
        emit('dev2_balanced','dev',2102,balanced(n),high,1)
        emit('dev3_longheavy','dev',2103,long_heavy(n),high,1)
        emit('test1_light','test',3101,[('short',64)]*m,low,1)
        emit('test2_balanced','test',3102,balanced(m),mid,1)
        # Same tasks/token IDs and output lengths for T2/T3: only arrival rate changes.
        emit('test3_high','test',3102,balanced(m),high,1)
        emit('test4_longheavy','test',3104,long_heavy(m),high,1)
        # Same tasks and arrivals as T3, only tool delay changes.
        emit('test5_toolwait','test',3102,balanced(m),high,10)
        # Cross-factor output test: short contexts, half long responses.
        emit('test6_responses','test',3106,[('short',64),('short',512)]*(m//2)+([('short',64)] if m%2 else []),high,1)
        # Per-profile isolated references for normalized slowdown (class-level estimate).
        if not a.skip_isolated:
            for delay in (1,10):
                for k in LENGTHS:
                    for pred in (64,512):
                        emit(f'iso_{k}_{pred}_d{delay}','isolated',4100+delay*10+list(LENGTHS).index(k)*2+(pred==512),[(k,pred)],0,delay)
        (a.out/'suite.json').write_text(json.dumps(dict(rate_scale=a.rate_scale,low=low,medium=mid,high=high,dev_agents=n,test_agents=m,source_sha256=source_hash,notes='Rate bands based on mixed-burst calibration, not per-workload saturation estimates. T2/T3/T5 matched content by design.'),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mode',choices=['calibration','suite'],required=True); p.add_argument('--url',default='http://127.0.0.1:8080'); p.add_argument('--repo',type=Path,default=Path('coding-repos/click')); p.add_argument('--out',type=Path,required=True); p.add_argument('--rate-scale',type=float); p.add_argument('--dev-agents',type=int,default=12); p.add_argument('--test-agents',type=int,default=12); p.add_argument('--skip-isolated',action='store_true'); a=p.parse_args()
    if min(a.dev_agents,a.test_agents)<6: p.error('At least six agents per mixed trace')
    generate(a)
