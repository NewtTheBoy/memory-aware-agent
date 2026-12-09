#!/usr/bin/env python3
"""Aggregate runs and report type-level fairness, preserving incomplete runs."""
import argparse,csv,collections,statistics,math,json
from pathlib import Path

def rows(p):
    if not p.is_file(): return []
    with p.open() as f:return list(csv.DictReader(f))
def write(p,data):
    if data:
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
def avg(xs):return statistics.mean(xs) if xs else None
def pct(xs,p):return sorted(xs)[max(0,math.ceil(p*len(xs))-1)] if xs else None

def main(a):
    allruns=rows(a.results/'runs.csv'); grouped=collections.defaultdict(list); types=[]; agg=[]; context=collections.defaultdict(list); refs=collections.defaultdict(list)
    if a.isolated:
        for r in rows(a.isolated/'runs.csv'):
            if r['status']!='ok':continue
            d=Path(r['path'])/'workload'; tr=json.loads((d/'trace.json').read_text())
            for t in rows(d/'tasks.csv'):
                if t['status']=='completed':
                    z=tr[int(t['agent'])];refs[(z['kind'],z['predict'],z['tool_delay'])].append(float(t['latency_s']))
    for r in allruns:
        grouped[(r['trace'],r['config'])].append(r)
        d=Path(r['path'])/'workload'; trpath=d/'trace.json'
        if not trpath.is_file():continue
        tr=json.loads(trpath.read_text()); tasks=rows(d/'tasks.csv'); by=collections.defaultdict(list)
        for z in tr:
            t=next((t for t in tasks if int(t['agent'])==z['agent']),{})
            by[(z['kind'],z['predict'],z['tool_delay'])].append(t)
            context[(r['trace'],r['config'],z['kind'])].append((t,z))
        for key,ts in by.items():
            done=[t for t in ts if t.get('status')=='completed']; jct=[float(t['latency_s']) for t in done]; ref=avg(refs[key]); types.append(dict(trace=r['trace'],config=r['config'],rep=r['rep'],kind=key[0],predict=key[1],tool_delay=key[2],agents=len(ts),completed=len(done),completion_rate=len(done)/len(ts),p50_jct_s=pct(jct,.5),p95_jct_s=pct(jct,.95),p95_admission_wait_s=pct([float(t['admission_wait_s']) for t in done if t['admission_wait_s']],.95),suspensions=sum(int(t.get('suspensions') or 0) for t in ts),isolated_reference_s=ref,mean_normalized_slowdown=avg([v/ref for v in jct]) if ref else None))
    for (trace,config),rr in grouped.items():
        valid=[r for r in rr if r.get('completed_agents') not in ('',None)]; full=[r for r in valid if r['status']=='ok' and r['completed_agents']==r['agents'] and r['successful_output_tokens']==r['expected_output_tokens'] and r['output_length_mismatches']=='0']; rec=dict(trace=trace,config=config,runs=len(rr),runs_with_summary=len(valid),fully_completed_runs=len(full),missing_or_failed_runs=len(rr)-len(full))
        for k in ('completed_agents_per_s','makespan_s','p95_completed_task_s','p50_completed_task_s','vram_peak_sampled_mib','server_rss_peak_mib','suspensions','successful_output_tokens'):
            vals=[float(r[k]) for r in valid if r.get(k) not in ('',None)];rec[k+'_mean']=avg(vals);rec[k+'_sd']=statistics.stdev(vals) if len(vals)>1 else None
        rec['completed_agents_total']=sum(int(r['completed_agents']) for r in valid);rec['expected_agents_in_reported_runs']=sum(int(r['agents']) for r in valid);agg.append(rec)
    context_rows=[]
    for (trace,config,kind), entries in context.items():
        done=[(t,z) for t,z in entries if t.get('status')=='completed']; jct=[float(t['latency_s']) for t,z in done]
        slow=[]
        for t,z in done:
            ref=avg(refs[(z['kind'],z['predict'],z['tool_delay'])])
            if ref: slow.append(float(t['latency_s'])/ref)
        context_rows.append(dict(trace=trace,config=config,kind=kind,agents=len(entries),completed=len(done),completion_rate=len(done)/len(entries),p50_jct_s=pct(jct,.5),p95_jct_s=pct(jct,.95),p95_admission_wait_s=pct([float(t['admission_wait_s']) for t,z in done if t.get('admission_wait_s') not in ('',None)],.95),suspensions=sum(int(t.get('suspensions') or 0) for t,z in entries),mean_normalized_slowdown=avg(slow),slowdown_samples=len(slow)))
    write(a.results/'fairness_context.csv',context_rows)
    write(a.results/'aggregate.csv',agg);write(a.results/'fairness.csv',types)
    print(f'Wrote aggregate.csv ({len(agg)} rows) and fairness.csv ({len(types)} rows). JCT is completed-only; always read completion rate. Slowdown uses class-level isolated reference, not identical individual prompts.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--isolated',type=Path);main(p.parse_args())
