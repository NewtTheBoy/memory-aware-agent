import argparse,csv,json,re,statistics
from pathlib import Path

def log_stats(log):
    text=log.read_text(errors='replace')
    events=[{'server_log_timestamp':line.split()[0],'duration_ms':float(m.group(1))} for line in text.splitlines() if (m:=re.search(r'prompt cache update took ([\d.]+) ms',line))]
    times=[e['duration_ms'] for e in events]
    sizes=[float(v) for v in re.findall(r'cache state: \d+ prompts, ([\d.]+) MiB',text)]
    return {'cache_updates':len(times),'cache_update_mean_ms':statistics.mean(times) if times else None,'cache_update_total_s':sum(times)/1000,'host_cache_peak_logged_mib':max(sizes) if sizes else None,'host_restore_candidates':text.count('found better prompt'),'restore_failures':text.count('failed to restore state'),'idle_save_attempts':text.count('saving idle slot to prompt cache'),'host_evictions':text.count('removing oldest entry')},events

def csv_write(path,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def summarize(root):
    rows=[]
    for p in sorted(root.glob('*/rep*/status.json')):
        status=json.loads(p.read_text()); row={'config':p.parent.parent.name,'rep':p.parent.name,**status}
        summary=p.parent/'workload/summary.csv'
        if summary.exists():
            with summary.open() as f: row.update(next(csv.DictReader(f)))
            logs=list((p.parent/'workload').glob('n*_cap*_r*/server.log'))
            if logs:
                stats,times=log_stats(logs[0]); row.update(stats)
                csv_write(p.parent/'cache_updates.csv',[{'index':i,**v} for i,v in enumerate(times,1)])
        rows.append(row)
    csv_write(root/'runs.csv',rows)
    metrics=['completed_agents','makespan_s','completed_agents_per_s','prefix_hit_fraction','p50_completed_task_s','p95_completed_task_s','p95_ttft_client_ms','mean_prefill_ms','mean_decode_ms','cache_updates','cache_update_mean_ms','cache_update_total_s','host_cache_peak_logged_mib','host_restore_candidates','host_evictions','server_rss_peak_mib','vram_peak_sampled_mib','mean_gpu_util_pct']
    grouped=[]
    for name in sorted({r['config'] for r in rows}):
        allrows=[r for r in rows if r['config']==name]; good=[r for r in allrows if r['status']=='ok']; out={'config':name,'runs':len(allrows),'valid_runs':len(good),'runner_failures':len(allrows)-len(good)}
        for k in metrics:
            xs=[float(r[k]) for r in good if r.get(k) not in ('',None)]
            out[k+'_mean']=statistics.mean(xs) if xs else None
            out[k+'_std']=statistics.stdev(xs) if len(xs)>1 else None
        grouped.append(out)
    csv_write(root/'aggregate.csv',grouped)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); summarize(p.parse_args().root)
