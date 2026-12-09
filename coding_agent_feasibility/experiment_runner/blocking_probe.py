"""Independent streaming probe. Client arrival gaps are evidence, not GPU stall proof."""
import argparse,csv,json,re,threading,time,statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from server import Server,command
from summarize import csv_write
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from phase2_rq1_instrumented import api,completion

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--out',type=Path,required=True); p.add_argument('--host-cache',type=int,default=8192); p.add_argument('--churn',type=int,default=12); p.add_argument('--port',type=int,default=8080); a=p.parse_args()
    root=a.root.resolve(); out=a.out.resolve(); out.mkdir(parents=True); save=out/'slot-cache'; save.mkdir(); log=out/'server.log'; spec={'pool':98304,'slots':2,'per_slot':8192,'port':a.port}; cmd=command(root,spec,a.host_cache,save)
    # Keep probe on slot 0 and force churn on slot 1, disable proactive idle saving to isolate replacement path.
    if '--cache-idle-slots' in cmd: cmd[cmd.index('--cache-idle-slots')]='--no-cache-idle-slots'
    client=SimpleNamespace(url=f'http://127.0.0.1:{a.port}',stream=True)
    chunks=[]; updates=[]; churn=[]; stop=threading.Event()
    (out/'config.json').write_text(json.dumps({'command':cmd,'probe_tokens':2000,'churn_requests':a.churn,'notes':'2 slots, explicit slot IDs, no proactive idle saving; update windows approximate via local log observation time'},indent=2))
    with Server(cmd,log,a.port,root) as srv:
        texts=[f'{i}: '+('def sample(x): return x + 1\n' if i==0 else 'class Example: pass\n')*1000 for i in range(2)]
        prompts=[api(client.url,'/tokenize',{'content':t,'add_special':True})['tokens'][:4608] for t in texts]
        if min(map(len,prompts))<4096: raise RuntimeError('Churn prompts too short')
        def payload(prompt,slot,n): return {'prompt':prompt,'id_slot':slot,'n_predict':n,'ignore_eos':True,'temperature':0,'seed':42,'cache_prompt':True}
        def verify(r,slot,n):
            if r.get('id_slot')!=slot or r.get('tokens_predicted')!=n or r.get('truncated'): raise RuntimeError(f'Unexpected completion: slot={r.get("id_slot")}, generated={r.get("tokens_predicted")}')
        r=api(client.url,'/completion',payload(prompts[0],1,8)); verify(r,1,8)
        def watch():
            with log.open(errors='replace') as f:
                f.seek(0,2)
                while not stop.is_set():
                    line=f.readline()
                    if not line: stop.wait(.01); continue
                    m=re.search(r'prompt cache update took ([\d.]+) ms',line)
                    if m:
                        end=time.perf_counter(); d=float(m.group(1)); updates.append({'observed_end_mono_s':end,'estimated_start_mono_s':end-d/1000,'duration_ms':d,'log_line':line.strip()})
        t=threading.Thread(target=watch); t.start()
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                future=ex.submit(completion,client,payload('Count upward continuously, separated by spaces: 1 2 3',0,2000),chunks)
                deadline=time.monotonic()+60
                while len(chunks)<10 and not future.done() and time.monotonic()<deadline: time.sleep(.02)
                if len(chunks)<10: raise RuntimeError('Probe did not begin sustained decode')
                for i in range(a.churn):
                    if future.done(): break
                    start=time.perf_counter(); r=api(client.url,'/completion',payload(prompts[(i+1)%2],1,8)); verify(r,1,8)
                    churn.append({'index':i,'start_mono_s':start,'end_mono_s':time.perf_counter(),'cache_n':r.get('timings',{}).get('cache_n')})
                r,_=future.result(); verify(r,0,2000)
        finally: stop.set(); t.join()
    arrivals=[c['mono_s'] for c in chunks]
    gaps=[{'start_mono_s':x,'end_mono_s':y,'gap_ms':(y-x)*1000} for x,y in zip(arrivals,arrivals[1:])]
    for u in updates:
        x,y=u['estimated_start_mono_s'],u['observed_end_mono_s']; u['inside_probe_span']=bool(arrivals and x>=arrivals[0] and y<=arrivals[-1]); u['probe_chunks_in_window']=sum(x<=v<=y for v in arrivals); u['max_overlapping_gap_ms']=max((g['gap_ms'] for g in gaps if g['start_mono_s']<y and g['end_mono_s']>x),default=None)
    csv_write(out/'probe_chunks.csv',chunks); csv_write(out/'probe_gaps.csv',gaps); csv_write(out/'cache_windows.csv',updates); csv_write(out/'churn.csv',churn)
    print(json.dumps({'probe_chunks':len(chunks),'completed_churn':len(churn),'update_events':len(updates),'windows_inside_probe':sum(u['inside_probe_span'] for u in updates),'median_gap_ms':statistics.median(g['gap_ms'] for g in gaps) if gaps else None,'max_gap_ms':max((g['gap_ms'] for g in gaps),default=None),'warning':'Log receipt time is approximate; chunks are not necessarily tokens. Absence of output does not prove GPU stall.'},indent=2))
if __name__=='__main__': main()
