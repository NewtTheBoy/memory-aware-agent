import argparse, json, subprocess, sys, time, signal
from pathlib import Path
from server import Server, command
from summarize import summarize

def git(path):
    try: return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): return None

def run_client(cmd, server, root, log, timeout, kill_after=None):
    with log.open('wb') as f:
        p=subprocess.Popen(cmd,cwd=root,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        start=time.monotonic()
        try:
            while p.poll() is None:
                elapsed=time.monotonic()-start
                if kill_after is not None and elapsed>=kill_after and server.proc.poll() is None: server.proc.kill()
                if server.proc.poll() is not None: raise RuntimeError(f'Server exited during workload: {server.proc.returncode}')
                if elapsed>timeout: raise TimeoutError('Workload timeout')
                time.sleep(.25)
            if p.returncode: raise RuntimeError(f'Client exited {p.returncode}; see client.log')
        finally:
            if p.poll() is None:
                p.terminate()
                try: p.wait(timeout=5)
                except subprocess.TimeoutExpired: p.kill(); p.wait()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--matrix',type=Path,default=Path(__file__).with_name('matrix_e1_6.json')); p.add_argument('--out',type=Path,required=True); p.add_argument('--only',nargs='+'); p.add_argument('--repeats',type=int); p.add_argument('--agents',type=int); p.add_argument('--kill-test',action='store_true'); p.add_argument('--timeout',type=float,default=1800); p.add_argument('--cooldown',type=float,default=10); p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
    root=a.root.resolve(); out=a.out.resolve(); m=json.loads(a.matrix.read_text()); s=m['server']; w=m['workload']; cfg=[c for c in m['configs'] if not a.only or c['id'] in a.only]; reps=a.repeats if a.repeats is not None else m['repeats']; n=a.agents if a.agents is not None else w['agents']; runner=Path(__file__).resolve().parent.parent/'phase2_rq1_instrumented.py'
    if not cfg or reps<1 or n<1: p.error('invalid selection')
    if a.kill_test and (reps!=1 or len(cfg)!=1): p.error('kill test requires one config and one rep')
    schedule=[(rep,c) for rep in range(1,reps+1) for c in cfg[(rep-1)%len(cfg):]+cfg[:(rep-1)%len(cfg)]]
    print('Schedule:', ' '.join(f'{c["id"]}{r}' for r,c in schedule),flush=True)
    if a.dry_run: return
    out.mkdir(parents=True,exist_ok=False); (out/'matrix.json').write_text(json.dumps(m,indent=2)); failures=0
    for rep,c in schedule:
        trial=out/c['id']/f'rep{rep}'; trial.mkdir(parents=True); save=trial/'slot-cache'; save.mkdir(); cap=min(n,c['cap']); log=trial/'server_full.log'; cmd=command(root,s,c['host_cache'],save,idle_saving=c.get('idle_saving'))
        client=[sys.executable,str(runner),'--url',f'http://127.0.0.1:{s["port"]}','--repo',str(root/'coding-repos/click'),'--agents',str(n),'--active-limits',str(cap),'--slots',str(s['slots']),'--pool',str(s['pool']),'--inflight',str(w['inflight']),'--lengths',*map(str,w['lengths']),'--predict',str(w['predict']),'--tool-delay',str(w['tool_delay']),'--seed',str(w['seed']),'--sample-interval',str(w.get('sample_interval',.1)),'--stream','--server-log',str(log),'--host-cache-mib',str(c['host_cache']),'--out',str(trial/'workload')]
        meta={'config':c,'rep':rep,'server':s,'workload':{**w,'agents':n,'active_limit':cap},'server_command':cmd,'client_command':client,'llama_commit':git(root/'llama.cpp'),'click_commit':git(root/'coding-repos/click'),'start_wall_s':time.time()}
        status={'status':'failed','error':'interrupted'}
        print(f'Running {c["id"]} rep {rep}',flush=True)
        try:
            (trial/'config.json').write_text(json.dumps(meta,indent=2))
            with Server(cmd,log,s['port'],root) as server:
                client += ['--server-pid',str(server.proc.pid)]; meta.update(server_clock_anchor=server.anchor,client_command=client); (trial/'config.json').write_text(json.dumps(meta,indent=2))
                run_client(client,server,root,trial/'client.log',a.timeout,1 if a.kill_test else None)
                if not (trial/'workload/summary.csv').exists(): raise RuntimeError('Missing workload summary')
            status={'status':'ok','error':''}
        except Exception as e:
            failures+=1; status={'status':'failed','error':str(e)}; print(f'FAILED: {e}',flush=True)
        finally:
            status['finish_wall_s']=time.time(); (trial/'status.json').write_text(json.dumps(status,indent=2)); summarize(out)
        if a.cooldown>0: time.sleep(a.cooldown)
    print(f'Completed matrix: {len(schedule)-failures}/{len(schedule)} runner successes. See {out}/aggregate.csv',flush=True)
    return 1 if failures else 0
if __name__=='__main__': sys.exit(main())
