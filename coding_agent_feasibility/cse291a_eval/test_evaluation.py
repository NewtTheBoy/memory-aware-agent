#!/usr/bin/env python3
"""Offline integration tests for trace generation, loading, mixed outputs, native baseline, tuning."""
import asyncio,json,tempfile
from pathlib import Path
from types import SimpleNamespace
import workload_generator as g
import phase2_eval_scheduler as s
import run_evaluation as r

async def main():
    with tempfile.TemporaryDirectory() as td:
        out=Path(td); tokens=list(range(30000)); headers=[[i+1,0] for i in range(12)]
        specs=g.balanced(6)
        f=g.write_trace(out,'test2','test',3102,specs,.8,1,tokens,'','hash',headers)
        h=g.write_trace(out,'test3','test',3102,specs,1.5,1,tokens,'','hash',headers)
        q=g.write_trace(out,'test5','test',3102,specs,1.5,10,tokens,'','hash',headers)
        x,y,z=[json.loads(p.read_text())['agents'] for p in (f,h,q)]
        for i,j,k in zip(x,y,z):
            for field in ('tokens','lengths','kind','predict'):assert i[field]==j[field]==k[field]
            assert j['arrival_s']==k['arrival_s']
        assert x[-1]['arrival_s']>y[-1]['arrival_s']>0
        a=SimpleNamespace(trace=f,per_slot=12288,budget=30720,fault_agent=None,fault_step=2)
        tr,_=s.load_trace(a);assert {tr.reveal(i,0).predict for i in range(6)}=={64,512}
        assert all(tr.oracle_bound(i)==max(x[i]['lengths'])+x[i]['predict'] for i in range(6))
        # Tiny backend test using variable output lengths and arrivals, native automatic slots.
        class NativeMock:
            async def request(self,slot,step):
                assert slot is None
                await asyncio.sleep(.001)
                return s.Outcome('ok',{'id_slot':0,'tokens_predicted':step.predict,'timings':{'predicted_n':step.predict}},elapsed_ms=1)
        args=SimpleNamespace(policy='native-fixed',active_limit=2,inflight=2,pool=32,budget=32,per_slot=32,arrival_rate=1,tool_delay=.001)
        trace=s.TraceSource([[1]*8,[2]*8,[3]*8],[[3,8]]*3,['short','long','short'],[0,.001,.002],[1,4,2],.001)
        sched=s.NativeScheduler(args,trace,NativeMock(),range(2));await asyncio.wait_for(sched.run(),5)
        assert sched.summary()['completed_agents']==3 and sum(x['generated'] for x in sched.requests)==14 and sched.peak_residents<=2
        args=SimpleNamespace(policy='dynamic',active_limit=2,inflight=2,pool=32,budget=32,per_slot=32,arrival_rate=1,tool_delay=.001,reserve_margin=0,min_tool_wait=10,static_bound=16)
        sched=s.Scheduler(args,trace,s.MockBackend(range(2),32),range(2));await asyncio.wait_for(sched.run(),5)
        assert sched.summary()['completed_agents']==3 and sum(x['generated'] for x in sched.requests)==14 and sched.reserved==0
        fake=lambda cap,trace,n,out,mk:dict(config=f'fixed_cap{cap}',status='ok',agents='2',completed_agents=str(n),successful_output_tokens=str(out),expected_output_tokens='12',output_length_mismatches='0',makespan_s=str(mk),trace=trace)
        data=[fake(2,'dev1',2,12,10),fake(2,'dev2',2,12,10),fake(4,'dev1',2,12,5),fake(4,'dev2',1,6,4)]
        assert r.tune(data,[2,4],['dev1','dev2'],1)['best_fixed_cap']==2
    print('TRACE / MIXED OUTPUT / NATIVE FIFO / TUNING TESTS PASSED (mock only).')
if __name__=='__main__':asyncio.run(main())
