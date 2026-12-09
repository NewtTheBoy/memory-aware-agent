#!/usr/bin/env python3
"""Dynamic memory-aware agent scheduler for controlled llama.cpp traces.
Standard library only. Exclusive server access; native idle saving disabled.
"""
import argparse
import hashlib
import asyncio
from dataclasses import dataclass, field
from enum import Enum
from collections import Counter
import uuid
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


class State(str, Enum):
    QUEUED = 'QUEUED'
    READY = 'READY'
    RUNNING = 'RUNNING'
    WAITING_TOOL = 'WAITING_TOOL'
    SUSPENDED_WAITING = 'SUSPENDED_WAITING'
    SUSPENDED_READY = 'SUSPENDED_READY'
    COMPLETED = 'COMPLETED'
    FAILED = 'FAILED'
    ABORTED = 'ABORTED'
    QUARANTINED = 'QUARANTINED'

TERMINAL = {State.COMPLETED, State.FAILED, State.ABORTED, State.QUARANTINED}
RESIDENT = {State.READY, State.RUNNING, State.WAITING_TOOL}
READY_STATES = {State.READY, State.SUSPENDED_READY, State.QUEUED}


@dataclass
class Step:
    tokens: list
    predict: int

    @property
    def demand(self):
        return len(self.tokens) + self.predict


@dataclass
class Checkpoint:
    filename: str
    tokens: int
    bytes: int
    reservation: int


@dataclass
class Agent:
    i: int
    kind: str
    arrival: float
    state: State = State.QUEUED
    current: Step | None = None
    done: int = 0
    slot: int | None = None
    reserved: int = 0
    cached: int | None = None
    checkpoint: Checkpoint | None = None
    ready_at: float | None = None
    tool_until: float | None = None
    first_admit: float | None = None
    finish: float | None = None
    failure: str | None = None
    suspends: int = 0
    resumes: int = 0
    tool_wait: float = 0.0
    suspended_at: float | None = None
    suspended_s: float = 0.0
    peak_reserved: int = 0
    released: bool = False


class TraceSource:
    """Workload generator, not a scheduler oracle.

    Only reveal() supplies a current request. The dynamic policy never calls
    oracle_bound(). Future lengths in the trace are for reproducibility only.
    Tool outputs are simulated by revealing a longer source-token prefix.
    """
    def __init__(self, prompts, lengths, kinds, arrivals, predict, delay,
                 fault_agent=None, fault_step=2, per_slot=None):
        self._prompts = prompts
        self._lengths = lengths
        self.kinds = kinds
        self.arrivals = arrivals
        self.predict = predict
        self.delay = delay
        self.fault_agent = fault_agent
        self.fault_step = fault_step
        self.per_slot = per_slot

    def reveal(self, i, step):
        length = self._lengths[i][step]
        tokens = self._prompts[i][:length]
        if i == self.fault_agent and step + 1 == self.fault_step:
            # Intentional client-side admission failure; never sent to server.
            tokens = (tokens * math.ceil((self.per_slot + 1) / len(tokens)))[:self.per_slot + 1]
        return Step(tokens, self.predict[i] if isinstance(self.predict, list) else self.predict)

    def has_next(self, i, done):
        return done < len(self._lengths[i])

    def oracle_bound(self, i):
        return max(self._lengths[i]) + (self.predict[i] if isinstance(self.predict, list) else self.predict)

    def tool_delay(self, i, done):
        return self.delay[i] if isinstance(self.delay, list) else self.delay

    def describe(self):
        return [dict(agent=i, kind=k, arrival_s=self.arrivals[i],
                     lengths=self._lengths[i], predict=self.predict[i] if isinstance(self.predict,list) else self.predict, tool_delay=self.tool_delay(i,0))
                for i, k in enumerate(self.kinds)]


def build_trace(a):
    tables = {'short': a.lengths}
    if a.medium_lengths:
        tables['medium'] = a.medium_lengths
    if a.long_lengths:
        tables['long'] = a.long_lengths
    rng = random.Random(a.seed)
    if a.kinds:
        kinds = list(a.kinds)
    else:
        names = list(tables)
        if a.mix:
            weights = [float(x) for x in a.mix]
            if len(weights) != len(names) or any(x < 0 or not math.isfinite(x) for x in weights) or sum(weights) <= 0:
                raise ValueError('--mix requires nonnegative weights in short, medium, long order (provided types only)')
            # Largest remainder: exact N, deterministic composition and shuffle.
            counts = [int(a.agents * w / sum(weights)) for w in weights]
            remain = a.agents - sum(counts)
            order = sorted(range(len(names)), key=lambda i: -(a.agents * weights[i] / sum(weights) - counts[i]))
            for i in order[:remain]:
                counts[i] += 1
            kinds = [k for k, count in zip(names, counts) for _ in range(count)]
        else:
            kinds = [names[i % len(names)] for i in range(a.agents)]
        random.Random(a.seed + 1).shuffle(kinds)
    if len(kinds) != a.agents or any(k not in tables for k in kinds):
        raise ValueError('--kinds must contain exactly --agents valid types')
    lengths = [list(tables[k]) for k in kinds]
    max_length = max(max(x) for x in lengths)
    files = sorted((a.repo / 'src' / 'click').glob('*.py'))
    if not files:
        raise ValueError('Click source not found; use --repo')
    corpus = '\n'.join(f'# {f.name}\n' + f.read_text(encoding='utf-8') for f in files)
    ids = api(a.url, '/tokenize', {'content': corpus, 'add_special': False})['tokens']
    if len(ids) < max_length or len(ids) < a.agents:
        raise ValueError('Source corpus is too short for trace')
    starts = rng.sample(range(len(ids)), a.agents)
    doubled = ids + ids
    prompts = []
    for i, start in enumerate(starts):
        header = api(a.url, '/tokenize', {'content': f'{i:04d}: Investigate the following Python code.\n', 'add_special': True})['tokens']
        prompts.append((header + doubled[start:start+max_length])[:max(lengths[i])])
    if a.arrivals is not None:
        arrivals = list(a.arrivals)
    elif a.arrival_rate > 0:
        arrival_rng = random.Random(a.seed + 2)
        arrivals = [0.0]
        for _ in range(a.agents - 1):
            arrivals.append(arrivals[-1] + arrival_rng.expovariate(a.arrival_rate))
    else:
        arrivals = [0.0] * a.agents
    trace = TraceSource(prompts, lengths, kinds, arrivals, a.predict, a.tool_delay,
                        a.fault_agent, a.fault_step, a.per_slot)
    overlap = max((lcp(x, y) for x, y in itertools.combinations(prompts, 2)), default=0)
    return trace, overlap


@dataclass
class Outcome:
    status: str
    response: dict = field(default_factory=dict)
    error: str | None = None
    ttft_ms: float | None = None
    chunks: list = field(default_factory=list)
    elapsed_ms: float = 0.0
    # A fully received HTTP rejection is distinct from an uncertain transport failure.
    acknowledged_failure: bool = False


class LlamaBackend:
    def __init__(self, a):
        self.a = a
        self.state_dir = a.state_dir.resolve()

    async def slots(self):
        return await asyncio.to_thread(api, self.a.url, '/slots')

    async def erase(self, slot):
        result = await asyncio.to_thread(api, self.a.url, f'/slots/{slot}?action=erase', {})
        if result.get('id_slot') != slot or type(result.get('n_erased')) is not int or result['n_erased'] < 0:
            raise RuntimeError(f'Invalid erase acknowledgement: {result}')
        return result['n_erased']

    async def save(self, slot, filename, reservation):
        # Both client and server are local and see the same --slot-save-path.
        path = self.state_dir / filename
        if path.exists():
            raise RuntimeError(f'Checkpoint already exists: {path}')
        result = await asyncio.to_thread(api, self.a.url, f'/slots/{slot}?action=save', {'filename': filename})
        n, size = result.get('n_saved'), result.get('n_written')
        if (result.get('id_slot') != slot or type(n) is not int or not 0 < n <= reservation
                or type(size) is not int or size <= 0 or not path.is_file() or path.stat().st_size != size):
            raise RuntimeError(f'Invalid save acknowledgement/file: {result}, {path}')
        return Checkpoint(filename, n, size, reservation)

    async def restore(self, slot, cp):
        path = self.state_dir / cp.filename
        if not path.is_file() or path.stat().st_size != cp.bytes:
            raise RuntimeError(f'Checkpoint missing or size changed: {path}')
        result = await asyncio.to_thread(api, self.a.url, f'/slots/{slot}?action=restore', {'filename': cp.filename})
        if result.get('id_slot') != slot or result.get('n_restored') != cp.tokens or result.get('n_read') != cp.bytes:
            raise RuntimeError(f'Invalid restore acknowledgement: {result}')
        return result['n_restored']

    def discard(self, cp):
        (self.state_dir / cp.filename).unlink()

    async def request(self, slot, step):
        started = time.perf_counter()
        result, ttft, chunks = {}, None, []
        status, error, acknowledged = 'ok', None, False
        try:
            result, ttft = await asyncio.to_thread(completion, self.a, {
                'prompt': step.tokens, 'n_predict': step.predict, **({'id_slot': slot} if slot is not None else {}),
                'temperature': 0, 'seed': self.a.seed, 'ignore_eos': True,
                'cache_prompt': True, 'stream': False}, chunks)
            if 'error' in result:
                status, error = 'server_error', str(result['error'])
                # Streaming error may not be a final server acknowledgement.
                acknowledged = not self.a.stream
            elif slot is not None and result.get('id_slot') != slot:
                status, error = 'slot_mismatch', 'Unexpected/missing id_slot'
            elif result.get('truncated'):
                status, error, acknowledged = 'truncated', 'Unexpected context truncation', True
            elif result.get('tokens_predicted') != step.predict or (result.get('timings',{}).get('predicted_n') is not None and result['timings']['predicted_n'] != step.predict):
                status, error, acknowledged = 'short_generation', 'Generation length differs from requested length', True
        except HTTPError as exc:
            status = f'http_{exc.code}'
            try:
                error = exc.read().decode(errors='replace')
                acknowledged = exc.code in (400, 413, 422, 500, 503)
            except Exception as read_exc:
                error = str(read_exc)
        except Exception as exc:
            status, error = 'transport_error', repr(exc)
        return Outcome(status, result, error, ttft, chunks,
                       (time.perf_counter()-started)*1000, acknowledged)


class Scheduler:
    """Single-coordinator state machine: all ledger mutations happen here.

    Only inference tasks are concurrent. Save/erase/restore are awaited;
    victims are never in RUNNING state. No slot/reservation is returned until
    erase is acknowledged. Ambiguous failures quarantine rather than reuse.
    """
    def __init__(self, a, trace, backend, slots, event_file=None):
        self.a, self.trace, self.backend = a, trace, backend
        self.slot_ids = set(slots)
        self.agents = [Agent(i, k, trace.arrivals[i]) for i, k in enumerate(trace.kinds)]
        self.event_file = event_file
        self.events, self.requests, self.raw, self.stream_events = [], [], [], []
        self.running = {}  # task -> (agent, dispatch time, step, reserved_at_dispatch)
        self.abort_reason = None
        self.t0 = time.perf_counter()
        self.wall0 = time.time()
        self.run_id = uuid.uuid4().hex[:16]
        self.peak_reserved = 0
        self.peak_residents = 0
        self.peak_running = 0
        self.peak_saved_bytes = 0
        self.elapsed = None

    def now(self):
        return time.perf_counter() - self.t0

    @property
    def reserved(self):
        return sum(x.reserved for x in self.agents)

    @property
    def residents(self):
        return sum(x.slot is not None for x in self.agents)

    @property
    def free_slots(self):
        return self.slot_ids - {x.slot for x in self.agents if x.slot is not None}

    def record(self, event, ag=None, **fields):
        row = dict(event=event, agent=ag.i if ag else None, t_s=self.now(),
                   reserved=self.reserved, residents=self.residents,
                   running=len(self.running), **fields)
        self.events.append(row)
        if self.event_file is not None:
            self.event_file.write(json.dumps(row) + '\n')
            self.event_file.flush()

    def transition(self, ag, state):
        old = ag.state
        if old == state:
            return
        allowed = {
            State.QUEUED: {State.READY, State.FAILED, State.ABORTED, State.QUARANTINED},
            State.READY: {State.RUNNING, State.SUSPENDED_READY, State.FAILED, State.ABORTED, State.QUARANTINED},
            State.RUNNING: {State.WAITING_TOOL, State.COMPLETED, State.FAILED, State.ABORTED, State.QUARANTINED},
            State.WAITING_TOOL: {State.READY, State.SUSPENDED_WAITING, State.FAILED, State.ABORTED, State.QUARANTINED},
            State.SUSPENDED_WAITING: {State.SUSPENDED_READY, State.FAILED, State.ABORTED, State.QUARANTINED},
            State.SUSPENDED_READY: {State.READY, State.FAILED, State.ABORTED, State.QUARANTINED},
        }
        if state not in allowed.get(old, set()):
            raise RuntimeError(f'Illegal transition {old.value} -> {state.value} for agent {ag.i}')
        ag.state = state
        self.record('state', ag, old=old.value, new=state.value, slot=ag.slot)

    def check(self):
        occupied = [ag.slot for ag in self.agents if ag.slot is not None]
        if len(occupied) != len(set(occupied)) or not set(occupied) <= self.slot_ids:
            raise RuntimeError('Duplicate or unknown slot ownership')
        if self.a.policy != 'fixed' and not 0 <= self.reserved <= self.a.budget:
            raise RuntimeError('Token-budget invariant violated')
        if self.residents > self.a.active_limit or len(self.running) > self.a.inflight:
            raise RuntimeError('Resident/inflight bound violated')
        running_ids = {x[0].i for x in self.running.values()}
        for ag in self.agents:
            if ag.reserved < 0 or (ag.slot is None) != (ag.reserved == 0):
                raise RuntimeError(f'Invalid ownership/reservation for agent {ag.i}')
            if ag.state in RESIDENT and ag.slot is None:
                raise RuntimeError(f'Resident without slot: {ag.i}')
            if ag.state in {State.SUSPENDED_READY, State.SUSPENDED_WAITING} and (ag.slot is not None or ag.checkpoint is None):
                raise RuntimeError(f'Invalid suspended state: {ag.i}')
            if ag.state == State.QUEUED and (ag.slot is not None or ag.checkpoint is not None):
                raise RuntimeError(f'Queued agent owns state: {ag.i}')
            if ag.state in TERMINAL - {State.QUARANTINED} and (ag.slot is not None or ag.checkpoint is not None):
                raise RuntimeError(f'Terminal agent still owns state: {ag.i}')
            if (ag.state == State.RUNNING) != (ag.i in running_ids):
                raise RuntimeError(f'Running-state mismatch: {ag.i}')
        self.peak_reserved = max(self.peak_reserved, self.reserved)
        self.peak_residents = max(self.peak_residents, self.residents)
        self.peak_running = max(self.peak_running, len(self.running))
        self.peak_saved_bytes = max(self.peak_saved_bytes,
                                    sum(x.checkpoint.bytes for x in self.agents if x.checkpoint))

    def change_reservation(self, ag, target):
        old = ag.reserved
        ag.reserved = target
        ag.peak_reserved = max(ag.peak_reserved, target)
        self.peak_reserved = max(self.peak_reserved, self.reserved)
        self.peak_residents = max(self.peak_residents, self.residents)
        self.record('reservation', ag, old=old, new=target, delta=target-old, slot=ag.slot)
        if self.a.policy == 'fixed' and self.reserved > self.a.budget:
            self.record('baseline_overcommit', ag, budget=self.a.budget)

    def target(self, ag):
        demand = ag.current.demand + self.a.reserve_margin
        if self.a.policy == 'static-bound':
            return self.a.static_bound
        if self.a.policy == 'static-oracle':
            return self.trace.oracle_bound(ag.i) + self.a.reserve_margin
        # Keep the previous request's high-water reservation while resident.
        # A saved sequence must also fit before it can be restored.
        return max(demand, ag.reserved, ag.checkpoint.reservation if ag.checkpoint else 0)

    def invalid_demand(self, ag):
        demand = ag.current.demand + self.a.reserve_margin
        limit = min(self.a.per_slot, self.a.pool if self.a.policy == 'fixed' else self.a.budget)
        target = self.target(ag)
        if demand > limit or target > limit:
            return f'demand_exceeds_limit: demand={demand}, target={target}, limit={limit}'
        if demand > target:
            return f'demand_exceeds_static_bound: demand={demand}, target={target}'
        return None

    def fits(self, ag, victims=()):
        needed = self.target(ag) - ag.reserved
        freed = sum(x.reserved for x in victims)
        slot_ok = ag.slot is not None or (bool(self.free_slots) or bool(victims))
        count_ok = ag.slot is not None or self.residents - len(victims) < self.a.active_limit
        budget_ok = self.a.policy == 'fixed' or self.reserved - freed + needed <= self.a.budget
        return slot_ok and count_ok and budget_ok

    def quarantine(self, ag, reason):
        ag.failure = reason
        self.abort_reason = self.abort_reason or f'agent {ag.i}: {reason}'
        self.transition(ag, State.QUARANTINED)
        ag.finish = self.now()
        self.record('quarantine', ag, slot=ag.slot, reason=reason)

    async def erase_and_release(self, ag, reason):
        if ag.slot is None:
            return True
        slot = ag.slot
        t = time.perf_counter()
        try:
            n_erased = await self.backend.erase(slot)
        except Exception as exc:
            self.record('erase_failed', ag, slot=slot, reason=reason, error=repr(exc))
            self.quarantine(ag, f'erase_failed: {exc!r}')
            return False
        self.record('erase', ag, slot=slot, reason=reason, n_erased=n_erased,
                    duration_ms=(time.perf_counter()-t)*1000)
        # The erase acknowledgement is the commit point. Do not free before it.
        ag.slot = None
        self.change_reservation(ag, 0)
        ag.cached = None
        self.record('release', ag, slot=slot, reason=reason)
        return True

    def discard_checkpoint(self, ag):
        if ag.checkpoint is None:
            return
        cp = ag.checkpoint
        try:
            self.backend.discard(cp)
        except Exception as exc:
            # The state is no longer needed; report a possible leftover file.
            self.record('checkpoint_discard_failed', ag, filename=cp.filename, error=repr(exc))
        else:
            self.record('checkpoint_discard', ag, filename=cp.filename)
        ag.checkpoint = None

    def end_suspended_interval(self, ag):
        if ag.suspended_at is not None:
            ag.suspended_s += self.now() - ag.suspended_at
            ag.suspended_at = None

    async def finish(self, ag, state, reason=None):
        if ag.state in TERMINAL:
            return
        if not await self.erase_and_release(ag, state.value.lower()):
            return
        self.discard_checkpoint(ag)
        self.end_suspended_interval(ag)
        ag.current = None
        ag.failure = reason
        ag.released = True
        ag.finish = self.now()
        self.transition(ag, state)
        self.record('finish', ag, status=state.value, steps_completed=ag.done, reason=reason)

    async def suspend(self, victim, blocked):
        if victim.state not in {State.WAITING_TOOL, State.READY} or victim.slot is None:
            raise RuntimeError('Attempt to suspend a running or nonresident agent')
        old_state = victim.state
        slot = victim.slot
        filename = f'{self.run_id}_agent{victim.i}_s{victim.suspends+1}.bin'
        t = time.perf_counter()
        try:
            cp = await self.backend.save(slot, filename, victim.reserved)
        except Exception as exc:
            # No erase was sent, but a timed-out save may still be running.
            self.record('save_failed', victim, slot=slot, filename=filename, error=repr(exc))
            self.quarantine(victim, f'save_failed: {exc!r}')
            return False
        victim.checkpoint = cp
        self.peak_saved_bytes = max(self.peak_saved_bytes, sum(x.checkpoint.bytes for x in self.agents if x.checkpoint))
        self.record('save', victim, slot=slot, filename=filename, n_saved=cp.tokens,
                    bytes=cp.bytes, duration_ms=(time.perf_counter()-t)*1000,
                    blocked_agent=blocked.i)
        if not await self.erase_and_release(victim, 'suspend'):
            return False  # Preserve checkpoint and quarantine the old slot.
        victim.suspends += 1
        victim.suspended_at = self.now()
        self.transition(victim, State.SUSPENDED_WAITING if old_state == State.WAITING_TOOL else State.SUSPENDED_READY)
        self.record('suspend', victim, slot=slot, blocked_agent=blocked.i,
                    saved_tokens=cp.tokens, bytes=cp.bytes,
                    remaining_tool_s=max(0.0, victim.tool_until-self.now()) if victim.tool_until is not None else None)
        self.check()
        return True

    def choose_victims(self, ag, force=False):
        """Return a complete feasible plan, or None. Never partially evict.

        While inference is in flight, only long-tool-wait victims are eligible.
        If all resident-ready requests are blocked and no inference is in flight,
        allow any idle resident other than the selected agent to ensure progress.
        Tool deadlines are simulator-provided, not a claim of real-world prediction.
        """
        now = self.now()
        ranked = []
        for x in self.agents:
            if x is ag or x.slot is None or x.state not in {State.READY, State.WAITING_TOOL}:
                continue
            remaining = max(0.0, x.tool_until-now) if x.tool_until is not None else 0.0
            if x.state == State.WAITING_TOOL and remaining >= self.a.min_tool_wait:
                priority = 0
            elif force:
                priority = 1 if x.state == State.READY else 2
            else:
                continue
            # Prefer long waiting time, then larger reservation, then stable ID.
            ranked.append((priority, -remaining, -x.reserved, x.i, x))
        victims = []
        for *_, x in sorted(ranked, key=lambda r: r[:4]):
            victims.append(x)
            if self.fits(ag, victims):
                return victims
        return None

    async def dispatch(self, ag):
        target = self.target(ag)
        if not self.fits(ag):
            raise RuntimeError('Dispatch without a feasible reservation')
        if ag.slot is None:
            ag.slot = min(self.free_slots)
            self.change_reservation(ag, target)
            if ag.checkpoint is not None:
                cp = ag.checkpoint
                t = time.perf_counter()
                try:
                    restored = await self.backend.restore(ag.slot, cp)
                except Exception as exc:
                    self.record('restore_failed', ag, slot=ag.slot, filename=cp.filename, error=repr(exc))
                    self.quarantine(ag, f'restore_failed: {exc!r}')
                    return
                ag.cached = restored
                ag.resumes += 1
                self.record('restore', ag, slot=ag.slot, filename=cp.filename,
                            n_restored=restored, bytes=cp.bytes,
                            duration_ms=(time.perf_counter()-t)*1000)
                self.discard_checkpoint(ag)
                self.end_suspended_interval(ag)
                self.transition(ag, State.READY)
                self.record('resume', ag, slot=ag.slot, restored_tokens=restored)
            else:
                ag.first_admit = self.now()
                self.transition(ag, State.READY)
                self.record('admit', ag, slot=ag.slot, demand=ag.current.demand, target=target)
        elif target != ag.reserved:
            self.change_reservation(ag, target)
        # Keep the slot reserved through inference and tool execution.
        dispatched = self.now()
        step = ag.current
        self.transition(ag, State.RUNNING)
        task = asyncio.create_task(self.backend.request(ag.slot, step))
        self.running[task] = (ag, dispatched, step, ag.reserved)
        self.record('dispatch', ag, slot=ag.slot, step=ag.done+1,
                    input_tokens=len(step.tokens), max_generation=step.predict,
                    demand=step.demand, agent_reservation=ag.reserved)
        self.check()

    def reveal_ready(self):
        now = self.now()
        for ag in self.agents:
            if ag.state == State.QUEUED and ag.current is None and ag.arrival <= now:
                ag.current = self.trace.reveal(ag.i, ag.done)
                ag.ready_at = ag.arrival
                self.record('arrival', ag, arrival_s=ag.arrival, demand=ag.current.demand)
            elif ag.state in {State.WAITING_TOOL, State.SUSPENDED_WAITING} and ag.tool_until <= now:
                ag.ready_at = ag.tool_until
                ag.tool_until = None
                ag.current = self.trace.reveal(ag.i, ag.done)
                self.transition(ag, State.READY if ag.slot is not None else State.SUSPENDED_READY)
                self.record('tool_ready', ag, step=ag.done+1, demand=ag.current.demand)

    async def collect(self, task):
        ag, dispatch_t, step, reservation = self.running.pop(task)
        try:
            outcome = task.result()
        except Exception as exc:
            outcome = Outcome('transport_error', error=repr(exc), elapsed_ms=(self.now()-dispatch_t)*1000)
        result = outcome.response
        timings = result.get('timings', {}) or {}
        row = dict(agent=ag.i, kind=ag.kind, step=ag.done+1, input_tokens=len(step.tokens),
                   status=outcome.status, assigned_slot=ag.slot, slot_id=result.get('id_slot'),
                   demand=step.demand, requested_generation=step.predict, reserved_at_dispatch=reservation,
                   prefix_reused=timings.get('cache_n'), prefill_tokens=timings.get('prompt_n'),
                   tokens_cached=result.get('tokens_cached'), generated=result.get('tokens_predicted'),
                   prefill_ms=timings.get('prompt_ms'), decode_ms=timings.get('predicted_ms'),
                   decode_tps=timings.get('predicted_per_second'),
                   client_queue_ms=(dispatch_t-ag.ready_at)*1000,
                   request_ms=outcome.elapsed_ms, ready_t_s=ag.ready_at, dispatch_t_s=dispatch_t,
                   finish_t_s=self.now(), ttft_client_ms=outcome.ttft_ms, error=outcome.error)
        self.requests.append(row)
        self.raw.append(dict(row=row, response=result, error=outcome.error))
        self.stream_events.extend(dict(agent=ag.i, step=ag.done+1, slot_id=ag.slot, **c) for c in outcome.chunks)
        self.record('request_finish', ag, slot=ag.slot, step=ag.done+1, status=outcome.status)
        if outcome.status != 'ok':
            if outcome.acknowledged_failure:
                # A full HTTP error response is a completed request, not a timeout.
                # Confirm the slot is idle before reuse; no new dispatch can race here.
                try:
                    slots = await self.backend.slots()
                    idle = any(s.get('id') == ag.slot and s.get('is_processing') is False for s in slots)
                except Exception:
                    idle = False
                if idle:
                    await self.finish(ag, State.FAILED, f'{outcome.status}: {outcome.error}')
                else:
                    self.quarantine(ag, f'Unconfirmed idle after {outcome.status}: {outcome.error}')
            else:
                self.quarantine(ag, f'Ambiguous request outcome {outcome.status}: {outcome.error}')
            return
        cached = result.get('tokens_cached')
        if type(cached) is int and not 0 <= cached <= ag.reserved:
            self.quarantine(ag, f'Reported cached tokens exceed reservation: {cached} > {ag.reserved}')
            return
        ag.cached = cached if type(cached) is int else None
        ag.done += 1
        ag.current = None
        if not self.trace.has_next(ag.i, ag.done):
            await self.finish(ag, State.COMPLETED)
        elif self.abort_reason is not None:
            await self.finish(ag, State.ABORTED, self.abort_reason)
        else:
            delay = self.trace.tool_delay(ag.i, ag.done)
            # The simulated tool continues independently even while KV is saved.
            ag.tool_until = self.now() + delay
            ag.tool_wait += delay
            self.transition(ag, State.WAITING_TOOL)
            self.record('tool_start', ag, tool_ready_t_s=ag.tool_until, delay_s=delay)

    async def schedule_one(self):
        if len(self.running) >= self.a.inflight:
            return False
        ready = [ag for ag in self.agents if ag.state in READY_STATES and ag.current is not None]
        ready.sort(key=lambda ag: (ag.ready_at, ag.i))
        for ag in ready:
            reason = self.invalid_demand(ag)
            if reason:
                self.record('admission_reject', ag, step=ag.done+1, demand=ag.current.demand, reason=reason)
                await self.finish(ag, State.FAILED, reason)
                self.check()
                return True
        resident = [x for x in ready if x.state == State.READY]
        # Prefer continuing a resident that can make progress over admitting new work.
        fitting = next((x for x in resident if self.fits(x)), None)
        if fitting is not None:
            await self.dispatch(fitting)
            return True
        if resident:
            head = resident[0]
        else:
            # Suspended-ready agents have priority over newly queued agents.
            suspended = [x for x in ready if x.state == State.SUSPENDED_READY]
            queued = [x for x in ready if x.state == State.QUEUED]
            head = (suspended or queued or [None])[0]
        if head is None:
            return False
        if self.fits(head):
            await self.dispatch(head)
            return True
        if self.a.policy != 'dynamic':
            return False
        force = bool(resident) and not self.running
        victims = self.choose_victims(head, force=force)
        if victims is None:
            return False
        self.record('pressure_plan', head, requested=self.target(head),
                    current=head.reserved, victim_ids=[x.i for x in victims],
                    force_progress=force, budget=self.a.budget)
        for x in victims:
            if not await self.suspend(x, head):
                return True
        # Commit to the selected next inference before reconsidering any other
        # agent. This avoids a suspend/restore cycle with no completed LLM step.
        await self.dispatch(head)
        return True

    def next_timer(self):
        times = []
        for ag in self.agents:
            if ag.state == State.QUEUED and ag.current is None:
                times.append(ag.arrival)
            elif ag.state in {State.WAITING_TOOL, State.SUSPENDED_WAITING}:
                times.append(ag.tool_until)
        return min(times) if times else None

    async def run(self):
        self.record('start', budget=self.a.budget, policy=self.a.policy, active_limit=self.a.active_limit)
        self.check()
        while True:
            # Consume completed requests before deciding whether to evict anything.
            finished = sorted((t for t in self.running if t.done()), key=lambda t: self.running[t][0].i)
            for task in finished:
                await self.collect(task)
            self.check()
            if self.abort_reason:
                # Drain outstanding inference requests; never cancel a blocking
                # HTTP thread and pretend its server slot is safe to reuse.
                for ag in self.agents:
                    if ag.state not in TERMINAL and ag.state != State.RUNNING:
                        await self.finish(ag, State.ABORTED, self.abort_reason)
                if not self.running:
                    break
                await asyncio.wait(self.running, return_when=asyncio.FIRST_COMPLETED)
                continue
            self.reveal_ready()
            self.check()
            if all(ag.state in TERMINAL for ag in self.agents):
                break
            if await self.schedule_one():
                continue
            timer = self.next_timer()
            timeout = max(0.0, timer-self.now()) if timer is not None else None
            if self.running:
                await asyncio.wait(self.running, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            elif timeout is not None:
                await asyncio.sleep(timeout)
            else:
                # No runnable inference and no future tool/arrival event. Fail
                # explicitly rather than hanging or silently overcommitting.
                self.abort_reason = 'No progress possible: no running task or future event'
                self.record('progress_failure', reason=self.abort_reason)
        self.elapsed = self.now()
        self.check()
        self.record('end', abort_reason=self.abort_reason)
        return self.elapsed

    def task_rows(self):
        return [dict(agent=x.i, kind=x.kind, status=x.state.value.lower(), steps_completed=x.done,
                     arrival_t_s=x.arrival, admitted_t_s=x.first_admit, finish_t_s=x.finish,
                     latency_s=x.finish-x.arrival if x.finish is not None and x.finish >= x.arrival else None,
                     admission_wait_s=x.first_admit-x.arrival if x.first_admit is not None else None,
                     execution_s=x.finish-x.first_admit if x.finish is not None and x.first_admit is not None else None,
                     tool_wait_s=x.tool_wait, suspensions=x.suspends, resumes=x.resumes,
                     suspended_s=x.suspended_s, peak_reserved=x.peak_reserved,
                     final_slot=x.slot, final_reserved=x.reserved,
                     checkpoint=x.checkpoint.filename if x.checkpoint else None, failure=x.failure)
                for x in self.agents]

    def summary(self):
        tasks = self.task_rows()
        good = [r for r in self.requests if r['status'] == 'ok']
        done = [x for x in tasks if x['status'] == 'completed']
        hits = sum(r['prefix_reused'] or 0 for r in good)
        evaluated = sum(r['prefill_tokens'] or 0 for r in good)
        counts = Counter(x['event'] for x in self.events)
        total = lambda event: sum(x.get('duration_ms', 0) for x in self.events if x['event'] == event)
        return dict(policy=self.a.policy, agents=len(tasks), configured_pool=self.a.pool,
                    token_budget=self.a.budget, per_slot=self.a.per_slot, slots=len(self.slot_ids),
                    active_limit=self.a.active_limit, max_inflight=self.a.inflight,
                    arrival_rate=self.a.arrival_rate, tool_delay=self.a.tool_delay,
                    completed_agents=len(done), failed_agents=len(tasks)-len(done),
                    attempted_requests=len(self.requests), successful_requests=len(good),
                    makespan_s=self.elapsed, completed_agents_per_s=len(done)/self.elapsed if self.elapsed else None,
                    p50_completed_task_s=pct([x['latency_s'] for x in done], .5),
                    p95_completed_task_s=pct([x['latency_s'] for x in done], .95),
                    p99_completed_task_s=pct([x['latency_s'] for x in done], .99),
                    p95_admission_wait_s=pct([x['admission_wait_s'] for x in done], .95),
                    p95_request_ms=pct([r['request_ms'] for r in self.requests], .95),
                    p95_ttft_client_ms=pct([r['ttft_client_ms'] for r in good if r['ttft_client_ms'] is not None], .95),
                    mean_prefill_ms=mean([r['prefill_ms'] for r in good]),
                    mean_decode_ms=mean([r['decode_ms'] for r in good]),
                    mean_request_decode_tps=mean([r['decode_tps'] for r in good]),
                    prefix_reused_tokens=hits, prefill_evaluated_tokens=evaluated,
                    prefix_hit_fraction=hits/(hits+evaluated) if hits+evaluated else None,
                    peak_active_agents=self.peak_residents, peak_running=self.peak_running,
                    peak_reserved_estimate=self.peak_reserved, final_reserved_estimate=self.reserved,
                    final_free_slots=len(self.free_slots), quarantined_slots=sum(x.state == State.QUARANTINED for x in self.agents),
                    final_checkpoints=sum(x.checkpoint is not None for x in self.agents),
                    suspensions=counts['suspend'], resumes=counts['resume'],
                    save_count=counts['save'], restore_count=counts['restore'], erase_count=counts['erase'],
                    total_save_ms=total('save'), total_restore_ms=total('restore'), total_erase_ms=total('erase'),
                    mean_save_ms=total('save')/counts['save'] if counts['save'] else None,
                    mean_restore_ms=total('restore')/counts['restore'] if counts['restore'] else None,
                    mean_erase_ms=total('erase')/counts['erase'] if counts['erase'] else None,
                    peak_checkpoint_mib=self.peak_saved_bytes/2**20,
                    total_saved_mib=sum(x.get('bytes',0) for x in self.events if x['event']=='save')/2**20,
                    total_restored_mib=sum(x.get('bytes',0) for x in self.events if x['event']=='restore')/2**20,
                    forced_progress_plans=sum(x['event']=='pressure_plan' and x['force_progress'] for x in self.events),
                    baseline_overcommit_events=counts['baseline_overcommit'],
                    abort_reason=self.abort_reason)


def load_trace(a):
    data=json.loads(a.trace.read_text())
    if data.get('schema') != 1: raise ValueError('Unsupported trace schema')
    rows=data['agents']
    if not rows or [r['agent'] for r in rows]!=list(range(len(rows))): raise ValueError('Invalid agent IDs')
    arrivals=[r['arrival_s'] for r in rows]
    if arrivals!=sorted(arrivals) or any(not math.isfinite(t) or t<0 for t in arrivals): raise ValueError('Invalid arrivals')
    for r in rows:
        ls=r['lengths']; pr=r['predict']; delay=r['tool_delay']
        if not ls or ls!=sorted(ls) or any(type(x) is not int or x<1 for x in ls) or type(pr) is not int or pr<1 or not math.isfinite(delay) or delay<0: raise ValueError('Invalid step spec')
        if len(r['tokens'])!=max(ls) or any(type(x) is not int or x<0 for x in r['tokens']): raise ValueError('Invalid prompt tokens')
        if max(ls)+pr>a.per_slot or max(ls)+pr>a.budget: raise ValueError('Trace request exceeds declared capacity')
    tr=TraceSource([r['tokens'] for r in rows],[r['lengths'] for r in rows],[r['kind'] for r in rows],arrivals,[r['predict'] for r in rows],[r['tool_delay'] for r in rows],a.fault_agent,a.fault_step,a.per_slot)
    return tr,max((lcp(x,y) for x,y in itertools.combinations(tr._prompts,2)),default=0)


class NativeScheduler(Scheduler):
    """Request FIFO with native slot selection; optional FIFO lifecycle cap.
    No explicit reservation, affinity, save, or completion erase. Only one
    request per agent in flight; tool waits hold lifecycle admission, not a request permit.
    """
    async def run(self):
        requests=asyncio.Semaphore(self.a.inflight)
        admission=asyncio.Semaphore(self.a.active_limit if self.a.policy=='native-fixed' else len(self.agents))
        active=0; running=0
        self.record('start',policy=self.a.policy)
        async def execute(ag):
            nonlocal active,running
            await asyncio.sleep(max(0,ag.arrival-self.now()))
            self.record('arrival',ag)
            async with admission:
                if self.abort_reason:
                    ag.state=State.ABORTED; ag.finish=self.now(); ag.failure=self.abort_reason; return
                ag.first_admit=self.now(); active+=1; self.peak_residents=max(self.peak_residents,active)
                self.record('admit',ag)
                try:
                    while self.trace.has_next(ag.i,ag.done):
                        step=self.trace.reveal(ag.i,ag.done); ready=self.now()
                        async with requests:
                            if self.abort_reason:
                                ag.state=State.ABORTED; ag.failure=self.abort_reason; break
                            dispatch=self.now(); running+=1; self.peak_running=max(self.peak_running,running)
                            try: outcome=await self.backend.request(None,step)
                            finally: running-=1
                        result=outcome.response; t=result.get('timings',{}) or {}
                        row=dict(agent=ag.i,kind=ag.kind,step=ag.done+1,input_tokens=len(step.tokens),status=outcome.status,assigned_slot=None,slot_id=result.get('id_slot'),demand=step.demand,requested_generation=step.predict,reserved_at_dispatch=None,prefix_reused=t.get('cache_n'),prefill_tokens=t.get('prompt_n'),tokens_cached=result.get('tokens_cached'),generated=result.get('tokens_predicted'),prefill_ms=t.get('prompt_ms'),decode_ms=t.get('predicted_ms'),decode_tps=t.get('predicted_per_second'),client_queue_ms=(dispatch-ready)*1000,request_ms=outcome.elapsed_ms,ready_t_s=ready,dispatch_t_s=dispatch,finish_t_s=self.now(),ttft_client_ms=outcome.ttft_ms,error=outcome.error)
                        self.requests.append(row); self.raw.append(dict(row=row,response=result,error=outcome.error))
                        self.stream_events.extend(dict(agent=ag.i,step=ag.done+1,slot_id=row['slot_id'],**c) for c in outcome.chunks)
                        if outcome.status!='ok':
                            ag.state=State.FAILED; ag.failure=str(outcome.error)
                            if not outcome.acknowledged_failure: self.abort_reason=f'Ambiguous native request: {outcome.status}'
                            break
                        ag.done+=1
                        if self.trace.has_next(ag.i,ag.done):
                            delay=self.trace.tool_delay(ag.i,ag.done); ag.tool_wait+=delay; await asyncio.sleep(delay)
                    else: ag.state=State.COMPLETED
                finally:
                    active-=1; ag.finish=self.now(); self.record('finish',ag,status=ag.state.value)
        await asyncio.gather(*(execute(ag) for ag in self.agents))
        self.elapsed=self.now(); self.record('end',abort_reason=self.abort_reason)
        return self.elapsed
    def summary(self):
        out=super().summary()
        for k in ('peak_reserved_estimate','final_reserved_estimate','final_free_slots','quarantined_slots'):
            out[k]=None # Native slots are not exclusively owned or tracked.
        return out



def get_metrics(url):
    from urllib.request import urlopen
    with urlopen(url + '/metrics', timeout=30) as r:
        return r.read().decode()


async def real_main(a):
    if a.out.exists():
        raise SystemExit('Use a new --out directory.')
    if not a.state_dir.is_dir():
        raise SystemExit('--state-dir must already exist and match server --slot-save-path.')
    if a.server_log and not a.server_log.is_file():
        raise SystemExit('Server log not found.')
    backend = LlamaBackend(a)
    slots = await backend.slots()
    if (not isinstance(slots, list) or len(slots) != a.slots or
            len({s.get('id') for s in slots}) != a.slots or
            any(type(s.get('id')) is not int or s.get('is_processing') is not False or
                s.get('n_ctx', 0) < a.per_slot for s in slots)):
        raise SystemExit('Expected configured number of idle slots and n_ctx >= --per-slot. Check server flags.')
    # Host cache / physical pool are not inferred from /slots. These must be
    # checked against startup flags/logs. An exclusive server is required.
    for s in slots:
        await backend.erase(s['id'])
    trace, overlap = await asyncio.to_thread(load_trace, a) if a.trace else await asyncio.to_thread(build_trace, a)
    warm = await asyncio.to_thread(api, a.url, '/completion', {
        'prompt':'Warmup: count from one.', 'n_predict':a.warmup_predict,
        'ignore_eos':True, 'cache_prompt':True, 'temperature':0, 'stream':False})
    if warm.get('tokens_predicted') != a.warmup_predict or warm.get('truncated'):
        raise SystemExit('Warmup did not complete normally.')
    for s in slots:
        await backend.erase(s['id'])
    slots = await backend.slots()
    if any(s.get('is_processing') is not False for s in slots):
        raise SystemExit('Server still busy after warmup/erase.')
    a.out.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}
    config.update(max_initial_pairwise_lcp_tokens=overlap,
                  workload='controlled nested source-token prefixes, simulated tool delays; no generated-output feedback',
                  trace_sha256=hashlib.sha256(a.trace.read_bytes()).hexdigest() if a.trace else None,
                  arrival_note='arrival rate 0: simultaneous; positive: exponential interarrivals after first arrival at t=0',
                  policy_note='resident ready first; suspended-ready before new; long-tool-wait victims first; forced idle-resident eviction only if no inference running and resident requests blocked',
                  reservation_note='logical conservative high-water estimate per resident; dynamic sees only current request; released on acknowledged erase; no claim of physical VRAM reclamation',
                  runtime_requirements='exclusive local server; actual -c, -np, per-slot limit match CLI; --kv-unified --no-context-shift host cache as specified by experiment manifest; --no-cache-idle-slots --slot-save-path pointing at state-dir',
                  metric_notes='client operation wall durations include waiting and transport; not exact GPU migration time; request finish timestamp is coordinator-observed; GPU samples device-wide; cache_n is runtime-reported reuse')
    (a.out/'config.json').write_text(json.dumps(config,indent=2))
    (a.out/'trace.json').write_text(json.dumps(trace.describe(),indent=2))
    offset = a.server_log.stat().st_size if a.server_log else 0
    metrics_before = await asyncio.to_thread(get_metrics, a.url)
    before = gpu()
    stop, samples = threading.Event(), []
    with (a.out/'lifecycle.jsonl').open('w') as event_file:
        scheduler = (NativeScheduler if a.policy in ('native-fifo','native-fixed') else Scheduler)(a, trace, backend, [s['id'] for s in slots], event_file)
        def sample():
            while not stop.is_set():
                samples.append({'t_s':scheduler.now(), 'gpu':gpu(), **host(a.server_pid)})
                stop.wait(a.sample_interval)
        monitor = threading.Thread(target=sample, daemon=True)
        monitor.start()
        unexpected = None
        try:
            await scheduler.run()
        except Exception as exc:
            unexpected = repr(exc)
            scheduler.abort_reason = scheduler.abort_reason or unexpected
            scheduler.record('unexpected_scheduler_error', error=unexpected)
            # Wait for in-flight HTTP calls to return; do not claim ownership is
            # safe after an internal error. Retain state and require restart.
            if scheduler.running:
                await asyncio.gather(*scheduler.running, return_exceptions=True)
            scheduler.elapsed = scheduler.now()
        finally:
            stop.set()
            monitor.join()
    try:
        after_slots = await backend.slots()
    except Exception as exc:
        after_slots = {'error': repr(exc)}
    try:
        metrics_after = await asyncio.to_thread(get_metrics, a.url)
    except Exception as exc:
        metrics_after = {'error':repr(exc)}
    after = gpu()
    summary = scheduler.summary()
    summary['host_cache_mib_label']=a.host_cache_mib
    summary['trace_sha256']=config['trace_sha256']
    summary['expected_output_tokens']=sum(x['predict']*len(x['lengths']) for x in trace.describe())
    summary['successful_output_tokens']=sum(r['generated'] or 0 for r in scheduler.requests if r['status']=='ok')
    summary['all_reported_output_tokens']=sum(r['generated'] or 0 for r in scheduler.requests)
    summary['output_length_mismatches']=sum(r['status']=='short_generation' for r in scheduler.requests)
    groups=[]
    for kind in sorted(set(trace.kinds)):
        for pred in sorted({x['predict'] for x in trace.describe() if x['kind']==kind}):
            ids={x['agent'] for x in trace.describe() if x['kind']==kind and x['predict']==pred}
            ts=[x for x in scheduler.task_rows() if x['agent'] in ids]; done=[x for x in ts if x['status']=='completed']
            groups.append(dict(kind=kind,predict=pred,agents=len(ts),completed=len(done),completion_rate=len(done)/len(ts),p50_jct_s=pct([x['latency_s'] for x in done],.5),p95_jct_s=pct([x['latency_s'] for x in done],.95),p95_admission_wait_s=pct([x['admission_wait_s'] for x in done],.95),suspensions=sum(x['suspensions'] for x in ts)))
    write_csv(a.out/'by_type.csv',groups)
    if unexpected:
        summary['unexpected_scheduler_error'] = unexpected
    else:
        summary['unexpected_scheduler_error'] = None
    summary['vram_before_mib'], summary['vram_after_mib'] = before[0], after[0]
    summary['gpu_samples'] = len(samples)
    vram = [s['gpu'][0] for s in samples if s['gpu'][0] is not None]
    summary['vram_peak_sampled_mib'] = max(vram, default=None)
    summary['server_rss_peak_mib'] = max((s['server_rss_mib'] for s in samples if s['server_rss_mib'] is not None), default=None)
    summary['host_available_min_mib'] = min((s['host_available_mib'] for s in samples if s['host_available_mib'] is not None), default=None)
    for j,key in enumerate(GPU_KEYS):
        summary['mean_'+key] = mean([s['gpu'][j] for s in samples])
    summary['cache_log_candidate_lines'] = capture_log(a.server_log, offset, a.out)
    (a.out/'clock_anchor.json').write_text(json.dumps({'wall_s':scheduler.wall0,'mono_s':scheduler.t0}))
    write_csv(a.out/'resources.csv',[{'t_s':s['t_s'], **dict(zip(GPU_KEYS,s['gpu'])), **{k:v for k,v in s.items() if k not in ('gpu','t_s')}} for s in samples])
    write_csv(a.out/'requests.csv', sorted(scheduler.requests,key=lambda r:(r['agent'],r['step'])))
    write_csv(a.out/'tasks.csv', scheduler.task_rows())
    write_csv(a.out/'summary.csv', [summary])
    with (a.out/'stream_events.jsonl').open('w') as f:
        for e in sorted(scheduler.stream_events, key=lambda x:x['mono_s']):
            f.write(json.dumps(e)+'\n')
    (a.out/'raw.json').write_text(json.dumps(dict(summary=summary, requests=scheduler.raw,
        gpu_samples=samples, slots_before=slots, slots_after=after_slots,
        metrics_before=metrics_before, metrics_after=metrics_after),indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    if scheduler.abort_reason:
        raise SystemExit('Scheduler failed closed. Inspect lifecycle.jsonl and restart server before retrying.')


class MockBackend:
    """Deterministic in-memory model for scheduler invariants, not llama.cpp performance."""
    def __init__(self, slots, budget, fault=None):
        self.memory = {s:0 for s in slots}
        self.busy = set()
        self.files = {}
        self.budget = budget
        self.fault = fault
        self.calls = 0
        self.peak_live = 0
        self.events = []

    def check(self):
        self.peak_live = max(self.peak_live,sum(self.memory.values()))
        assert sum(self.memory.values()) <= self.budget, 'Mock actual KV overflow'

    async def slots(self):
        return [{'id':s,'is_processing':s in self.busy} for s in self.memory]

    async def request(self, slot, step):
        assert slot not in self.busy
        self.busy.add(slot)
        self.calls += 1
        call = self.calls
        await asyncio.sleep(.001)
        if self.fault == 'http400' and call == 3:
            self.busy.remove(slot)
            return Outcome('http_400',error='injected acknowledged HTTP rejection',acknowledged_failure=True)
        if self.fault == 'transport' and call == 3:
            # The slot remains busy to model an unknown server outcome.
            return Outcome('transport_error',error='injected lost response')
        cached = min(self.memory[slot],len(step.tokens)-1)
        self.memory[slot] = step.demand - 1
        self.check()
        self.busy.remove(slot)
        self.events.append(('request',slot,step.demand))
        return Outcome('ok',{'id_slot':slot,'tokens_cached':step.demand-1,
            'tokens_predicted':step.predict,'timings':{'cache_n':cached,'prompt_n':len(step.tokens)-cached,
            'prompt_ms':1.,'predicted_ms':1.,'predicted_per_second':1000.}}, elapsed_ms=1.)

    async def save(self, slot, filename, reservation):
        assert slot not in self.busy
        n = self.memory[slot]
        assert 0 < n <= reservation
        if self.fault == 'save':
            raise RuntimeError('injected save failure')
        cp = Checkpoint(filename,n,n*36*1024,reservation)
        self.files[filename] = cp
        self.events.append(('save',slot,filename))
        return cp

    async def erase(self, slot):
        assert slot not in self.busy
        if self.fault == 'erase':
            raise RuntimeError('injected erase failure')
        n = self.memory[slot]
        self.memory[slot] = 0
        self.events.append(('erase',slot,n))
        return n

    async def restore(self, slot, cp):
        assert slot not in self.busy and self.memory[slot] == 0
        assert self.files[cp.filename] == cp
        if self.fault == 'restore':
            raise RuntimeError('injected restore failure')
        self.memory[slot] = cp.tokens
        self.check()
        self.events.append(('restore',slot,cp.filename))
        return cp.tokens

    def discard(self, cp):
        del self.files[cp.filename]


async def self_test():
    from types import SimpleNamespace
    def args(budget=32, slots=4, policy='dynamic', delay=0.001, min_wait=10):
        return SimpleNamespace(policy=policy, budget=budget, pool=budget, per_slot=32,
            active_limit=slots, inflight=slots, reserve_margin=0, static_bound=16,
            min_tool_wait=min_wait, arrival_rate=0, tool_delay=delay)
    def trace(lengths, a, fault_agent=None, arrivals=None):
        n=len(lengths)
        return TraceSource([[i+1]*max(x) for i,x in enumerate(lengths)],lengths,['short']*n,
            arrivals if arrivals is not None else [0.0]*n,1,a.tool_delay,fault_agent,2,a.per_slot)
    async def trial(name, a, lengths, fault=None, fault_agent=None, arrivals=None):
        tr=trace(lengths,a,fault_agent,arrivals)
        backend=MockBackend(range(a.active_limit),a.pool,fault)
        scheduler=Scheduler(a,tr,backend,range(a.active_limit))
        await asyncio.wait_for(scheduler.run(),timeout=10)
        result=scheduler.summary()
        print(name, json.dumps({k:result[k] for k in ('completed_agents','failed_agents','peak_reserved_estimate',
            'final_reserved_estimate','final_free_slots','suspensions','resumes','forced_progress_plans','quarantined_slots','abort_reason')}))
        assert result['peak_reserved_estimate'] <= a.budget
        return scheduler,backend,result
    # Four agents fill the pool at step 1; every step 2 needs more tokens.
    # A static policy would have waited at initial admission. Dynamic policy
    # must evict an idle resident and guarantee a dispatch after each plan.
    a=args()
    lengths=[[7,15,19]]*4
    s,b,r=await trial('growth/deadlock pressure',a,lengths)
    assert r['completed_agents']==4 and r['suspensions']>0 and r['forced_progress_plans']>0
    assert r['suspensions']==r['resumes'] and r['final_reserved_estimate']==0 and not b.files
    assert b.peak_live<=a.pool and not any(b.memory.values())
    # Proof that dynamic path does not call oracle_bound().
    tr=trace(lengths,a)
    def forbidden(*args): raise AssertionError('Dynamic policy accessed future context demand')
    tr.oracle_bound=forbidden
    s=Scheduler(a,tr,MockBackend(range(4),32),range(4))
    await asyncio.wait_for(s.run(),10)
    assert s.summary()['completed_agents']==4
    print('no-oracle access: PASS')
    # Long waiting victims may be evicted to admit other work, even when
    # there is no resident-ready growth request.
    a=args(budget=20,slots=2,delay=.02,min_wait=.005)
    s,b,r=await trial('tool-aware pressure',a,[[7,8],[7,8],[7,8]])
    assert r['completed_agents']==3 and r['suspensions']>0 and r['final_reserved_estimate']==0
    assert any(e['event']=='suspend' and e['remaining_tool_s']>0 for e in s.events)
    a=args(budget=32,slots=2)
    s,b,r=await trial('client-side oversize cleanup',a,[[7,8],[7,8],[7,8]],fault_agent=0)
    assert r['completed_agents']==2 and r['failed_agents']==1 and r['final_reserved_estimate']==0
    assert r['quarantined_slots']==0 and r['final_free_slots']==2 and r['attempted_requests']==5
    a=args(budget=32,slots=2)
    s,b,r=await trial('acknowledged HTTP error cleanup',a,[[7,8],[7,8],[7,8]],fault='http400')
    assert r['completed_agents']==2 and r['failed_agents']==1 and r['final_reserved_estimate']==0 and not r['abort_reason']
    s,b,r=await trial('ambiguous request fails closed',a,[[7,8],[7,8],[7,8]],fault='transport')
    assert r['quarantined_slots']==1 and r['final_reserved_estimate']>0 and r['abort_reason']
    a=args()
    for fault in ('save','restore','erase'):
        s,b,r=await trial(f'{fault} failure fails closed',a,lengths,fault=fault)
        assert r['quarantined_slots']>=1 and r['abort_reason'] and r['final_reserved_estimate']>0
    a=args(policy='static-bound')
    s,b,r=await trial('static bound baseline',a,[[3,7,15]]*4)
    assert r['completed_agents']==4 and r['suspensions']==0 and r['peak_reserved_estimate']==32
    a=args(policy='static-oracle')
    s,b,r=await trial('static oracle baseline',a,[[3,7,15],[4,6,10],[7,12,19]])
    assert r['completed_agents']==3 and r['suspensions']==0
    a=args(policy='fixed',slots=2)
    s,b,r=await trial('safe fixed baseline',a,[[3,7,10]]*4)
    assert r['completed_agents']==4 and r['suspensions']==0
    # Staggered arrival and a short/long mix, using only current request.
    a=args()
    s,b,r=await trial('staggered heterogeneous arrival',a,[[3,7,9],[7,15,25],[2,4,8],[8,18,27]],arrivals=[0,.002,.004,.006])
    assert r['completed_agents']==4 and r['final_reserved_estimate']==0
    print('ALL MOCK TESTS PASSED. No real llama.cpp/GPU integration was exercised.')


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace',type=Path,help='Immutable JSON trace including token IDs')
    p.add_argument('--host-cache-mib',type=int,default=0,help='Metadata; actual setting controlled by server')
    p.add_argument('--self-test',action='store_true',help='Run in-memory scheduler invariant tests, no server required')
    p.add_argument('--url',default='http://127.0.0.1:8080')
    p.add_argument('--repo',type=Path,default=Path('coding-repos/click'))
    p.add_argument('--agents',type=int,default=8)
    p.add_argument('--slots',type=int,default=16)
    p.add_argument('--pool',type=int,default=32768)
    p.add_argument('--budget','--token-budget',dest='budget',type=int)
    p.add_argument('--per-slot',type=int,default=8192,help='Actual configured per-slot bound, including output tokens')
    p.add_argument('--active-limit','--active-limits',dest='active_limit',type=int,help='Maximum resident agents; default slots')
    p.add_argument('--inflight',type=int,help='Concurrent LLM calls; default slots')
    p.add_argument('--policy',choices=['dynamic','static-bound','static-oracle','fixed','native-fifo','native-fixed'],default='dynamic')
    p.add_argument('--static-bound',type=int,help='Per-agent configured upper bound for static-bound policy')
    p.add_argument('--reserve-margin',type=int,default=0,help='Additional logical token safety margin per resident')
    p.add_argument('--lengths',type=int,nargs='+',default=[4096,4608,5120])
    p.add_argument('--medium-lengths',type=int,nargs='+')
    p.add_argument('--long-lengths',type=int,nargs='+')
    p.add_argument('--mix',type=float,nargs='+',help='Relative weights for configured short, medium, long types')
    p.add_argument('--kinds',choices=['short','medium','long'],nargs='+',help='Explicit kind sequence overrides random mix')
    p.add_argument('--arrival-rate',type=float,default=0.,help='Poisson arrivals per second; 0 means simultaneous')
    p.add_argument('--arrivals',type=float,nargs='+',help='Explicit nondecreasing arrival times relative to first arrival')
    p.add_argument('--predict',type=int,default=64)
    p.add_argument('--warmup-predict',type=int,default=8)
    p.add_argument('--tool-delay',type=float,default=1.)
    p.add_argument('--min-tool-wait',type=float,default=2.,help='Prefer offloading a tool-waiting resident only if predicted remaining wait >= this duration; forced progress may override')
    p.add_argument('--fault-agent',type=int,help='Inject oversized prompt into workload; reject locally before inference')
    p.add_argument('--fault-step',type=int,default=2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--stream',action='store_true')
    p.add_argument('--sample-interval',type=float,default=.25)
    p.add_argument('--server-log',type=Path)
    p.add_argument('--server-pid',type=int)
    p.add_argument('--state-dir',type=Path,help='Existing local directory identical to llama-server --slot-save-path')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.self_test:
        return a
    if a.trace:
        data=json.loads(a.trace.read_text()); a.agents=len(data['agents']); a.arrival_rate=data['arrival_rate']; a.tool_delay=data['tool_delay']; a.seed=data['seed']
    a.budget=a.pool if a.budget is None else a.budget
    a.active_limit=a.slots if a.active_limit is None else a.active_limit
    a.inflight=a.slots if a.inflight is None else a.inflight
    if a.state_dir is None or a.out is None:
        p.error('--state-dir and --out are required for real trials')
    if not (a.agents>0 and a.slots>0 and 0<a.budget<=a.pool and a.per_slot>0 and
            0<a.active_limit<=a.slots and 0<a.inflight<=a.slots and a.predict>0 and
            a.warmup_predict>0 and a.reserve_margin>=0 and all(math.isfinite(v) for v in (a.arrival_rate,a.tool_delay,a.min_tool_wait,a.sample_interval)) and
            a.arrival_rate>=0 and a.tool_delay>=0 and a.min_tool_wait>=0 and a.sample_interval>0):
        p.error('Invalid capacity, concurrency, or timing settings')
    for lengths in (a.lengths,a.medium_lengths,a.long_lengths):
        if lengths is not None and (min(lengths)<1 or lengths!=sorted(lengths)):
            p.error('Prompt lengths must be positive and nondecreasing')
    if a.arrivals is not None and (len(a.arrivals)!=a.agents or a.arrivals!=sorted(a.arrivals) or
            any(not math.isfinite(t) or t<0 for t in a.arrivals) or a.arrival_rate!=0):
        p.error('--arrivals requires N nonnegative sorted times and --arrival-rate 0')
    if a.kinds and a.mix:
        p.error('Choose explicit --kinds or --mix, not both')
    if a.policy=='static-bound' and (a.static_bound is None or not 0<a.static_bound<=min(a.budget,a.per_slot)):
        p.error('static-bound requires --static-bound <= budget and per-slot')
    if a.fault_agent is not None and (not 0<=a.fault_agent<a.agents or a.fault_step<1):
        p.error('Invalid fault injection agent/step')
    return a


if __name__=='__main__':
    args=parse_args()
    asyncio.run(self_test() if args.self_test else real_main(args))
