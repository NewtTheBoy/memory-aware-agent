# Coding Agent Feasibility — v5 Grader + GPU-Memory Baseline

This is the existing 5-case Click **code investigation** pilot; no bug-fixing benchmark, model changes, scheduler changes, artificial waits, or ground-truth leakage. The v4 fork/join workflow, search/recovery, local Qwen 3B, and focused pytest remain unchanged.

## v5 grader: two *distinct* questions

- `implementation_localization_correct`: the agent actually selects and reads the reference source symbol, and names it correctly in its final answer. This is the **primary code navigation** metric. Matches in final text without a matching tool inspection do not count.
- `exact_localization_correct` (unchanged v4 metric): tool-selected source + final source/symbol + tool-selected and reported reference **test module** all match the evaluator's single exact reference. This is a deliberately narrow metric. An alternate test module that passes is **not automatically accepted** as equivalent.
- `focused_pytest_passed`: selected pytest module finished successfully; this *does not* prove test relevance, full regression correctness, or a patch fix.
- Separate counts remain for `source_correct`, `symbol_correct`, `inspected_symbol_correct`, and strict `test_correct`.

For the previously supplied v4 terminal output: implementation/source/symbol/inspection = 5/5, strict test-module match = 3/5, focused pytest pass = 5/5. Do not present this as 5/5 semantic task success. The `usage_formatter` test selection especially needs a source-level relevance check before granting an alternative as equivalent.

### Regrade the previous v4 JSON (no new LLM run)

```bash
python coding_agent_feasibility/regrade_results.py \
  --input results/coding_agent_correctness_all_v4.json \
  --out results/coding_agent_correctness_all_v4_regraded_v5.json
```

### Local unit tests

```bash
python -m unittest discover -s coding_agent_feasibility -p 'test_*.py' -v
```

## First memory characterization: observe before modifying scheduling

**Prerequisites:** keep your llama.cpp server running and `nvidia-smi` working from this shell (WSL/Linux). This profiler does **not** restart the server. Keep the exact server flags, model, other GPU work, and agent CLI settings recorded in your experiment notes.

Run the same five cases with continuous whole-GPU sampling and save a **new** v5 execution trace (needed for wall-clock alignment):

```bash
python coding_agent_feasibility/profile_gpu_memory.py \
  --out results/coding_memory_baseline_v5.csv \
  --interval-ms 250 \
  -- python coding_agent_feasibility/coding_agent_correctness_5.py \
     --max-inflight-llm 2 \
     --max-followups 1 \
     --out results/coding_agent_correctness_all_v5.json
```

- `results/coding_memory_baseline_v5.csv`: GPU memory used/free and utilization with UTC timestamps.
- `results/coding_memory_baseline_v5.meta.json`: sampling details, GPU model, workload exit code, pre-run memory baseline.
- `results/coding_agent_correctness_all_v5.json`: tool + LLM event timestamps (`start_wall_epoch_s`, `end_wall_epoch_s`) and per-case wall timestamps. Each LLM event also includes `usage` token counts returned by llama.cpp when provided.

Summarize time-aligned device observations:

```bash
python coding_agent_feasibility/summarize_memory.py \
  --trace results/coding_agent_correctness_all_v5.json \
  --samples results/coding_memory_baseline_v5.csv
```

## Important interpretation limits

This is a **single-agent-at-a-time five-case baseline**. `--max-inflight-llm 2` permits requests within a case to overlap on the client, but does not ensure GPU-level execution concurrency; the server's `-np` and KV pool configuration govern that. You must check actual server logs before drawing conclusions about residency or parallel execution.

`nvidia-smi memory.used` measures **whole-device allocated memory**, including model weights, CUDA allocations, other processes and any preallocated KV pool. It is **not** per-request KV usage. A flat MiB trace may simply mean llama.cpp preallocated its KV pool; it does not mean the model has no changing active-context state. Utilization is sampled and may miss short prefill/decode spikes. This probe characterizes workload timelines and aggregate GPU behavior; to study KV allocation policies directly, add llama.cpp KV metrics/log instrumentation after establishing this baseline.

Do not compare v4 and v5 results as a scheduler speedup; they run the same scheduler and may vary due to inference and measurement overhead. Do not optimize the agent search workflow until the memory pressure is actually characterized.

## v6 — Load the 30-case design without changing the agent

This package adds `coding_agent_feasibility/cases_30.json` and optional CLI flag
`--cases-file`. It does not change the agent's reasoning, tool calling,
source/test branches, grading definitions, or GPU sampling. Without the flag,
the original **five** cases are still the default. The 30 cases are **sequential**,
not 30 concurrently scheduled agent tasks. Their tested difficulty and
correctness are not yet established.

From the `memory-aware-agent` project root, with llama.cpp running:

```bash
# Smoke-test two of the new cases first
python coding_agent_feasibility/coding_agent_correctness_5.py \
  --cases-file coding_agent_feasibility/cases_30.json \
  --cases context_invoke path_type_convert \
  --max-inflight-llm 2 --max-followups 1 \
  --out results/coding_cases_2_smoke_v6.json

# Then run all 30 cases sequentially
python coding_agent_feasibility/coding_agent_correctness_5.py \
  --cases-file coding_agent_feasibility/cases_30.json \
  --max-inflight-llm 2 --max-followups 1 \
  --out results/coding_cases_30_v6.json

# If desired, collect a whole-GPU memory trace concurrently with the run
python coding_agent_feasibility/profile_gpu_memory.py \
  --out results/coding_cases_30_memory_v6.csv --interval-ms 250 \
  -- python coding_agent_feasibility/coding_agent_correctness_5.py \
     --cases-file coding_agent_feasibility/cases_30.json \
     --max-inflight-llm 2 --max-followups 1 \
     --out results/coding_cases_30_profiled_v6.json

python coding_agent_feasibility/summarize_memory.py \
  --trace results/coding_cases_30_profiled_v6.json \
  --samples results/coding_cases_30_memory_v6.csv
```

The JSON file includes evaluator-only `expected_*` fields. The runner sends
only the natural-language `question` to the LLM. It checks the pinned Click
commit before running to avoid silently comparing different repository code.
A focused pytest pass does not itself prove the test module is relevant.

## v7 heterogeneous investigation pilot (new)

The v6 `cases_30.json` stays **unchanged**. The new file
`cases_30_diverse_v7.json` preserves all 30 IDs, original questions and strict
implementation/test labels, but adds a public `investigation_profile` task
requirement. This is a *different workload* from v6, so measure it rather than
assuming identical execution time or accuracy.

Profiles:

| Profile | Cases | Investigation required |
| --- | ---: | --- |
| `basic` | 10 | Original source/symbol/test localization |
| `test_evidence` | 7 | Also read real test-function excerpts and assess evidence |
| `call_trace` | 7 | Also follow a real direct source-level call to a helper, if found |
| `deep` | 6 | Both test-function inspection and direct-call helper trace |

Unlike v6, zero-result literal searches use a **question-based lexical ranking**
over actual repository files and function names, followed by the full filename
allowlist. This ranking is not a semantic search engine and cannot guarantee
correct localization. Source indexes now show a bounded detailed preview but
allow selecting **every** actual symbol, including functions below the preview
cutoff. Gold labels never enter navigation prompts or retrieval ranking.

No artificial tool sleep, fake tests, or arbitrary shell commands were added.
All tasks still use the same pinned Click source and real pytest. The A/B source
and test branches can run concurrently; the 30 cases still run **sequentially**.

### Installation

Back up local changes before replacing the existing driver. Unzip this bundle
from the `memory-aware-agent` repository root:

```sh
unzip -o coding_agent_diverse_workload_v7.zip -d .
```

### Offline validation

```sh
python -m unittest discover -s coding_agent_feasibility -p 'test_*.py'
```

### First smoke test (2 task types)

Ensure llama.cpp is available at `http://127.0.0.1:8080/v1` and Click checkout
is at the pinned commit before running:

```sh
python coding_agent_feasibility/coding_agent_correctness_5.py \
  --cases-file coding_agent_feasibility/cases_30_diverse_v7.json \
  --cases context_forward context_invoke \
  --max-inflight-llm 2 --max-followups 1 \
  --out results/coding_cases_smoke_v7.json
```

### Full sequential characterization

```sh
python coding_agent_feasibility/coding_agent_correctness_5.py \
  --cases-file coding_agent_feasibility/cases_30_diverse_v7.json \
  --max-inflight-llm 2 --max-followups 1 \
  --out results/coding_cases_30_v7.json

python coding_agent_feasibility/summarize_workload_v7.py \
  --trace results/coding_cases_30_v7.json
```

You can also run `profile_gpu_memory.py` around this command, as before.

The new `required_evidence_steps_complete` is **procedural** only: it says
whether requested helper/test inspection steps happened (or no direct helper
was found). It is *not* semantic correctness. Keep
`implementation_localization_correct`, exact test-file match and focused pytest
pass separate. The `prompt_max` report is the largest **single-request prompt**;
`prompt_sum` is cumulative over requests and **not** simultaneous KV occupancy.

After profiling, verify real spread in LLM calls, per-request prompt sizes,
latency and evidence-step counts before choosing concurrency experiments.

### v7.1 Call Trace helper selection fix

For the `call_trace` and `deep` profiles, `A3C` returns actual AST-derived
direct call candidates. The primary symbol is explicitly excluded. `A3H`
selects a **path+symbol pair** from that allowlist. If the selection is
invalid (including a self-reference or malformed JSON), the runtime gives
the model one correction opportunity at `A3HR1`; a valid choice then triggers
`A3R` to read that helper. If both choices are invalid, no helper is read and
`related_helper` remains null, so `required_evidence_steps_complete` is false
when candidates existed. No expected benchmark labels are sent to the agent.

Run regression tests from the project root:

```bash
python -m unittest discover -s coding_agent_feasibility -p 'test_*.py'
```

This is a targeted Call Trace fix only; datasets, answer grading, and task
selection are unchanged.

## v8: fixed-GPU-budget, task-level concurrency pilot

**Do not change v7.1's original `coding_agent_correctness_5.py`.** The new
`run_memory_concurrency.py` imports that exact `CodingPilot` and grader, then
runs *complete* agent tasks concurrently. Two separate, crucial limits:

- `--max-tasks`: maximum simultaneously executing **entire agents** (each may
  independently fork source/test branches, run real pytest, and inspect code).
- `--max-inflight-llm`: ONE **global** semaphore shared across all agents, not
  a per-agent limit. Hold it fixed for a clean task-concurrency sweep.

The first experiment is **FIFO-ish admission with fixed concurrency**, not a
memory-aware scheduler. The external llama.cpp server continues to perform
request scheduling and KV management. Instrumenting / controlling server KV
residency is a later step. This experiment cannot establish that a new memory
allocation policy has improved throughput.

### First: keep one llama.cpp configuration for every run

The earlier successful two-slot configuration is an example (do **not** launch
another copy if port 8080 already has a running server):

```sh
./build/bin/llama-server \
  -hf Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M -ngl 99 \
  -c 16384 -np 2 --kv-unified --kv-unified-per-slot 16384 \
  --cache-ram 0 --metrics -cb \
  --host 127.0.0.1 --port 8080
```

Use the **same model**, number of server slots (`-np`), total `-c`, fixed GPU
budget, batch settings, and unrelated GPU workload across comparisons. Confirm
server slot count/capacities with:

```sh
python -c 'import json,urllib.request; s=json.load(urllib.request.urlopen("http://127.0.0.1:8080/slots")); print([(x.get("id"),x.get("n_ctx")) for x in s])'
```

The repo is required to be the pinned Click commit. To keep workload mix fixed,
compare the **same case subset** for every max-tasks value.

### Install and test

From project root, extract using Python (no need to install `unzip`):

```sh
python -m zipfile -e coding_agent_memory_concurrency_v8.zip .
python -m unittest discover -s coding_agent_feasibility -p 'test_*.py'
```

### Small smoke run: four profiles at task-concurrency 2

```sh
python coding_agent_feasibility/run_memory_concurrency.py \
  --cases-file coding_agent_feasibility/cases_30_diverse_v7.json \
  --cases group_resolution context_invoke context_forward runner_isolation \
  --max-tasks 2 --max-inflight-llm 2 --max-followups 1 \
  --slots-out results/slots_smoke_c2.jsonl \
  --out results/memory_smoke_c2.json
```

The JSON summary must show `observed_peak_active_tasks` up to 2, and `observed_peak_client_inflight_llm` up to 2, if actual calls overlap. It is
possible to see fewer due to timing and scheduling. The runner logs from
individual tasks may interleave; every case keeps its own events in the JSON.

### Memory + throughput sweep (fixed eight tasks, balanced across profiles)

`profile_gpu_memory.py` is the same whole-GPU NVIDIA sampler used in v5. It
runs the v8 agent runner as a subprocess and writes an aligned GPU CSV:

```sh
for c in 1 2 4; do
  python coding_agent_feasibility/profile_gpu_memory.py \
    --out "results/memory_c${c}.csv" --interval-ms 500 -- \
    python coding_agent_feasibility/run_memory_concurrency.py \
      --cases-file coding_agent_feasibility/cases_30_diverse_v7.json \
      --cases group_resolution cli_runner context_forward choice_error \
              context_invoke terminal_prompt runner_isolation file_type_convert \
      --max-tasks "$c" --max-inflight-llm 2 --max-followups 1 \
      --slots-out "results/slots_c${c}.jsonl" \
      --out "results/concurrency_c${c}.json"
done
```

Compare with:

```sh
python coding_agent_feasibility/summarize_memory_concurrency.py \
  --traces results/concurrency_c1.json results/concurrency_c2.json results/concurrency_c4.json \
  --gpu-csv results/memory_c1.csv results/memory_c2.csv results/memory_c4.csv
```

To reduce model variability, repeat each condition 2–3 times and report
median and variance of throughput. Before calling throughput a memory effect,
check task overlap, client-vs-server queue, server busy slots, and the memory
samples. For a more representative performance estimate later, use all 30
cases and consider multiple request arrival patterns.

### Outputs and interpretation

- `concurrency_cN.json`: full task-level traces, correctness, per-LLM usage,
  `llm_client_queue_p95_s`, client LLM overlap and completed/correct tasks/s.
  The correctness metric is **reference implementation localization**, not a
  verified program patch or a proof of semantic task success.
- `memory_cN.csv` and `.meta.json`: device-wide GPU usage/utilization sampled
  by `nvidia-smi` before and during a run. `memory.used` includes model weights,
  runtime allocations and possibly a *preallocated* KV pool; it does not
  measure the KV bytes occupied by any task.
- `slots_cN.jsonl`: optional `/slots` snapshots (busy slots, slot capacities,
  and any `n_past`-style fields exposed by your llama.cpp build). `n_ctx` is
  a **capacity**, not memory residency. The server endpoint is probed at the
  server **root** `/slots`, not the OpenAI-compatible `/v1/slots`.

**Important:** `llm_client_queue_p95_s` is time waiting for the global Python
semaphore; it does NOT measure server-side request queue time. LLM HTTP duration
is not exclusive GPU execution time. If the server preallocates KV memory,
`memory.used` may stay nearly flat even when request concurrency and active
KV occupancy change. To evaluate true memory-aware scheduling later, add
server-side KV token/cell accounting and controlled retain/evict/recompute.
