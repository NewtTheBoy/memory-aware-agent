# Phase 1: Coding Agent Feasibility and Memory Characterization

This directory contains the initial coding-agent feasibility
experiments and the subsequent memory characterization experiments
for the CSE 291A memory-aware agent serving project.

For the final memory-aware scheduler and controlled evaluation,
see [Phase 2 Evaluation](cse291a_eval/README.md).

For the overall project, see the [root README](../README.md).

## Objectives

Phase 1 investigates:

- Whether a small local language model can execute multi-step
  code investigation tasks.
- How agent tasks differ in prompt length, inference calls,
  tool usage, and execution time.
- How concurrent agents affect inference throughput and GPU usage.
- Which memory-related bottlenecks motivate agent-aware scheduling.

## Coding Agent Workload

The coding agent investigates the Click Python repository using
a local Qwen2.5-3B-Instruct model.

Each task may include:

- Source file and symbol localization.
- Source code inspection.
- Relevant test module localization.
- Test function inspection.
- Direct helper-call tracing.
- Focused pytest execution.

The agent performs code investigation rather than autonomous
bug fixing. It uses real repository files and real pytest
execution.

Evaluator-only reference labels are excluded from agent prompts
and retrieval ranking.

### Workload Datasets

| File | Description |
| --- | --- |
| `cases_30.json` | Original 30-case investigation workload |
| `cases_30_diverse_v7.json` | Heterogeneous 30-case investigation workload |

The heterogeneous workload contains four investigation profiles:

| Profile | Cases | Investigation requirements |
| --- | ---: | --- |
| `basic` | 10 | Source, symbol, and test localization |
| `test_evidence` | 7 | Additional test-function inspection |
| `call_trace` | 7 | Additional direct helper-call investigation |
| `deep` | 6 | Both test evidence and helper-call investigation |

These profiles introduce differences in agent workflow complexity
without artificial tool delays.

## Repository Components

| File | Purpose |
| --- | --- |
| `coding_agent_correctness_5.py` | Coding agent and correctness evaluator |
| `regrade_results.py` | Regrade existing agent execution traces |
| `profile_gpu_memory.py` | Whole-device GPU memory and utilization sampling |
| `summarize_memory.py` | Time-aligned GPU and agent trace analysis |
| `summarize_workload_v7.py` | Heterogeneous workload characterization |
| `run_memory_concurrency.py` | Concurrent agent execution |
| `run_memory_concurrency_fifo.py` | FIFO concurrency baseline |
| `summarize_memory_concurrency.py` | Concurrency experiment analysis |
| `phase2_rq1_*.py` | Subsequent memory characterization experiments |
| `experiment_runner/` | Experiment matrices and lifecycle ablations |
| `dynamic/` | External GPU memory pressure experiments |
| `cse291a_eval/` | Final scheduler and evaluation framework |

## Setup

Run all commands from the repository root.

Follow the root README to build the pinned llama.cpp revision
and configure the Python environment.

The coding agent requires a local Click repository checkout:

```bash
mkdir -p coding-repos

git clone https://github.com/pallets/click.git coding-repos/click

git -C coding-repos/click checkout \
    2247b35ea1c47c727d7a6e51fa280e12a863ff6
```

Install the dependencies required by the coding-agent driver
and the pinned Click test suite in the local Python environment.

Start a local llama.cpp server before executing the coding agent.

An example configuration for the early concurrency experiments is:

```bash
./llama.cpp/build/bin/llama-server \
    -hf Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M \
    -ngl 99 \
    -c 16384 \
    -np 2 \
    --kv-unified \
    --kv-unified-per-slot 16384 \
    --cache-ram 0 \
    --metrics -cb \
    --host 127.0.0.1 --port 8080
```

This is an early experimental configuration, not the final
Phase 2 evaluation configuration.

Verify actual slot capacities and KV allocation in the startup
logs. Do not start another server if one is already running.

## Offline Validation

```bash
python -m unittest discover \
    -s coding_agent_feasibility \
    -p 'test_*.py' -v
```

## Running the Coding Agent

Set the experiment directory:

```bash
A=coding_agent_feasibility
```

### Smoke Test

```bash
python "$A/coding_agent_correctness_5.py" \
    --cases-file "$A/cases_30_diverse_v7.json" \
    --cases context_forward context_invoke \
    --max-inflight-llm 2 \
    --max-followups 1 \
    --out results/reproduction_coding_smoke.json
```

### Full Sequential Workload

```bash
python "$A/coding_agent_correctness_5.py" \
    --cases-file "$A/cases_30_diverse_v7.json" \
    --max-inflight-llm 2 \
    --max-followups 1 \
    --out results/reproduction_coding_30.json
```

Summarize the resulting workload:

```bash
python "$A/summarize_workload_v7.py" \
    --trace results/reproduction_coding_30.json
```

The 30 tasks in this experiment execute sequentially.
Individual source and test investigation branches may overlap.

## Correctness Metrics

The evaluator distinguishes several independent outcomes:

- `implementation_localization_correct`: the agent selects and
  inspects the reference implementation symbol and identifies
  it correctly in its final answer.
- `exact_localization_correct`: strict matching of both the
  reference implementation and the reference test module.
- `focused_pytest_passed`: successful execution of the selected
  pytest module.
- `required_evidence_steps_complete`: procedural completion
  of the requested investigation steps.

These metrics must not be interpreted as verified bug-fixing
success or general semantic task correctness.

A passing pytest module does not independently establish that
the selected test is relevant to the investigation.

## GPU Memory Profiling

Collect device-wide GPU measurements alongside agent execution:

```bash
python "$A/profile_gpu_memory.py" \
    --out results/reproduction_coding_memory.csv \
    --interval-ms 250 \
    -- python "$A/coding_agent_correctness_5.py" \
       --cases-file "$A/cases_30_diverse_v7.json" \
       --max-inflight-llm 2 \
       --max-followups 1 \
       --out results/reproduction_coding_profiled.json
```

Analyze time-aligned measurements:

```bash
python "$A/summarize_memory.py" \
    --trace results/reproduction_coding_profiled.json \
    --samples results/reproduction_coding_memory.csv
```

GPU memory measurements include model weights, CUDA allocations,
preallocated KV memory, and other GPU processes.

They do not directly measure per-agent KV occupancy.

## Task-Level Concurrency

The early concurrency runner executes complete coding-agent
tasks concurrently while keeping the inference backend unchanged.

Two independent limits control execution:

- `--max-tasks`: maximum concurrent agent tasks.
- `--max-inflight-llm`: global client-side LLM request limit
  shared by all agents.

The following sweep uses the same eight tasks across three
concurrency configurations:

```bash
for c in 1 2 4; do
    python "$A/profile_gpu_memory.py" \
        --out "results/reproduction_memory_c${c}.csv" \
        --interval-ms 500 -- \
        python "$A/run_memory_concurrency.py" \
        --cases-file "$A/cases_30_diverse_v7.json" \
        --cases group_resolution cli_runner \
                context_forward choice_error \
                context_invoke terminal_prompt \
                runner_isolation file_type_convert \
        --max-tasks "$c" \
        --max-inflight-llm 2 \
        --max-followups 1 \
        --slots-out "results/reproduction_slots_c${c}.jsonl" \
        --out "results/reproduction_concurrency_c${c}.json"
done
```

Keep the model, server configuration, workload mix, and GPU
environment fixed across conditions.

The original concurrency runner is a fixed-concurrency baseline,
not the final memory-aware scheduler.

## Interpretation and Limitations

- Client-side concurrency does not guarantee concurrent GPU
  execution.
- Client semaphore wait is not server-side queueing latency.
- HTTP request duration is not exclusive GPU execution time.
- Cumulative prompt tokens are not simultaneous KV occupancy.
- Slot context capacity is not current slot memory residency.
- Flat GPU memory usage may reflect a preallocated KV pool.

These limitations motivate the controlled characterization
experiments and explicit KV reservation accounting used in
Phase 2.

## Transition to Phase 2

The initial coding-agent experiments establish a realistic
multi-step workload structure.

Phase 2 uses controlled, tokenized workloads to independently
vary context length, generated output length, arrival rate,
tool waiting time, and memory pressure.

The final evaluation focuses on serving performance and memory
management rather than coding-agent task correctness.

See [Phase 2 Evaluation](cse291a_eval/README.md) for the final
scheduler, baselines, experimental configuration, and
reproduction instructions.
