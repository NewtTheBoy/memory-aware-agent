# Memory-Aware Multi-Step Agent Serving on Resource-Constrained Devices

CSE 291A Research Project — University of California, San Diego

Author: Che Qian

## Overview

Multi-step LLM agents alternate between model inference and tool
execution. Their KV caches may remain in GPU memory even while
they are waiting for tools, limiting concurrency on devices with
restricted memory capacity.

This project characterizes memory bottlenecks in multi-step agent
serving and implements a lightweight external scheduler on top of
an unmodified llama.cpp inference server.

The project focuses on single-device serving rather than
distributed inference.

## System Design

The scheduler implements two complementary mechanisms:

### Agent-Aware Lifecycle Management

- Explicit slot ownership across an agent's model calls.
- KV cache reuse between consecutive calls.
- Explicit cache release when an agent completes.

### Dynamic Memory Management

- Incremental KV reservation based on current request demand.
- Selective suspension of agents waiting for tools.
- Explicit KV checkpoint save, erase, and restore.
- Progress handling for blocked resident agents.
- Reservation accounting and slot ownership invariants.
- Quarantine of slots with ambiguous state after failures.

The scheduler communicates with llama.cpp through its existing HTTP
inference and slot-management interfaces. No inference-engine
modifications are required.

## Repository Structure

| Path | Description |
| --- | --- |
| `coding_agent_feasibility/cse291a_eval/` | Final scheduler and evaluation framework |
| `coding_agent_feasibility/experiment_runner/` | Characterization runners and experiment configurations |
| `coding_agent_feasibility/phase2_rq1_*.py` | Capacity, cache interference, and scheduling experiments |
| `coding_agent_feasibility/dynamic/` | External GPU memory pressure experiments |
| `results/eval_unified_v2/` | Final evaluation data and workload traces |
| `results/phase2_*/` | Characterization experiment results |
| `results/log_evidence/` | Selected server log evidence |
| `llama-cpp-commit.txt` | Pinned llama.cpp revision |

Earlier Phase 1 experiments are retained for reference.

## Experimental Environment

The reported experiments were conducted using:

| Component | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB |
| Environment | Linux under WSL2 |
| Runtime | llama.cpp, build 11723 |
| Model | Qwen2.5-3B-Instruct-GGUF |
| Weight quantization | Q4_K_M |
| KV cache precision | FP16 |
| Python | 3.10+ recommended |
| Main evaluation KV pool | 32,768 tokens |
| Main evaluation reservation budget | 32,768 tokens |
| Slots | 16 |
| Per-slot context limit | 12,288 tokens |

The evaluation harness uses the Python standard library.
CUDA, a compatible NVIDIA driver, CMake, and a C++ compiler
are required to build and run the GPU inference backend.

## Setup

Clone the repository:

```bash
git clone https://github.com/NewtTheBoy/memory-aware-agent.git
cd memory-aware-agent

python3 -m venv .venv
source .venv/bin/activate
```

Clone and build the pinned llama.cpp revision:

```bash
git clone https://github.com/ggml-org/llama.cpp.git

git -C llama.cpp checkout "$(cat llama-cpp-commit.txt)"

cmake -S llama.cpp -B llama.cpp/build \
    -DGGML_CUDA=ON \
    -DCMAKE_BUILD_TYPE=Release

cmake --build llama.cpp/build \
    --config Release -j "$(nproc)"
```

The llama.cpp revision used in this project is:

```text
31288c9c66e59377f7788d920678a565bb89dd37
```

The model weights and third-party repositories are not included
in this repository.

Workload generation uses Python source code from the Click
repository. The committed workload traces contain the tokenized
inputs needed for the reported evaluation runs.

## Offline Validation

Run the scheduler's self-tests and evaluation tests before
starting GPU experiments:

```bash
E=coding_agent_feasibility/cse291a_eval

python "$E/phase2_eval_scheduler.py" --self-test
python "$E/test_evaluation.py"
```

These tests validate scheduler behavior using synthetic workloads
and mock interfaces. They do not replace GPU integration tests.

## Evaluation

The final evaluation compares the following policies:

| Policy | Description |
| --- | --- |
| Native FIFO | Native request-level scheduling |
| Native host cache | Native scheduling with an 8 GiB host prompt cache |
| Best fixed cap | Agent-aware lifecycle management with tuned fixed concurrency |
| Static bound | Conservative per-agent memory reservation |
| Static oracle | Reservation using known future peak demand |
| Dynamic | Incremental reservation and selective suspension |

The best fixed concurrency cap was selected using separate
development workloads and frozen before the main test runs.

### Workloads

| Workload | Agents | Arrival pattern | Tool wait |
| --- | --- | --- | --- |
| Light | 12 short agents | Sparse | 1 s |
| Moderate | 12 mixed agents | Medium load | 1 s |
| Busy | 12 mixed agents | High load | 1 s |
| Long-context | 12 mostly long agents | High load | 1 s |
| Mixed-output | 12 short agents with varied outputs | High load | 1 s |
| Slow-tool | Same agents and arrivals as Busy | High load | 10 s |
| Tool-heavy | 24 short agents | Simultaneous | 20 s |

These are controlled multi-step workloads constructed from real
source code, rather than autonomous agents solving coding tasks.

Each agent issues three model calls. Context length increases
across calls, and tool execution is represented by configurable
waiting intervals.

### Running the Main Evaluation

The repository includes the original test traces and frozen
baseline configuration.

To reproduce a main evaluation pass, use a new output directory:

```bash
E=coding_agent_feasibility/cse291a_eval
R=results/eval_unified_v2

python "$E/run_evaluation.py" \
    --stage test \
    --traces "$R/traces" \
    --out results/reproduction_test \
    --pool 32768 \
    --budget 32768 \
    --slots 16 \
    --per-slot 12288 \
    --tuning "$R/dev/tuning_frozen.json" \
    --include-oracle \
    --repeats 1
```

Use `--repeats 3` for repeated measurements and `--include-static`
to include the conservative static-bound policy.

Do not run multiple GPU experiments simultaneously. Stop any
existing llama.cpp server before starting a new experiment.

Use a fresh output directory for every evaluation invocation.
The original results should not be overwritten.

For additional experiment options, run:

```bash
python "$E/run_evaluation.py" --help
```

Detailed development instructions are available in
[`coding_agent_feasibility/cse291a_eval/README.md`](coding_agent_feasibility/cse291a_eval/README.md).

Note that the development README contains earlier experimental
configurations. The final paper evaluation uses the configuration
and frozen tuning file specified above.

## Experimental Data

The committed results include per-agent, per-request, resource,
lifecycle, and configuration records.

| File | Description |
| --- | --- |
| `tasks.csv` | Per-agent completion and latency measurements |
| `requests.csv` | Per-request inference measurements |
| `resources.csv` | Sampled GPU and host resource usage |
| `lifecycle.jsonl` | Scheduler lifecycle and reservation events |
| `summary.csv` | Per-run summary |
| `runs.csv` | Experiment matrix results and run status |
| `trace.json` | Workload metadata |
| `config.json` | Runtime and scheduler configuration |
| `status.json` | Run completion status |

The final evaluation is organized into:

- `dev/`: development experiments and baseline tuning.
- `test/`: main test runs.
- `test_repeats/`: additional repeated test runs.
- `test_repeats_t2_t4/`: additional repeated test runs.
- `test_static_bound/`: conservative reservation baseline.
- `test7/`: supplementary Tool-heavy experiment.
- `isolated/`: isolated-agent reference measurements.
- `growth/`: controlled context-growth validation.
- `paper_statistics/`: recomputed paper latency statistics.

Large runtime logs, model weights, temporary KV checkpoints,
and redundant raw diagnostic files are excluded.

Selected KV allocation failure messages are preserved in
`results/log_evidence/`.

## Recomputing JCT Statistics

The original experiment summaries use nearest-rank percentiles.

For the paper, standard sample medians, arithmetic means, and
maximum job completion times are recomputed directly from the
original task-level records.

Run:

```bash
python coding_agent_feasibility/cse291a_eval/recompute_jct.py \
    results/eval_unified_v2
```

This produces:

```text
results/eval_unified_v2/paper_statistics/
    jct_per_run.csv
    jct_aggregate.csv
    jct_comparison.csv
```

The analysis reports sample standard deviations across repeated
runs. Single-run configurations have no reported standard
deviation.

JCT includes final completion processing and cache release.
Latency comparisons use completed runs; completion counts must
also be considered when interpreting failed configurations.

Historical summaries are retained unchanged.

## Main Findings

The experiments identify several bottlenecks in request-level
serving:

- Logical KV capacity exhaustion as agent contexts grow.
- Cache interference when agents compete for inference slots.
- Unnecessary retention of completed agents' KV state.
- GPU underutilization when waiting agents occupy KV memory.

Agent-aware lifecycle management improves cache reuse and avoids
unnecessary retention of completed state.

Dynamic memory management provides workload-dependent benefits.
Its main advantage appears when long tool waits make KV capacity,
rather than computation, the concurrency bottleneck.

In the supplementary memory-limited workload, dynamic management
achieves approximately 1.91x the throughput of both static
peak-demand reservation and a workload-specific fixed concurrency
cap of ten.

## Limitations

- Experiments use one consumer GPU, one model, and one runtime.
- Tool execution delays are simulated and known to the scheduler.
- Serving performance is measured, not autonomous task quality.
- KV checkpoint movement introduces additional overhead.
- The scheduler manages logical KV capacity, not physical GPU
  memory allocation.
- Elastic KV pool resizing is not implemented.
- Repeated runs measure execution variability rather than
  generalization across workload seeds.

