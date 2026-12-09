# Phase 2: Memory-Aware Agent Serving Evaluation

This directory contains the final agent-aware scheduler,
controlled workload generator, evaluation harness, and
analysis tools for the CSE 291A research project.

See the [root README](../../README.md) for the project overview
and environment setup.

## Research Objectives

The evaluation investigates:

1. Logical KV capacity limitations and cache interference.
2. Agent-aware slot ownership and completion-time cache release.
3. Dynamic KV reservation under a bounded memory budget.
4. Selective suspension and restoration of waiting agents.
5. Throughput, job completion time, and resource utilization
   under heterogeneous multi-step workloads.

## Components

| File | Description |
| --- | --- |
| `phase2_eval_scheduler.py` | Scheduler and serving policies |
| `workload_generator.py` | Controlled tokenized workload generation |
| `bootstrap.py` | Calibration and workload preparation |
| `run_evaluation.py` | Experiment orchestration |
| `summarize_evaluation.py` | Original aggregation and slowdown analysis |
| `recompute_jct.py` | Final paper JCT statistics |
| `test_evaluation.py` | Offline evaluation tests |

The evaluation harness uses the Python standard library.
Python 3.10 or newer is recommended.

## Runtime Configuration

All experiments use the pinned llama.cpp revision recorded
in the repository root.

| Parameter | Main evaluation |
| --- | --- |
| Model | Qwen2.5-3B-Instruct-GGUF |
| Weight quantization | Q4_K_M |
| KV cache precision | FP16 |
| Physical KV pool | 32768 tokens |
| Logical reservation budget | 32768 tokens |
| Server slots | 16 |
| Per-slot context limit | 12288 tokens |

The original development and growth-validation experiments
used a logical reservation budget of 30720 tokens with the
same 32768-token physical pool.

The final main evaluation uses the full 32768-token budget.
Development results are preserved under their original
configurations.

The scheduler manages logical KV reservations within the
preallocated inference-server KV pool. It does not dynamically
resize physical GPU memory allocations.

## Serving Policies

| Policy | Mechanism |
| --- | --- |
| `request_fifo` | Native request-level slot selection |
| `native_host_cache` | Native scheduling with an 8192 MiB host prompt cache |
| `best_fixed` | Agent-aware lifecycle management with tuned fixed concurrency |
| `static_bound` | Conservative per-agent reservation bound |
| `static_oracle` | Reservation using known future peak demand |
| `dynamic` | Incremental reservation and selective suspension |

The fixed-concurrency baseline uses explicit agent-slot affinity
and completion-time cache release but does not enforce a
token-level reservation budget.

Static and dynamic reservation policies enforce the configured
logical memory budget.

Static oracle uses future workload demand and is an analytical
reference rather than a deployable online policy.

Dynamic reservation uses current request demand and does not
reserve according to an agent's future peak context length.

## Dynamic Scheduler

The dynamic scheduler implements:

- Explicit slot ownership.
- Incremental context reservation.
- Selective checkpointing of waiting agents.
- Cache erasure before releasing reservations.
- Restoration after acquiring sufficient memory and a slot.
- Forced progress handling for blocked resident agents.
- Conservative quarantine of ambiguous slot state.

Checkpointing uses the runtime's existing save, erase, and
restore interfaces.

Host prompt caching is disabled for the dynamic policy so that
explicit scheduler-managed checkpoints can be studied separately.

## Controlled Workloads

Each agent executes three inference calls separated by two
simulated tool waits.

The workload generator independently controls:

- Context length.
- Output token count.
- Agent arrival time.
- Tool waiting time.
- Workload composition.

Context profiles:

| Profile | Prompt lengths across three calls |
| --- | --- |
| Short | 2048 / 2560 / 3072 |
| Medium | 4096 / 4608 / 5120 |
| Long | 8192 / 9216 / 10240 |

Generated output targets include 64 and 512 tokens.

The workloads preserve token IDs, arrival times, request lengths,
generation targets, tool delays, and random seeds.

All policies within a comparison use the same workload trace.

These are controlled agent-serving workloads, not autonomous
coding agents. Generated text is not fed back into later prompts.

## Offline Validation

Run from the repository root:

```bash
E=coding_agent_feasibility/cse291a_eval

python "$E/phase2_eval_scheduler.py" --self-test
python "$E/test_evaluation.py"
```

The offline tests use synthetic workloads and mock interfaces.
GPU integration requires a working CUDA-enabled llama.cpp build.

## Reproduction

Activate the Python environment:

```bash
source .venv/bin/activate

E=coding_agent_feasibility/cse291a_eval
R=results/eval_unified_v2
```

The original evaluation traces and frozen baseline configuration
are included in the repository.

Use a new output directory for every reproduction experiment.
Do not overwrite the committed results.

Before launching an experiment, check that no unrelated
llama.cpp server is running:

```bash
pgrep -a llama-server
```

The evaluation harness starts a fresh server for each run.
Do not execute multiple GPU trials simultaneously.

### Development and Growth Validation

The original development procedure consists of:

1. Calibration of the reference service rate.
2. A small multi-policy smoke test.
3. A controlled context-growth validation.
4. Fixed-concurrency tuning on separate development traces.
5. Evaluation of the dynamic policy on development traces.

The original calibration traces, pilot traces, development
results, and growth-validation results are retained under
`results/eval_unified_v2/`.

The fixed-concurrency search considers caps:

```text
2, 3, 4, 6, 8, 12
```

The chosen cap maximizes aggregate completed-agent throughput
among configurations that complete every development workload
with exact output token counts.

Smaller caps break exact throughput ties.

The selected fixed cap is 3. It is frozen before the main
test evaluation.

Do not retune the baseline using test results.

### Main Evaluation

Run the main test workloads using the committed traces
and frozen tuning configuration:

```bash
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

Use `--repeats 3` for repeated measurements.

Use `--include-static` to include the conservative
static-bound policy.

The reported evaluation uses additional repetitions for
selected workloads rather than three repetitions of every
configuration.

### Supplementary Tool-Heavy Experiment

The supplementary workload contains 24 simultaneously arriving
short-context agents with 20-second tool waits.

It compares:

- Fixed concurrency cap 3.
- Workload-specific fixed concurrency cap 10.
- Static oracle.
- Dynamic reservation and suspension.

The original traces, configuration records, and measurements
are preserved in `t7_traces/`, `t7_calibration/`, `test7/`,
and `test_repeats/` under the evaluation results directory.

The fixed cap of 10 is a supplementary workload-specific
comparison, not a replacement for the development-tuned
baseline.

### Isolated References

Isolated-agent runs provide class-level reference execution
times for normalized slowdown analysis.

```bash
python "$E/run_evaluation.py" \
    --stage isolated \
    --traces "$R/traces" \
    --out results/reproduction_isolated
```

For additional runtime and experiment options:

```bash
python "$E/run_evaluation.py" --help
```

## Results Directory

The original results are stored in:

```text
results/eval_unified_v2/
```

Important subdirectories include:

| Directory | Contents |
| --- | --- |
| `calibration/` | Reference service-rate measurements |
| `pilot_traces/` | Smoke and growth-validation traces |
| `traces/` | Main development and test traces |
| `smoke/` | Multi-policy integration validation |
| `growth/` | Context-growth validation |
| `dev/` | Development and baseline tuning |
| `dev_dynamic_fullbudget/` | Dynamic development runs with full budget |
| `test/` | Main evaluation |
| `test_repeats/` | Additional repeated experiments |
| `test_repeats_t2_t4/` | Moderate and Long-context repetitions |
| `test_static_bound/` | Conservative static-bound comparisons |
| `isolated/` | Class-level isolated-agent references |
| `t7_traces/` | Tool-heavy workload traces |
| `t7_calibration/` | Tool-heavy calibration |
| `test7/` | Supplementary Tool-heavy evaluation |
| `paper_statistics/` | Recomputed paper JCT statistics |

## Measurement Records

| File | Contents |
| --- | --- |
| `tasks.csv` | Per-agent arrival, completion, JCT, and suspension data |
| `requests.csv` | Per-request inference timing and token measurements |
| `resources.csv` | Sampled GPU and host resource measurements |
| `lifecycle.jsonl` | Slot, reservation, and checkpoint events |
| `trace.json` | Workload metadata |
| `config.json` | Experiment configuration |
| `summary.csv` | Per-run metrics |
| `runs.csv` | Experiment matrix and run outcomes |
| `status.json` | Run status |

Failed and incomplete runs are retained in the experiment records.

Large raw diagnostic files and temporary KV checkpoints are
excluded from the repository.

Selected server log evidence is available in:

```text
results/log_evidence/
```

## Metrics and Analysis

### Throughput

Throughput measures completed agent tasks per second over the
experiment makespan.

Completion counts and output token validation must be considered
alongside throughput.

### Job Completion Time

JCT measures the interval between agent arrival and final
completion, including admission wait, inference, tool waits,
suspension, and completion-time cleanup where applicable.

The original summaries use nearest-rank percentiles.

The final paper uses standard sample medians, arithmetic means,
and maximum JCT values recomputed from task-level records.

Run:

```bash
python "$E/recompute_jct.py" "$R"
```

The script reads the original task records across the main,
repeated, static-bound, and Tool-heavy evaluation directories.

It produces:

```text
paper_statistics/jct_per_run.csv
paper_statistics/jct_aggregate.csv
paper_statistics/jct_comparison.csv
```

Cross-run variability is reported using sample standard deviation.
Single-run configurations have no standard deviation estimate.

Incomplete runs are preserved but excluded from full-completion
JCT comparisons.

The original per-run summaries remain unchanged.

### Slowdown

Normalized slowdown uses isolated-agent reference times matched
by context class, generation length, and tool delay.

The references are class-level averages, not measurements of
identical individual prompts.

Always interpret slowdown alongside completion rates.

### Memory and Resource Measurements

Logical reservation is distinct from physical GPU allocation.

Sampled VRAM includes model weights, runtime allocations,
preallocated KV memory, and other device allocations.

Checkpoint storage size is not equivalent to resident host
memory usage.

Native scheduling policies do not provide the same exclusive
agent reservation accounting as the memory-aware scheduler.
Unavailable reservation measurements should not be interpreted
as zero.

## Reproducibility Notes

- The committed traces preserve the workloads used in the
  reported evaluation.
- All policies within a comparison receive identical trace inputs.
- Repeated runs measure execution variability for the same trace.
- Development and test workloads use separate seeds.
- Runtime startup logs should be checked for actual KV capacity,
  slot count, and per-slot limits.
- Historical experiment metadata may contain paths from the
  original execution environment.
- Plotting scripts are not included in this repository.

## Limitations

- One inference runtime, one model, and one consumer GPU.
- Simulated tool waits with known remaining waiting time.
- No claim of real-world tool-latency prediction.
- No autonomous coding correctness evaluation in Phase 2.
- No distributed scheduling or cross-device KV movement.
- No elastic physical KV pool resizing.
- No guarantee of universal progress under arbitrary workloads
  or runtime failures.

