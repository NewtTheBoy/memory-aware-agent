# CSE291A unified evaluation harness

Run from the existing `~/projects/memory-aware-agent` root with `.venv` activated. Extract this directory under `coding_agent_feasibility/`. Original static and dynamic scripts remain unchanged. Standard library only; Python 3.10+ recommended. Exclusive local llama.cpp server; never run two GPU trials at once. Each output path must be new. All server starts use the same model, Q4_K_M weights, FP16 KV, 32,768 physical cells, 30,720 logical budget, 16 slots and 12,288 per-slot limit (the old 8192 bound cannot fit the long trace). Verify the actual allocation and per-slot cap in startup logs. Native/fixed policies intentionally do not enforce the logical budget, so overcommit is possible and must be counted. The dynamic/static policies enforce it.

## Quick start

```bash
E=coding_agent_feasibility/cse291a_eval
R=results/eval_unified_v1
python "$E/phase2_eval_scheduler.py" --self-test
python "$E/test_evaluation.py"
pgrep -a llama-server
# Stop your old server if one is listed before proceeding.
python "$E/bootstrap.py" --out "$R"
python "$E/run_evaluation.py" --stage smoke --traces "$R/pilot_traces" --out "$R/smoke"
python "$E/run_evaluation.py" --stage growth --traces "$R/pilot_traces" --out "$R/growth"
python "$E/run_evaluation.py" --stage dev --traces "$R/traces" --out "$R/dev" --caps 2 3 4 6 8 12
cat "$R/dev/tuning.json"
```

Required four-policy smoke test (already included above; do not repeat to the same output path) (4 mixed agents, includes both output lengths):

```bash
python "$E/run_evaluation.py" --stage smoke --traces "$R/pilot_traces" --out "$R/smoke"
```

After inspecting development and growth results, run the test suite with the frozen cap. One full pass prioritizes coverage; use three repeats if feasible. Do not retune on test traces.

```bash
python "$E/run_evaluation.py" --stage test --traces "$R/traces" --out "$R/test" --tuning "$R/dev/tuning.json" --include-oracle --repeats 1
python "$E/summarize_evaluation.py" --results "$R/test"
```

Optional isolated references (class-level normalized slowdown; not identical individual prompts):

```bash
python "$E/run_evaluation.py" --stage isolated --traces "$R/traces" --out "$R/isolated"
python "$E/summarize_evaluation.py" --results "$R/test" --isolated "$R/isolated"
```

## Design and interpretation

- Persist token IDs, arrival times, lengths, per-agent generated token target, tool delay, seed and corpus hash. Every policy reads the same trace bytes (SHA-256 logged). Trace preflight knows lengths only to reject invalid inputs; dynamic reservation sees the current request, not the final demand. Tool wait prediction uses the simulator's known remaining delay; do not claim real-world tool latency prediction.
- Short prompts 2048/2560/3072; medium 4096/4608/5120; long 8192/9216/10240. Both 64 and 512 output tokens independently of context type in balanced mixes; ignore EOS and validate reported output count, including timings.predicted_n when present. The controlled trace is not an autonomous coding agent and does not feed generated text into future prompts.
- First arrival is t=0, subsequent interarrival intervals exponential. Rate bands 0.25/0.8/1.5 times a measured six-agent mixed burst throughput. This is a reference service rate, not proof of saturation at any given rate. Test 2/3/5 share content and seed; 2 vs 3 varies arrival rate, 3 vs 5 varies tool delay. Distinct dev and test seeds; paired test cases intentionally reuse content.
- Development: homogeneous short, balanced, long-heavy. Tune the strong fixed-concurrency baseline (`fixed`: explicit affinity and completion erase, no token-budget cap or suspension) by maximum aggregate throughput among caps that complete all dev runs with exact output counts. Smaller cap wins exact ties. Native fixed at the tuned cap is optional, not independently tuned. Request FIFO uses native slot selection and no agent lifecycle cap. Native host-cache baseline uses request FIFO with host cache 8192 MiB and runtime default idle saving. Dynamic uses explicit save/erase/restore and host cache disabled. `static_bound` is optional, uses known per-agent 12288 bound rather than future trace knowledge. No elastic restart yet.
- Every run starts a fresh server. Matrix logs startup flags, result paths, run status, request/agent/resource/lifecycle traces. Failed runs remain in `runs.csv`; do not omit failed runs when reporting. Native baseline may leave cache in slots and no exclusive reservation accounting, so those fields are blank rather than zero. JCT percentiles are completed-only; report completion alongside them. No output count comparison based on aggregate throughput alone.
- `by_type.csv` and `fairness.csv` distinguish context class and generation length. P95 with a small subgroup is descriptive, not a stable tail estimate. Slowdown is blank until isolated references are measured. Repeated runs of the same trace test run-to-run noise, not workload-seed generalization.
- Offline tests were run against a mock backend and synthetic token IDs; real llama.cpp GPU integration, exact runtime flags and physical pressure effects have not been tested in the authoring environment. Inspect real growth validation before drawing conclusions. On ambiguous failures, dynamic scheduler fails closed; restart server before retrying. Existing WSL SM clock issue remains unresolved; do not use it as a causal explanation.

## v2 changes
Development also runs dynamic on all three traces; only fixed-cap rows enter tuning. Test supports `--include-oracle` (future-demand reference, not deployable). Smoke exits nonzero if any policy fails full completion/output checks. `fairness_context.csv` pools completed JCT by context class across repetitions and output profiles; report profile-level fairness too, and missing trial summaries separately. No admission watermark added; inspect development suspension/forced-progress counts before freezing policy. Calibration remains a reference rate, not verified saturation. Use a new suite and rerun development if rates are changed before test.
