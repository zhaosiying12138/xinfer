# Real-Time Graph-Theoretic VLA Scheduler

English | [简体中文](realtime_scheduler.zh-CN.md)

XInfer includes a real-time, graph-theoretic scheduler (`DAG-RTOS`) for single-accelerator (NVIDIA CUDA GPU and Huawei Ascend 950DT NPU), single-model, multi-robot Vision-Language-Action (VLA) serving.
All latency, jitter, and fleet-capacity improvements are achieved purely at the scheduling, dispatch, and runtime orchestration layers with **zero modifications to `xinfer/ops/`** beyond Layer 1/2 operator work (zero scheduler-specific operator edits).

## 1. Motivation and Real-Time Problem Formulation

In Real-Time Chunking (RTC) robotics serving [Zhang et al., 2026], each robot $k \in \{1, \dots, R\}$ streams multi-camera observations periodically (e.g., 180 ms RTC cadence with a 150 ms response budget) and emits a real-time job $J_i = (r_i, D_i, d_i)$, where $r_i$ is the release time, $D_i$ is the relative response budget, and $d_i = r_i + D_i$ is the absolute deadline. Completing inference at finish time $f_i$ yields end-to-end response time $R_i = f_i - r_i$; meeting $R_i \le D_i$ prevents local action-buffer underflow on the robot.

When a single GPU (NVIDIA RTX 5090, SM120, 170 SMs) serves $R$ robots concurrently, work-conserving stage-level FIFO dispatch suffers from three structural tail-latency pathologies:

1. **Asymmetric cross-stage GPU interference.** Launching upstream compute stages (`vision`, `prefill`) concurrently with the latency-critical sink stage (`action`) induces severe SM, L2, and HBM contention on SM120. Calibrated measurements show that concurrent `action || prefill` stretches `action` execution by $\alpha = 1.78\times$ (`9.22 ms` vs. `5.18 ms`) on `wall-oss-1.0-nano` (MXFP8), $\alpha = 2.65\times$ (`13.73 ms` vs. `5.19 ms`) on `wall-oss-1.0-nano` (BF16), and $\alpha = 2.52\times$ (`16.28 ms` vs. `6.46 ms`) on `wall-oss-0.5` (BF16).
2. **Batch fragmentation of sub-additive sink waves.** While upstream `vision` and `prefill` run at `B=1`, sink `action` denoising amortizes weight reads across `B=1..4` waves: on `wall-oss-1.0-nano` (MXFP8), `action B=4` takes `7.02 ms` (`1.75 ms/robot`) versus `5.18 ms` for `B=1` (`2.95×` per-robot speedup); on `wall-oss-1.0-nano` (BF16), `6.98 ms` versus `5.19 ms` (`2.97×`); and on `wall-oss-0.5` (BF16), `9.34 ms` versus `6.46 ms` (`2.77×`). Zero-wait FIFO fires fragmented `B=1` dispatches whenever robot observations arrive a few milliseconds apart.
3. **End-to-end priority inversion across ingress, CPU preparation, and GPU queues.** Under mixed-criticality fleets (e.g., urgent `90 ms` robots co-located with relaxed `400 ms` robots) or transient traffic bursts, FIFO admission, unprioritized image decoding, and non-preemptive CUDA Graph launches allow relaxed or newly arrived jobs to block imminent deadlines.

### Background Primer for Non-RTOS Readers

Classic Real-Time Operating System (RTOS) theory provides formal primitives that map directly onto multi-stage VLA serving:

- **Earliest Deadline First (EDF)** [Liu & Layland, 1973] always dispatches the ready job with the smallest absolute deadline $d_i$, achieving optimal schedulability on preemptive single-resource systems.
- **Non-Preemptive EDF (NP-EDF) and Bounded Blocking** [Baker, 1991; Jeffay et al., 1991; Baruah, 2006]: CUDA Graph replays cannot be preempted mid-execution once submitted to the GPU. Launching a long low-urgency kernel immediately before an urgent job becomes ready induces non-preemptive blocking; a **blocking guard** bounds this deferral safely without starving relaxed tasks.
- **DAG Critical-Path Response-Time Analysis** [Guan et al., 2009; Melani et al., 2015]: A multi-stage VLA inference request is a Directed Acyclic Graph (DAG) of dependent stages. Evaluating any vertex's deadline urgency and remaining laxity requires subtracting the worst-case critical path $L_{99}(v)$ from vertex $v$ to the sink.
- **GPU Interference-Aware Admission** [Elliott et al., 2013; Yang et al., 2018]: On GPUs, co-executing two streams scales remaining work by a calibrated pairwise slowdown factor $\alpha(u \parallel v) \ge 1$. Continuously integrating active stream progress enables online response-time admission checks before launching concurrent streams.

## 2. Three-Layer RTOS Architecture

To keep the scheduler mathematically principled, concise, and portable across arbitrary model graphs and accelerators, the implementation strictly decouples **mechanism**, **policy**, and **declarative configuration** (Figure 1):

![Three-layer RTOS scheduler architecture](assets/rt_fig1_rtos_architecture.svg)

| Layer | Modules | Responsibility | Stage-Name Agnostic? |
|---|---|---|---|
| Layer 1: Mechanism Kernel | `xinfer/engine/scheduler/kernel.py`, `xinfer/engine/core.py`, `xinfer/platforms/devices.py` | Policy-agnostic execution primitives: `IngressHeap`, `VertexRunQueue`, `ActiveLedger`, `WakeupMultiplexer`, logical priority lowering (`PlatformCapabilities.lower_stage_priority`), canonical device/graph/event wrappers, zero-alloc `MergedInputs.copy_into()` | Yes (reads `TaskDAG` topology only) |
| Layer 2: Graph Policy | `xinfer/engine/scheduler/policy.py`, `forecaster.py`, `fifo.py` | `DAGSlackScheduler`: EDF admission, period forecasting and tightening, NP-EDF blocking guard, shared-slack RTA, Pareto edge pairing, and slack-bounded wave coalescing | Yes (zero hardcoded `"vision"`, `"prefill"`, `"action"` strings) |
| Layer 3: Declarative YAML | `xinfer/engine/scheduler/config.py`, `dag.py`, `xinfer/config/realtime/*/*.yaml` | Strict `schema_version: 1` dual-section YAML (`hardware_profile` + `policy`) and weighted task-interference graph model `TaskDAG` | Yes (auto-derives concurrency caps, superadditivity, and unbatched capacity from graph weights) |

## 3. Graph-Theoretic Task-Interference Model and Scheduling Mechanisms

Every served VLA model is encapsulated by `TaskDAG` as a weighted task-interference DAG $G = (V, E, c_q, \alpha)$ (Figure 2):

![Weighted task-interference DAG and timeline comparison](assets/rt_fig2_dag_theorems.svg)

- **Precedence graph $(V, E)$:** Automatically bound from `VLAModel.stage_graph`, partitioning vertices into sources $V_{\text{src}}$, sinks $V_{\text{sink}}$, and upstream vertices $V_{\text{up}} = V \setminus V_{\text{sink}}$ with topological rank $\text{rank}(v)$ (supporting linear pipelines as well as arbitrary branching or diamond DAGs).
- **Calibrated batch cost tensor $c_q(v, B)$:** Offline-calibrated quantile GPU durations ($q \in \{\text{p50}, \text{p95}, \text{p99}\}$) per valid batch size $B$, continuously adapted online via isolated CUDA-event exponential moving average (`ewma_alpha`):

$$\tilde{c}_{50}(v, B) = 0.7\,c_{50}(v, B) + 0.3\,\hat{c}_{\text{ewma}}(v, B)$$

- **Directed pairwise interference weights $\alpha(u \parallel v)$:** Calibrated slowdown experienced by foreground vertex $u$ when co-executing concurrently with background vertex $v$:

$$\alpha(u \parallel v) = \frac{c_{50}(u \parallel v)}{c_{50}(u, 1)} \ge 1$$

### 3.1 Reverse-Topological Tail Critical Path, Sub-Deadlines, and Dynamic Laxity

Using reverse topological dynamic programming (`tail_critical_path_ms`), `TaskDAG` computes the worst-case remaining GPU execution from every vertex $v \in V$ to any sink, inducing per-vertex sub-deadlines (`sub_deadline_s`) and dynamic laxity:

$$L_{99}(v) = \max_{w \in \text{out}(v)} \bigl(c_{99}(w, 1) + L_{99}(w)\bigr), \qquad d_{i,v} = d_i - \frac{L_{99}(v)}{1000}$$

$$\text{slack}_i(t, v, B) = (d_i - t)\cdot 1000 - \Bigl(c_{99}(v, B) + \sum_{w \notin \text{done}(i) \cup \{v\}} c_{99}(w, 1)\Bigr)$$

Prioritizing ready candidates by $(d_{i,v}, \text{slack}_i, r_i)$ prevents newly arrived upstream stages from inverting priority ahead of near-completion sink stages.

### 3.2 Graph-Derived Concurrency Regimes Across Open-Source Models

From $(V, E, c_q, \alpha)$ alone—with **zero model-specific `if/else` branches**—`TaskDAG` derives four structural predicates:

1. **Self-concurrency cap $\kappa(v)$ (`self_concurrency_cap`):** Restricts a batchable vertex $v$ to a single active lane ($\kappa(v) = 1$) whenever $\alpha(v \parallel v) \ge \alpha_{\text{self}}$ (`1.90`) or batched wave execution dominates dual-lane self-contention ($c_{50}(v, B_2) < (1 - \delta)\,c_{50}(v \parallel v)$); otherwise permits dual-lane pipelining ($\kappa(v) = 2$).
2. **Pairwise superadditive conflict (`is_superadditive_pair`):** Flags any sink/upstream pair $(v_s, u)$ whose co-execution stretch strictly exceeds isolated serialization:

$$\max\bigl(c_{50}(v_s \parallel u),\; c_{50}(u \parallel v_s)\bigr) > (1 + \epsilon)\bigl(c_{50}(v_s, 1) + c_{50}(u, 1)\bigr)$$

3. **Saturation-gated upstream expansion (`allow_multi_upstream`, `can_expand_upstream_at_saturation`):** Enables dual-lane upstream concurrency immediately when all $\alpha(u \parallel u) < 1.90$, or defers expansion until saturation backlog builds when $1.90 \le \alpha(u \parallel u) < 2.00$.
4. **Unbatched pair capacity demand gate (`unbatched_pair_capacity_rps`):** Estimates the maximum fleet rate sustainable without sink batching ($C_{\text{unbatched}} = 1000 / c_{\text{eff}}$) and compares it against the live fleet arrival rate $\lambda$ tracked by `PhaseArrivalForecaster` to engage aggressive sink coalescing only when $\lambda > C_{\text{unbatched}}$.

On RTX 5090 (SM120, `sm_count=170`, hardware stream priorities `(-1, 0)`), these exact graph equations automatically classify the three open-source profiles into three distinct physical scheduling regimes:

| Model / Precision | Isolated `V` / `P` / `A` `B=1` (ms) | `action` `B=4` (Speedup) | `A` with `P` Co-Exec (Slowdown) | `P` with `P` Self-Slowdown | Graph-Derived Scheduling Regime (Automatic) |
|---|---|---|---|---|---|
| `wall-oss-1.0-nano` `mxfp8` | 1.85 / 4.18 / 5.18 | 7.02 ms (2.95×) | 9.22 ms (1.78×, sub-additive) | 1.72× (< 1.90) | Dual-lane pipelined overlap + demand-gated `B=2..4` sink coalescing |
| `wall-oss-1.0-nano` `bf16` | 3.43 / 7.65 / 5.19 | 6.98 ms (2.97×) | 13.73 ms (2.65×, superadditive) | 1.86× (< 1.90) | Sink/upstream collision serialization + event-gated `B=2..4` wave coalescing |
| `wall-oss-0.5` `bf16` | 14.76 / 21.74 / 6.46 | 9.34 ms (2.77×) | 16.28 ms (2.52×, superadditive) | 1.94× (≥ 1.90) | Single-lane upstream under load + saturation expansion + `B=2..4` sink protection |

On Ascend 950DT (`ascend950dt9582`, `compute_units=32` Cube cores, logical `priority_tier: "high" | "normal"` lowered to `stream_priority=0` since `stream_priorities=False`), all four profiles are calibrated automatically via `benchmarks/rt_calibrate.py --device npu:0` (strictly preserving `ActiveLedger` shared-slack protection via `not dag.is_high_priority(h_stage)`):

| Model / Precision | Isolated `V` / `P` / `A` `B=1` (ms) | `action` `B=4` (Per-Req Speedup) | `A` with `P` Co-Exec (Slowdown) | Cross-Stage `V \|\| P` | Graph-Derived / Tuned Scheduling Regime |
|---|---|---|---|---|---|
| `wall-oss-1.0-nano` `bf16` | 4.48 / 8.77 / 5.54 | 11.96 ms (1.85×) | 15.14 ms (2.73×, superadditive) | 1.85× (`P\|\|P` 1.53×) | $\kappa(\text{action})=2$ (`vertex_concurrency_caps`) + `8.0 ms` coalescing + RTA sink guard |
| `wall-oss-1.0-nano` `mxfp8` | 3.76 / 7.36 / 5.54 | 11.94 ms (1.85×) | 11.91 ms (2.15×, superadditive) | 1.67× (`P\|\|P` 1.41×) | $\kappa(\text{action})=2$ (`vertex_concurrency_caps`) + `8.0 ms` coalescing + RTA sink guard |
| `wall-oss-0.5` `bf16` | 13.15 / 15.66 / 7.30 | Unbatched (`B=1`, `B=4` 39.71 ms) | 16.28 ms (2.23×, superadditive) | 1.68× (`P\|\|P` 1.59×) | `B=1` fast `split_kv_decode` sink protection + dual-lane upstream overlap |
| `wall-oss-0.5` `mxfp8` | 8.05 / 10.46 / 7.32 | Unbatched (`B=1`, `B=4` 39.63 ms) | 19.97 ms (2.73×, superadditive) | 1.77× (`P\|\|P` 1.56×) | `B=1` sink protection (`ActiveLedger` serializes `A \|\| P`) + dual-lane upstream |

### 3.3 Piecewise Progress Integration (`ActiveLedger`) and Shared-Slack Admission (RTA)

Whenever concurrent dispatches start or finish, the active GPU stream set $\mathcal{A}(t)$ changes piecewise over time. `ActiveLedger` integrates each in-flight dispatch $k$'s normalized work completion $p_k(t) \in [0, 1]$ at the instantaneous interference-adjusted rate:

$$p_k(t + \Delta t) = \min\Bigl(1,\; p_k(t) + \frac{\Delta t}{c_{50}(v_k, B_k, \mathcal{A}(t))}\Bigr)$$

Before admitting a new candidate vertex $v$ concurrently alongside active streams, `check_shared_slack_admission` projects the stretched remaining duration under $\mathcal{A}(t) \cup \{v\}$ and rejects the concurrent launch if any protected active stream $k$ would violate its deadline margin $M_{\text{safe}}$:

$$t + \bigl(1 - p_k(t)\bigr)\, \frac{c_{50}\bigl(v_k, B_k, \mathcal{A}(t) \cup \{v\}\bigr)}{1000} + \frac{R_{\text{rem}}(k) + M_{\text{safe}}}{1000} \le d_k$$

### 3.4 Non-Preemptive EDF Blocking Guard with Periodic Phase Lookahead

Because GPU kernels are non-preemptive once launched, `_blocking_guard_defer` prevents a low-urgency (`slack`) dispatch from causing unbounded priority inversion. Before issuing a non-urgent vertex of duration $c(v, B)$ ending at $f_{\text{cand}}$, the guard inspects both in-flight dependency-waiting urgent jobs and imminent arrivals $\hat{r}_u \in [t, t + H]$ predicted by `PhaseArrivalForecaster`. If launching now would leave an urgent job with slack below $M_{\text{safe}}$, while deferring until $\hat{r}_u$ preserves the candidate's own safety margin and stays within the hard starvation bound `max_defer_ms` (`22 ms`), the scheduler defers and arms `WakeupMultiplexer` to $\hat{r}_u$.

### 3.5 Sub-Additive Wave Coalescing, Pareto Edge Pairing, and Hard Rescue Wakeup

For any batchable vertex $v$, the net GPU time saved by coalescing $B$ requests into one wave is:

$$\Delta c(v, B) = B \cdot c_{50}(v, 1) - c_{50}(v, B)$$

When a partial wave $B < B'$ is ready and an upstream producer is in flight, `_should_hold_partial_wave` holds the wave only if: (i) marginal per-request saving $(\Delta c(v, B')/B') - (\Delta c(v, B)/B) \ge \delta_{\text{marg}}$, (ii) the head request's laxity exceeds `critical_flush_slack_ms`, and (iii) the bounded wait window $W_{\text{hold}}$ fits strictly inside the remaining safety margin. For superadditive edges $(u, v)$, Pareto edge pairing additionally computes $W(u \to v) = \min\bigl(0.45\,c_{50}(u, 1),\, \max(0,\, c_{50}(v \parallel u) - c_{50}(v, B_2) - 1.0)\bigr)$ to pair incoming upstream completions into clean `B=2..4` waves. `WakeupMultiplexer` arms a sub-millisecond rescue timer to $\min(\hat{t}_{\text{producer}}, t + W_{\text{hold}})$, guaranteeing that waiting never causes a deadline miss.

### 3.6 Event-Gated `VertexRunQueue`, N=1 Zero-Bubble Fastpath, and End-to-End EDF Ingress

- **N=1 Zero-Bubble Fastpath:** When a single robot runs on an idle accelerator, `VertexRunQueue` bypasses host event polling and chains all stages immediately on device streams (on RTX 5090: `N=1` P50 `18.58 ms` on `wall-oss-1.0-nano` MXFP8, `23.83 ms` on BF16, `46.69 ms` on `wall-oss-0.5` BF16; on Ascend 950DT DVPP: `19.80 ms` and `21.88 ms` on `wall-oss-1.0-nano` MXFP8/BF16, and `40.29 ms` and `29.81 ms` on `wall-oss-0.5` BF16/MXFP8; `0` post-warmup graph recaptures).
- **Event-Gated Promotion Under Fleet Load:** Under multi-robot load, downstream vertices wait in `dep_waiting` and promote to `ready` via non-blocking device `event.query()` (`cuda.Event` / `npu.Event`), handling both single-event and `(upload_event, decode_fence)` tuple readiness without stalling the host loop.
- **End-to-End EDF Ingress & Auto-Period Tightening:** Frontend `_PriorityExecutor` orders egress `finish` (tier 0) strictly ahead of ingress `prepare` (tier 1) by `(tier, deadline_s)`; `IngressHeap` dispatches batched device JPEG decoding (`DeviceImageDecoder.decode_batch` via `nvImageCodec` on CUDA or DVPP VDEC on Ascend NPU) in EDF order; and `PhaseArrivalForecaster` locks each periodic robot's inter-arrival cadence $T_i$ online to tighten conservative default budgets to $\max(T_i - \text{wire-headroom}, \text{floor})$.

## 4. Configuration and Calibration

Each model, accelerator architecture (`arch`, resolved dynamically via `Platform.capabilities.arch`), and quantization family (`bf16`, `mxfp8`) ships a self-contained dual-section YAML profile under `xinfer/config/realtime/<model>/<arch>-<quant>.yaml` (`compute_units` with backward-compatible `sm_count` alias, plus logical `priority_tier: "high" | "normal"` lowered through `PlatformCapabilities.lower_stage_priority`):

```yaml
schema_version: 1
metadata:
  model: wall-oss-1.0-nano
  arch: sm120          # or ascend950dt9582 on Ascend 950DT
  quantization: mxfp8  # bf16 | mxfp8
  device_name: NVIDIA GeForce RTX 5090
  compute_units: 170   # 32 Cube cores on Ascend 950DT
  sm_count: 170
hardware_profile:
  ingress_decode:
    enabled: true
    worker_threads: 4
    max_batch_size: 4
  stages:
    action:
      stream_priority: -1
      timings_ms:
        1: {p50: 5.1841, p95: 5.1913, p99: 5.1946, mean: 5.1846, cv: 0.0008}
        4: {p50: 7.0177, p95: 7.0268, p99: 7.0284, mean: 7.0181, cv: 0.00072}
policy:
  default_budget_ms: 150.0
  wire_headroom_ms: 2.5
  ewma_alpha: 0.25
  enable_auto_period_deadline: true
  enable_blocking_guard: true
  enable_wave_coalescing: true
```

### Usage

Start serving with the real-time scheduler (enabled by default; pass `--scheduler fifo` to select legacy FIFO):

```bash
xinfer-serve \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/wall-oss-1.0-nano-checkpoint \
  --model-options '{"quantization":"mxfp8"}' \
  --device cuda \
  --scheduler realtime \
  --default-budget-ms 150 \
  --warmup observation.msgpack
```

Calibrate a new accelerator or checkpoint into a schema-validated YAML profile (pass `--device npu:0` and Ascend op/env options on Ascend 950DT):

```bash
python benchmarks/rt_calibrate.py \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/wall-oss-1.0-nano-checkpoint \
  --model-options '{"quantization":"mxfp8"}' \
  --out xinfer/config/realtime/wall-oss-1.0-nano/sm120-mxfp8.yaml
```

Verify theory-vs-actual GPU timeline alignment using `--schedule-trace-out` and `tools/rt_timeline_compare.py`:

```bash
python tools/rt_timeline_compare.py \
  --config xinfer/config/realtime/wall-oss-1.0-nano/sm120-mxfp8.yaml \
  --schedule-trace /tmp/schedule_trace.jsonl \
  --out-json /tmp/alignment.json \
  --out-svg /tmp/timeline_compare.svg
```

## 5. Experimental Evaluation on RTX 5090

All benchmarks were measured head-to-head (`--scheduler fifo` vs. `--scheduler realtime`) on an exclusive NVIDIA GeForce RTX 5090 (32 GB, SM120, PyTorch 2.10 / CUDA 13.0) using the standard closed-loop RTC harness (`benchmarks/robot_load.py`, 6 random-phase rounds, 80 steady requests/robot/round, 150 ms budget) and `benchmarks/rt_eval.py`, with **zero modifications to `xinfer/ops/`**.

![RTX 5090 capacity and tail latency comparison](assets/rt_fig3_capacity_tail.svg)

### 5.1 WALL-OSS-1.0-Nano (MXFP8 & BF16) and WALL-OSS-0.5 (BF16) Fleet Serving

| Model / Precision | Fleet Load | `origin/main` (FIFO) Med P50 / P95 / P99 (Pool P99) | DAG-RTOS (Ours) Med P50 / P95 / P99 (Pool P99) | Delta |
|---|---|---|---|---|
| `wall-oss-1.0-nano` `mxfp8` | `N=1` Latency | — | 18.58 / 19.05 / 19.50 ms (`engine` 16.18 ms) | 0 post-warmup captures |
| `wall-oss-1.0-nano` `mxfp8` | `R=1` | 39.84 / 42.88 / 45.07 ms | 38.73 / 40.29 / 41.69 ms (41.58 ms) | -3.38 ms P99, 0.0% DMR |
| `wall-oss-1.0-nano` `mxfp8` | `R=12` | 48.74 / 61.80 / 69.67 ms | 49.22 / 61.32 / 66.01 ms (82.47 ms) | -3.66 ms P99, gap -19.8% |
| `wall-oss-1.0-nano` `mxfp8` | `R=20` | 74.37 / 98.30 / 106.79 ms (162.71 ms) | 71.92 / 90.49 / 97.27 ms (112.04 ms) | -50.67 ms pool P99 (-31.1%) |
| `wall-oss-1.0-nano` `mxfp8` | `R=25` | 128.88 / 182.99 / 196.39 ms (203.09 ms) | 124.22 / 152.14 / 162.99 ms (163.71 ms) | -39.38 ms pool P99 (-19.4%), gap -42.6% |
| `wall-oss-1.0-nano` `mxfp8` | `R=28` | Overloaded | 115.60 / 145.99 / 163.07 ms (192.33 ms) | 153.2 req/s peak (+12% load) |
| `wall-oss-1.0-nano` `bf16` | `N=1` Latency | — | 23.83 / 24.76 / 24.85 ms (`engine` 21.34 ms) | 0 post-warmup captures |
| `wall-oss-1.0-nano` `bf16` | `R=1` | 44.44 / 47.13 / 49.19 ms | 43.25 / 44.87 / 47.08 ms (48.76 ms) | -2.11 ms P99, 0.0% DMR |
| `wall-oss-1.0-nano` `bf16` | `R=14` | 85.66 / 101.25 / 108.96 ms | 92.74 / 114.01 / 117.38 ms (148.48 ms) | 0.0% DMR, 0.0 ms underflow |
| `wall-oss-1.0-nano` `bf16` | `R=15` | 155.92 / 172.26 / 176.66 ms (181.70 ms) | 101.93 / 123.56 / 129.90 ms (148.14 ms) | -46.76 ms P99 (-26.5%), 0.0% DMR (+7.1% cap) |
| `wall-oss-0.5` `bf16` | `N=1` Latency | — | 46.69 / 50.22 / 56.11 ms (`engine` 43.73 ms) | 0 post-warmup captures |
| `wall-oss-0.5` `bf16` | `R=2` | 61.11 / 74.21 / 76.43 ms (96.70 ms, 0.10% DMR) | 61.42 / 73.45 / 77.55 ms (89.18 ms, 0.0% DMR) | -7.52 ms pool P99, 0.0% DMR |
| `wall-oss-0.5` `bf16` | `R=3` | 95.92 / 102.75 / 112.85 ms (121.43 ms, 0.14% DMR) | 68.30 / 76.88 / 82.60 ms (91.27 ms, 0.0% DMR) | -30.16 ms pool P99 (-24.8%) |
| `wall-oss-0.5` `bf16` | `R=4` | 106.76 / 119.13 / 132.98 ms (162.41 ms, 11.93% DMR) | 90.51 / 113.83 / 118.80 ms (130.34 ms, 0.0% DMR) | -32.07 ms pool P99 (-19.7%), 0.0% DMR (+33.3% cap) |

### 5.2 Mixed-Criticality, Bursty Fleet & Scheduler CPU Overhead

| Evaluation Suite | Configuration (`wall-oss-1.0-nano` `mxfp8`) | `origin/main` (FIFO) | DAG-RTOS (Ours) |
|---|---|---|---|
| Mixed-Criticality (`rt_eval --mode heterog`) | `R=24` (12 urgent 90 ms + 12 slack 400 ms, 4 rounds) | Urgent pool P50 / P95 / P99 = 87.02 / 150.93 / 173.25 ms (gap 86.23 ms) | Urgent pool P50 / P95 / P99 = 88.10 / 135.27 / 148.20 ms (gap 60.10 ms, -25.05 ms P99); Slack pool P99 = 209.38 ms (0.0% slack DMR) |
| Bursty Fleet (`rt_eval --mode bursty`) | `18 -> +10 -> 18` robots (peak 28) | Pre-burst P50 / P99 = 57.48 / 195.28 ms (gap 137.79 ms) | Pre P50 / P99 = 74.95 / 134.09 ms (-61.19 ms P99, 0.0% DMR); Burst P99 = 193.00 ms (140.9 req/s); Post P99 = 116.44 ms (0.0% DMR, 0.0 ms underflow) |
| Scheduler CPU Overhead (`rt_eval --mode cpu_bench`) | 1,000 iterations (`n1_idle` / `n8_active` / `n16_cosched`) | — | P50 = 10.8 us / 61.6 us / 75.2 us (< 0.45% of one GPU inference) |

### 5.3 Theory-vs-Actual GPU ScheduleTrace Verification

Figure 4 compares `TaskDAG` pairwise interference predictions against `6,000` matched CUDA-event GPU dispatches captured at `R=25` on `wall-oss-1.0-nano` (MXFP8). Global duration MAE is `3.84 ms` (`vision` `3.10 ms`, `prefill` `3.72 ms`, `action` `4.69 ms`) with `100.0%` dispatch-order fidelity between policy and hardware streams. Because dual-lane pipelining ($\kappa=2$) overlaps three or more streams under heavy saturation, online EWMA adaptation automatically closes the residual gap between pairwise offline calibration and multi-stream runtime duration.

![Theory-vs-actual GPU ScheduleTrace alignment](assets/rt_fig4_trace_alignment.svg)

## 6. Experimental Evaluation on Ascend 950DT

All Ascend 950DT (`ascend950dt9582`, 32 Cube cores, CANN 9.2.0, PyTorch 2.10.0 + TorchNPU) benchmarks compared `--scheduler fifo` vs. `--scheduler realtime` on an idle NPU (`ASCEND_RT_VISIBLE_DEVICES=1`, `benchmarks/rt_eval.py` with DVPP preprocessing, `80` steady requests/robot/round, `150 ms` budget).

### 6.1 Fleet Capacity & Latency Across All 4 Profiles

| Model / Precision | Fleet Load | FIFO Med P50 / P95 / P99 (`req/s`) | DAG-RTOS Med P50 / P95 / P99 (`req/s`) | Notes / Delta |
|---|---|---|---|---|
| `wall-oss-1.0-nano` `bf16` | `N=1` Latency | — | 21.88 / 24.19 / 24.25 ms (`0` cap.) | Zero-bubble fastpath |
| `wall-oss-1.0-nano` `bf16` | `R=15` (`1,3,2` `B4`) | 122.43 / 168.62 / 187.56 ms (`82.23`) | 145.91 / 183.99 / 202.51 ms (`81.93`) | Spread `gap` `65.13 -> 56.60 ms` (`R=16`: `185.54 ms`) |
| `wall-oss-1.0-nano` `mxfp8` | `N=1` Latency | — | 19.80 / 22.11 / 22.28 ms (`0` cap.) | Zero-bubble fastpath |
| `wall-oss-1.0-nano` `mxfp8` | `R=18` (`1,3,2` `B4`) | 92.57 / 127.46 / 142.39 ms (`99.31`) | 98.33 / 144.54 / 165.75 ms (`99.32`) | `0.0 ms` underflow (`R=19`: `190.75 ms`) |
| `wall-oss-0.5` `bf16` | `N=1` Latency | — | 40.29 / 40.56 / 41.67 ms (`0` cap.) | Zero-bubble fastpath |
| `wall-oss-0.5` `bf16` | `R=4` / `R=5` | `R=4`: 45.88 / 63.24 / 72.86 ms (`22.22`) | `R=4`: 56.50 / 83.17 / 85.58 ms; `R=5`: 116.98 / 129.82 / 131.17 ms (`27.51`) | `0.0%` DMR, `0.0 ms` underflow at `R=5` |
| `wall-oss-0.5` `mxfp8` | `N=1` Latency | — | 29.81 / 30.17 / 30.30 ms (`0` cap.) | Zero-bubble fastpath |
| `wall-oss-0.5` `mxfp8` | `R=7` (`1,1,1` `B1`) | 67.20 / 88.85 / 93.20 ms (`38.76`) | 53.23 / 70.45 / 76.22 ms (`38.77`) | **`-13.97 ms` P50, `-18.40 ms` P95, `-16.97 ms` P99** |
| `wall-oss-0.5` `mxfp8` | `R=8` (`1,1,1` `B1`) | — (FIFO cap `7`) | 93.96 / 115.60 / 119.39 ms (`43.89`) | **`+14.3%` zero-DMR robot capacity (`0.0%` DMR)** |

### 6.2 Mixed-Criticality, Bursty Fleet, CPU Overhead & Trace Alignment (`Ascend 950DT`)

| Evaluation Suite | Configuration | FIFO | DAG-RTOS (Ours) |
|---|---|---|---|
| Mixed-Criticality (`rt_eval --mode heterog`) | `wall-oss-1.0-nano` `mxfp8`, `R=16` (8 urgent `90 ms` + 8 slack `400 ms`, 2 rounds) | Urgent pooled P50 / P95 / P99 = `37.38 / 88.52 / 108.70 ms`, DMR **`4.58%`**, max tardiness `24.36 ms` | Urgent pooled P50 / P95 / P99 = `46.78 / 75.65 / 85.10 ms` (`-23.60 ms` P99), DMR **`0.28%`** (`16.5×` lower), max tardiness **`3.07 ms`**; Slack `0.0%` DMR |
| Bursty Fleet (`rt_eval --mode bursty`) | `wall-oss-1.0-nano` `mxfp8`, `14 -> +6 -> 14` robots | Pre-burst P95 `102.16 ms`; Burst DMR `86.79%`; Post-burst max tardiness `66.29 ms` | Pre-burst P95 **`81.61 ms`** (`-20.55 ms`); Burst DMR **`80.46%`**; Post-burst max tardiness **`58.37 ms`** (`0.5 s` recovery) |
| Scheduler CPU Overhead (`rt_eval --mode cpu_bench`) | 5,000 iters (`n1_idle` / `n8_active` / `n16_cosched`) | — | Nano `mxfp8`: `7.95 / 33.10 / 44.37 us`; `0.5` `mxfp8`: `8.04 / 33.85 / 45.14 us` (< `0.3%` of one NPU inference) |
| Trace Alignment (`tools/rt_timeline_compare.py`) | `wall-oss-0.5` `mxfp8` `R=7` (`5,040` NPU events) / Nano `mxfp8` `R=18` (`8,640` NPU events) | — | `0.5`: `100.0%` dispatch match, `start_mae` `0.70 / 1.63 / 10.17 ms`, `dur_mae` `0.97 / 1.69 / 6.98 ms`; Nano: `dur_mae` `2.76 / 1.80 / 14.65 ms` |

## 7. References

1. C. L. Liu and J. W. Layland, "Scheduling Algorithms for Multiprogramming in a Hard-Real-Time Environment," *Journal of the ACM*, vol. 20, no. 1, pp. 46–61, 1973.
2. T. P. Baker, "Stack-Based Scheduling of Realtime Processes," *Real-Time Systems*, vol. 3, no. 1, pp. 67–99, 1991.
3. K. Jeffay, D. F. Stanat, and C. U. Martel, "On Non-Preemptive Scheduling of Periodic and Sporadic Tasks," *IEEE Real-Time Systems Symposium (RTSS)*, pp. 129–139, 1991.
4. S. Baruah, "The Non-Preemptive Scheduling of Periodic Tasks upon Multiprocessors," *Real-Time Systems*, vol. 32, pp. 9–20, 2006.
5. N. Guan, M. Stigge, W. Yi, and G. Yu, "New Response Time Bounds for Fixed Priority Multiprocessor Scheduling," *IEEE Real-Time Systems Symposium (RTSS)*, pp. 387–396, 2009.
6. G. A. Elliott, B. C. Ward, and J. H. Anderson, "GPUSync: A Framework for Real-Time GPU Management," *IEEE Real-Time Systems Symposium (RTSS)*, pp. 33–44, 2013.
7. A. Melani, M. Bertogna, V. Bonifaci, A. Marchetti-Spaccamela, and G. C. Buttazzo, "Response-Time Analysis of Conditional DAG Tasks in Multiprocessor Systems," *Euromicro Conference on Real-Time Systems (ECRTS)*, pp. 211–221, 2015.
8. M. Yang, N. Otterness, T. Amert, J. Bakita, J. H. Anderson, and F. D. Smith, "Avoiding Pitfalls when Using NVIDIA GPUs for Real-Time Tasks in Autonomous Systems," *Euromicro Conference on Real-Time Systems (ECRTS)* / *RTAS*, 2018.
9. Y. Zhang et al., "Scaling VLA Serving Under Robotic Execution Constraints," *arXiv:2611.14969*, 2026.
