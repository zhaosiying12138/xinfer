"""``python -m xinfer.entrypoints.serve``: one engine process per GPU plus CPU frontends.

The engine process loads the model and runs the engine and completion
threads. It spawns frontend processes that share the WebSocket
port; each sends prepared requests through shared memory and a pipe, and a
bridge thread per frontend submits them to the engine and returns the raw
outputs.

Runtime settings are resolved by xinfer.config (docs/configuration.md):
explicit flags win, then the tuned table for (model, architecture,
quantization), then fixed defaults and the model's and platform's
declarations; none depends on how many robots connect. The resolved values and
their sources are logged at startup and written with ``--resolved-config``.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
from typing import Any
import uuid

logger = logging.getLogger("xinfer.serve")


def _op_backends(text: str | None) -> dict[str, str]:
    """Parse ``--op-backends`` such as ``"varlen_attention=flash_attn"``.

    Args:
        text: comma-separated ``operator=pin`` items (a backend, library or ``backend:library``), or ``None``/empty.

    Returns:
        Operator name to pin; ``build_table`` checks both.
    """
    if not text:
        return {}
    return {name.strip(): backend.strip() for name, _, backend in (item.partition("=") for item in text.split(","))}


def _per_stage(text: str | None) -> dict[str, int]:
    """Parse a per-stage flag such as ``"vision=2,prefill=2,action=2"``.

    Args:
        text: comma-separated ``stage=int`` items, or ``None``/empty.

    Returns:
        Stage name to value; empty when ``text`` is empty. Stage names are checked later by ``resolve``.

    Raises:
        ValueError: a value is not an integer.
    """
    if not text:
        return {}
    out = {}
    for item in text.split(","):
        name, _, value = item.partition("=")
        out[name.strip()] = int(value)
    return out


def parse_args(argv=None):
    """Parse the ``xinfer serve`` command line.

    Options: model and checkpoint (``--model``, ``--checkpoint``,
    ``--model-options`` JSON), network (``--host``, ``--port``), device,
    explicit engine and frontend settings that override the defaults, ``--enforce-eager``,
    tuned-table selection, reporting (``--resolved-config``, ``--dry-run``),
    ``--reference-ops`` and ``--warmup`` request files. Unset optional
    settings stay ``None`` so that ``resolve`` fills them in.

    Args:
        argv: arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The ``argparse.Namespace``.
    """
    p = argparse.ArgumentParser(prog="xinfer serve", description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model-options", default="{}",
                   help="JSON options for the model and its processors, e.g. image_preprocess_device (default cpu)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=33985)
    p.add_argument("--device", default=None)
    p.add_argument("--frontends", type=int, default=None, help="frontend processes (default 2)")
    p.add_argument("--disable-metrics", action="store_true",
                   help="do not record Prometheus metrics; GET /metrics answers 404 (docs/metrics.md)")
    p.add_argument("--hang-timeout", type=float, default=30.0,
                   help="seconds an admitted request may take before the engine counts as hung and the server exits "
                        "1 (default 30; 0 disables)")
    p.add_argument("--request-timeout", type=float, default=10.0,
                   help="seconds the engine may take for a request before the robot gets 'timeout' (default 10; 0: no "
                        "limit)")
    p.add_argument("--capacity", type=int, default=None,
                   help="robots this server serves, as measured for its GPU and model configuration; reported by "
                        "GET /info")
    p.add_argument("--drain-timeout", type=float, default=10.0,
                   help="seconds the frontends may take on SIGTERM to answer the requests they received; then the "
                        "server exits 1 (default 10)")
    p.add_argument("--frontend-workers", type=int, default=None, help="processing threads per frontend (default 4)")
    p.add_argument("--shm-buffers", type=int, default=None, help="shared-memory buffers per frontend")
    p.add_argument("--shm-buffer-mib", type=int, default=32)
    p.add_argument("--lanes", default=None, help="per stage, e.g. vision=2,prefill=2,action=2")
    p.add_argument("--stream-priorities", default=None,
                   help="accelerator stream priority per stage, e.g. action=0; lower is higher; "
                        "final-stage default -1 bounded by the supported range, else 0")
    p.add_argument("--max-batch", default=None, help="per stage, e.g. action=4")
    p.add_argument("--max-running-requests", type=int, default=None,
                   help="requests admitted and running in the engine (default 32)")
    p.add_argument("--max-queued-requests", type=int, default=None)
    p.add_argument("--per-robot-inflight", type=int, default=None)
    p.add_argument("--enforce-eager", action="store_true",
                   help="run every stage eagerly, without CUDA graphs (default: CUDA graphs where supported)")
    p.add_argument("--tuned", default="auto", help="'auto' (bundled table), 'none', or a tuned-table JSON path")
    p.add_argument("--resolved-config", default=None, help="write the resolved settings and sources to this JSON")
    p.add_argument("--dry-run", action="store_true", help="load the model, print the resolved configuration, exit")
    p.add_argument("--profile-dir", default=None,
                   help="record the engine's spans and write each request's engine segments here at shutdown "
                        "(xinfer-profile load --serve; docs/profiling.md)")
    p.add_argument("--reference-ops", action="store_true")
    p.add_argument("--op-backends", default=None,
                   help="pin implementations per operator by backend, library or both, e.g. "
                        "varlen_attention=flash_attn or rms_norm=cuda:kernels; pins win over --reference-ops")
    p.add_argument("--warmup", nargs="*", default=(),
                   help="request files run before serving (JSON or msgpack, each one request or a list)")
    p.add_argument("--scheduler", choices=("realtime", "fifo"), default="realtime",
                   help="scheduling policy: deterministic real-time scheduler (default) or legacy FIFO")
    p.add_argument("--scheduler-config", "--scheduler-profile", dest="scheduler_config", default=None,
                   help="optional YAML configuration path for the graph-theoretic RTOS scheduler")
    p.add_argument("--default-budget-ms", type=float, default=150.0,
                   help="default per-request deadline budget in ms when response_budget_ms is absent (default 150)")
    p.add_argument("--schedule-trace-out", default=None,
                   help="write JSONL scheduler trace events for theory-vs-actual timeline verification")
    p.add_argument("--scheduler-overrides", default="{}",
                   help="JSON overrides for RTOS PolicyConfig (e.g. ablation flags)")
    args = p.parse_args(argv)
    for name in ("hang_timeout", "request_timeout", "drain_timeout"):
        value = getattr(args, name)
        if not 0 <= value < float("inf"):
            p.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.capacity is not None and args.capacity < 1:
        p.error("--capacity must be positive")
    if not 0 < args.default_budget_ms < float("inf"):
        p.error("--default-budget-ms must be finite and positive")
    return args



def _start_metrics(args, model, platform, quantization):
    """Record Prometheus metrics from this process and the frontends started after it (docs/metrics.md).

    The processes write into ``PROMETHEUS_MULTIPROC_DIR`` when it is set, else into a new temporary directory
    removed at exit.

    Returns:
        ``(EngineMetrics, directory, temporary)``, or ``(None, None, False)`` without ``prometheus_client``.
    """
    import tempfile

    from xinfer.observability import metrics

    if not metrics.available():
        logger.warning("prometheus_client is not installed, so GET /metrics is disabled (pip install -e '.[serve]')")
        return None, None, False
    given = os.environ.get(metrics.ENV)
    directory = given or tempfile.mkdtemp(prefix="xinfer-metrics-")
    metrics.enable(directory)
    logger.info("recording Prometheus metrics in %s; GET /metrics on the serving port", directory)
    return metrics.EngineMetrics(_model_info(args, model, platform, quantization)), directory, not given


def _model_info(args, model, platform, quantization) -> dict:
    """The served model and build: the labels of ``xinfer_model_info``, and fields of ``GET /info``."""
    import xinfer

    return dict(model=args.model, quantization=quantization if isinstance(quantization, str) else "custom",
                numerics=str(getattr(model, "numerics", "")), platform=platform.name, version=xinfer.__version__)


def _stop_metrics(directory, temporary: bool, pids) -> None:
    """Remove the temporary metrics directory, or drop the live gauges of ``pids`` from a given one."""
    import shutil

    from xinfer.observability import metrics

    if temporary:
        shutil.rmtree(directory, ignore_errors=True)
        return
    for pid in pids:
        metrics.mark_dead(pid)

def main(argv=None) -> None:
    """Run the server: the engine process (main thread) and its frontend processes.

    Lifecycle:

    1. Parse the flags and configure logging; set ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS`` and
       ``NUMBA_NUM_THREADS`` to 1 unless already set, and use one torch CPU thread.
    2. Resolve the platform and the ``image_preprocess_device`` model option (default ``"cpu"``,
       ``apply_image_preprocess_device``), load operator plugins, select the operators and load the model with
       ``from_checkpoint``.
    3. Resolve the settings (flags as ``ExplicitSettings``, ``--tuned``), log
       them and write ``--resolved-config`` when given; with ``--dry-run`` print them and return.
    4. Start the ``Engine``. With ``--warmup``, prepare the requests of every request file (``read_requests``) in
       this process and warm up with them (``Engine.warmup``: their CUDA graphs on every lane and at every allowed
       batch size), then finish the warmup. Each frontend later runs these requests through the model's InputProcessor
       and, with the engine's outputs for them, its OutputProcessor before it reports ready (``run_frontend``).
    5. Unless ``--disable-metrics``, start recording Prometheus metrics (``_start_metrics``): the engine's requests
       from now on, after the warmup, through its ``stats_sink``, and the frontends'. Spawn the frontend processes
       (``run_frontend``), each with a pipe and its own shared-memory ring, and start one bridge thread per pipe;
       when every frontend reports that it listens, print ``XINFER READY <host>:<port> frontends=<N>``.
    6. Wait for SIGINT/SIGTERM, the exit of any frontend, or an engine that can no longer serve
       (``Engine.health`` with ``--hang-timeout``, checked every 0.5 s, when the engine's sampled metrics are updated
       too); then terminate the frontends and wait up to ``--drain-timeout`` while they answer the requests they
       received (not when the engine failed: it answers none), shut the engine down and unregister and unmap the
       shared memory (not when the engine failed or the drain timed out: both wait for the device), remove the
       temporary metrics directory, and leave with ``os._exit`` (status 0 after a signal, 1 when a frontend died,
       the engine failed or the drain timed out), skipping interpreter finalization so CUDA objects are not
       destroyed after the CUDA context.

    Args:
        argv: command-line arguments; ``None`` reads ``sys.argv``.

    Raises:
        ConfigError: an explicit setting conflicts with the platform or the model.
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    import numpy as np
    import torch

    from xinfer import ops
    from xinfer.config import ExplicitSettings, apply_image_preprocess_device, load_tuned, resolve
    from xinfer.engine import Engine
    from xinfer.engine import AdmitError
    from xinfer.frontend.protocol import ADMIT_STATUS, INTERNAL_ERROR, OK, read_requests
    from xinfer.frontend.server import run_frontend
    from xinfer.frontend.shm import ShmReader
    from xinfer.models.interface import PreparedRequest, bind_image_prefetch
    from xinfer.models.registry import get_model_class
    from xinfer.platforms import resolve_platform

    torch.set_num_threads(1)
    platform = resolve_platform(args.device)
    if platform.capabilities.execution_model != "cuda-lanes":
        raise SystemExit(f"xinfer serve currently requires execution_model='cuda-lanes'; "
                         f"{platform.name} ({platform.device}) advertises "
                         f"{platform.capabilities.execution_model!r}. Use the in-process Policy or "
                         "that vendor's dedicated entry point.")
    # The views are decoded and resized in the frontends unless the model options say "gpu" (bitwise as the
    # reference services).
    model_options = apply_image_preprocess_device(json.loads(args.model_options), platform, default="cpu")
    ops.registry.load_plugins()
    table = ops.registry.build_table(platform, backends=_op_backends(args.op_backends),
                                     reference_only=args.reference_ops)
    model_cls = get_model_class(args.model)
    started = time.perf_counter()
    with ops.use_ops(table):
        model = model_cls.from_checkpoint(args.checkpoint, device=platform.device, ops=table, **model_options)
    explicit = ExplicitSettings(
        lanes=_per_stage(args.lanes), max_batch=_per_stage(args.max_batch),
        stream_priorities=_per_stage(args.stream_priorities),
        max_running_requests=args.max_running_requests, max_queued_requests=args.max_queued_requests,
        per_robot_inflight=args.per_robot_inflight, cudagraphs=False if args.enforce_eager else None,
        frontends=args.frontends, frontend_workers=args.frontend_workers, shm_buffers=args.shm_buffers)
    from xinfer.engine.scheduler import normalize_quant_label

    quantization = model_options.get("quantization", "bf16")
    quant_label = normalize_quant_label(quantization)
    tuned = {"auto": True, "none": None}[args.tuned] if args.tuned in ("auto", "none") else load_tuned(args.tuned)
    resolved = resolve(model, platform, model_name=args.model, quantization=quant_label, explicit=explicit,
                       tuned=tuned, scheduler=args.scheduler)
    logger.info("model loaded in %.1fs on %s; ops %s", time.perf_counter() - started, platform.name,
                {r["op"]: f"{r['backend']}:{r['library']}" if r["library"] else r["backend"] for r in table.report()})
    ops.warn_slow_fallbacks(args.model, table, model.capabilities().stage_ops, platform.device)
    logger.info("resolved configuration:\n%s", resolved.report())
    if args.resolved_config:
        resolved.write(args.resolved_config, model=args.model, platform=platform.name, ops=table.report(),
                       tuned=None if resolved.tuned is None else dict(resolved.tuned.measured))
    if args.dry_run:
        print(resolved.report(), flush=True)
        return
    import inspect

    engine_kwargs = {}
    try:
        params = inspect.signature(Engine).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    for name in ("image_resize", "image_quantize"):
        value = getattr(table, name, None)
        if value is not None and (accepts_kw or name in params):
            engine_kwargs[name] = value
    sched_overrides = json.loads(args.scheduler_overrides) if args.scheduler_overrides else {}
    engine = Engine(
        model,
        platform,
        resolved.engine_config(
            scheduler=args.scheduler,
            scheduler_config=args.scheduler_config,
            default_budget_ms=args.default_budget_ms,
            schedule_trace_out=args.schedule_trace_out,
            scheduler_overrides=sched_overrides,
            model_name=args.model,
            quantization=quant_label,
        ),
        **engine_kwargs,
    )
    warmup = []
    if args.warmup:
        prepare, _, _ = model_cls.build_processors(args.checkpoint, **model_options)
        bind_image_prefetch(prepare, engine.image_prefetch)
        raw = [request for path in args.warmup for request in read_requests(path)]
        outputs = engine.warmup([prepare(request) for request in raw])
        warmup = [(request, {k: np.asarray(v) for k, v in out.items()}) for request, out in zip(raw, outputs)]
        logger.info("warmup done: %s", engine.cudagraph_stats())
    engine_metrics, metrics_dir, metrics_temporary = None, None, False
    if not args.disable_metrics:
        engine_metrics, metrics_dir, metrics_temporary = _start_metrics(args, model, platform, quantization)
        if engine_metrics is not None:  # after the warmup: its requests, dispatches and captures are not counted
            engine.stats_sink = engine_metrics.record
            engine_metrics.sample(engine)
    recorder = None
    if args.profile_dir:
        from xinfer.observability import annotate, load_profile

        recorder = load_profile.SpanRecorder(platform.is_cuda)
        annotate.configure(recorder)

    mp_context = mp.get_context("spawn")
    options = dict(model=args.model, checkpoint=args.checkpoint, model_options=model_options, host=args.host,
                   port=args.port, buffers=resolved.value("shm_buffers"), buffer_bytes=args.shm_buffer_mib << 20,
                   workers=resolved.value("frontend_workers"),
                   shm_prefix=f"xinfer-{uuid.uuid4().hex[:8]}")
    options["warmup"] = warmup  # the frontends run these requests through their processors before serving
    options["metrics"] = engine_metrics is not None
    options["info"] = dict(_model_info(args, model, platform, quantization), capacity=args.capacity)
    options["request_timeout"] = args.request_timeout
    options["scheduler"] = args.scheduler
    options["default_budget_ms"] = args.default_budget_ms
    reader = ShmReader(register_cuda=platform.is_cuda)
    reader_lock = threading.Lock()
    ready = threading.Semaphore(0)
    processes, pipes = [], []
    for index in range(resolved.value("frontends")):
        parent, child = mp_context.Pipe()
        process = mp_context.Process(target=run_frontend, args=(index, child, options), name=f"xinfer-frontend-{index}",
                           daemon=True)
        process.start()
        processes.append(process)
        pipes.append(parent)

    def bridge(pipe):
        """Serve one frontend's pipe (one ``xinfer-bridge`` thread per frontend).

        Receives ``("ready", index, None, None)``, which counts toward
        startup, or ``("request", request_id, robot, manifest)``: maps the
        shared-memory buffer, submits the tensors with ``robot`` (the request's ``robot_id``, else the frontend
        index and connection number) as the robot id, and replies
        ``(request_id, "ok", {name: np.ndarray})`` or ``(request_id, status, repr(exc))``, where ``status`` is
        the admission refusal (``ADMIT_STATUS``) or ``"internal_error"``. Returns when the pipe closes.
        """
        send_lock = threading.Lock()

        def reply(request_id, future):
            """Send a finished request's outputs or error to the frontend.

            Runs on the thread that completed ``future``: the completer, the
            engine thread after a failed dispatch, or the bridge itself when the
            request was refused at submission. A closed pipe is ignored.
            """
            try:
                outputs = {k: np.asarray(v) for k, v in future.result().items()}
                message = (request_id, OK, outputs)
            except AdmitError as exc:
                message = (request_id, ADMIT_STATUS.get(exc.code, INTERNAL_ERROR), repr(exc))
            except Exception as exc:  # noqa: BLE001
                message = (request_id, INTERNAL_ERROR, repr(exc))
            with send_lock:
                try:
                    pipe.send(message)
                except (BrokenPipeError, OSError):
                    pass

        while True:
            try:
                item = pipe.recv()
            except (EOFError, OSError):
                return
            if len(item) == 5:
                kind, request_id, robot, packed, meta = item
            else:
                kind, request_id, robot, packed = item
                meta = None
            if kind == "ready":
                ready.release()
                continue
            if kind == "disconnect":
                disc_fn = getattr(engine, "disconnect_robot", None)
                if callable(disc_fn):
                    disc_s = meta.get("disconnected_at") if isinstance(meta, dict) else None
                    disc_fn(robot, disconnected_at=disc_s)
                continue
            try:
                with reader_lock:
                    tensors = reader.unpack(packed)
                budget_ms = meta.get("budget_ms") if isinstance(meta, dict) else None
                received_at = meta.get("received_at") if isinstance(meta, dict) else None
                submit_kwargs: dict[str, Any] = {"robot": robot}
                if budget_ms is not None:
                    submit_kwargs["budget_ms"] = float(budget_ms)
                if received_at is not None:
                    submit_kwargs["arrival_s"] = float(received_at)
                future = engine.submit(PreparedRequest(tensors), **submit_kwargs)
            except Exception as exc:  # noqa: BLE001
                with send_lock:
                    pipe.send((request_id, INTERNAL_ERROR, repr(exc)))
                continue
            future.add_done_callback(lambda f, request_id=request_id: reply(request_id, f))

    for pipe in pipes:
        threading.Thread(target=bridge, args=(pipe,), name="xinfer-bridge", daemon=True).start()
    for _ in processes:
        ready.acquire()
    print(f"XINFER READY {args.host}:{args.port} frontends={len(processes)}", flush=True)

    stop = threading.Event()
    for signal_number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signal_number, lambda *_: stop.set())
    reason = None
    while not stop.is_set() and all(p.is_alive() for p in processes):
        reason = engine.health(hang_timeout=args.hang_timeout)
        if engine_metrics is not None:
            engine_metrics.sample(engine)
        if reason is not None:
            logger.error("engine cannot serve (%s); exiting", reason)
            break
        stop.wait(0.5)
    for process in processes:
        process.terminate()  # a frontend answers the requests it received, then exits
    deadline = time.monotonic() + (args.drain_timeout if reason is None else 0)  # a failed engine answers none
    for process in processes:
        process.join(timeout=max(0.0, deadline - time.monotonic()))
    if reason is None and any(p.is_alive() for p in processes):
        reason = f"requests not answered within --drain-timeout {args.drain_timeout:g} s"
        logger.error("%s; exiting", reason)
    if reason is None:  # a failed device may never become idle, and both wait for it
        engine.shutdown()
        with reader_lock:
            reader.close()
    if recorder is not None:
        logger.info("engine requests written to %s", load_profile.write_engine_requests(recorder, engine.stages,
                                                                                       args.profile_dir))
    if metrics_dir is not None:
        _stop_metrics(metrics_dir, metrics_temporary, [process.pid for process in processes] + [os.getpid()])
    logger.info("stopped; dispatches %s", dict(engine.stats))
    logging.shutdown()
    sys.stdout.flush()
    # Skip interpreter finalization: CUDA objects (graphs, pools, host
    # registrations) must not be destroyed after the CUDA context.
    os._exit(0 if stop.is_set() and reason is None else 1)


if __name__ == "__main__":
    main()
