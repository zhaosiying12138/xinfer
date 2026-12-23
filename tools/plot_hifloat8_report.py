"""Generate ICLR/NeurIPS publication-grade SQNR & LIBERO open-loop comparison charts.

Outputs into ``docs/reports/assets/`` (or ``--out-dir``):
- ``sqnr_comparison.{png,svg}``: Faceted Weight & Activation SQNR across stages
  (``Vision Encoder``, ``VLM Prefill``, ``Action Expert``) along layer block index.
- ``open_loop_comparison.{png,svg}``: LIBERO open-loop overall error, grouped DoF
  error breakdown, and horizon error curve across ``MXFP8``, ``HiFloat8 Direct``,
  and ``HiFloat8 Final``.
- ``perf_msprof_comparison.{png,svg}``: Ascend 950DT stage-timed E2E latency,
  multi-robot fleet throughput/knee capacity, and ``msprof`` steady-state kernel
  hardware profile across ``BF16``, ``MXFP8``, ``HiFloat8 Direct Dyn``, and
  ``HiFloat8 Final``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "mxfp8": {"label": "MXFP8 (1x128)", "color": "#0072B2", "ls": "--", "marker": "s"},
    "direct": {"label": "HiFloat8 Direct", "color": "#D55E00", "ls": "-.", "marker": "^"},
    "final": {"label": "HiFloat8 Final", "color": "#009E73", "ls": "-", "marker": "o"},
}

DOF_GROUPS = (
    ("Left Pos\n(x,y,z)", (0, 1, 2)),
    ("Left Rot\n(r,p,y)", (3, 4, 5)),
    ("Left Grip", (6,)),
    ("Right Pos\n(x,y,z)", (7, 8, 9)),
    ("Right Rot\n(r,p,y)", (10, 11, 12)),
    ("Right Grip", (13,)),
)


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
    })


def _aggregate_sqnr_by_block(
    sqnr_data: dict[str, Any],
    stage: str,
    metric_keys: dict[str, str],
) -> tuple[list[int], dict[str, dict[str, np.ndarray]], list[str]]:
    """Aggregate layer SQNR by block_idx: returns (block_ids, {method: {mean,min,max}}, block_types)."""
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    btype_by_idx: dict[int, str] = {}
    for row in sqnr_data.get("linear_layers", []):
        if row.get("stage") != stage:
            continue
        bidx = row.get("block_idx")
        if bidx is None:
            continue
        buckets[int(bidx)].append(row)
        btype_by_idx[int(bidx)] = str(row.get("block_type") or stage)

    block_ids = sorted(buckets.keys())
    keys = list(metric_keys.values())
    series: dict[str, dict[str, list[float]]] = {
        m_name: {"mean": [], "min": [], "max": [], "n_common": []} for m_name in metric_keys
    }
    for bid in block_ids:
        # Cross-method curves share the exact same non-None layer subset within each block
        common_rows = [r for r in buckets[bid] if all(r.get(k) is not None for k in keys)]
        n_common = len(common_rows)
        for m_name, key in metric_keys.items():
            vals = [float(r[key]) for r in common_rows]
            if vals:
                series[m_name]["mean"].append(float(np.mean(vals)))
                series[m_name]["min"].append(float(np.min(vals)))
                series[m_name]["max"].append(float(np.max(vals)))
            else:
                series[m_name]["mean"].append(np.nan)
                series[m_name]["min"].append(np.nan)
                series[m_name]["max"].append(np.nan)
            series[m_name]["n_common"].append(float(n_common))
    series_arrays = {
        m_name: {k: np.asarray(v, dtype=np.float64) for k, v in d.items()} for m_name, d in series.items()
    }
    block_types = [btype_by_idx[bid] for bid in block_ids]
    return block_ids, series_arrays, block_types


def _sqnr_row_ylim(
    data: dict[str, Any],
    m_keys: dict[str, str],
    r_idx: int,
    stages: tuple[str, ...] = ("vision", "prefill", "action"),
) -> tuple[float, float] | None:
    """Compute a shared row y-range covering plotted means (and direct/final min envelopes for activation rows)."""
    chunks: list[np.ndarray] = []
    for st_key in stages:
        _, series, _ = _aggregate_sqnr_by_block(data, st_key, m_keys)
        for m_name in m_keys:
            chunks.append(series[m_name]["mean"])
        if r_idx in (1, 3):
            for m_name in ("direct", "final"):
                if m_name in series:
                    chunks.append(series[m_name]["min"])
    non_empty = [c for c in chunks if c.size > 0]
    if not non_empty:
        return None
    all_vals = np.concatenate(non_empty)
    vals = all_vals[~np.isnan(all_vals)]
    if vals.size == 0:
        return None
    lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo
    pad = 0.08 * span if span > 0.0 else 0.05
    return (lo - pad, hi + pad)


def _direct_act_plot_spec(data: dict[str, Any]) -> tuple[str, str, str]:
    """Return ``(metric_key, legend_label, row_tag)`` for Direct activation SQNR matching its true numerics."""
    if data.get("direct_act_mode") == "static_calibrated":
        return "a_sqnr_hf8_direct_db", "HiFloat8 Direct", ""
    rows = data.get("linear_layers") or []
    if any(r.get("a_sqnr_hf8_direct_dynamic_db") is not None for r in rows):
        return "a_sqnr_hf8_direct_dynamic_db", "HiFloat8 Direct Dyn", " (Direct: per-batch Dyn)"
    # Legacy JSONs predate static Direct keys: their a_sqnr_hf8_direct_db was per-batch dynamic amax/16.
    return "a_sqnr_hf8_direct_db", "HiFloat8 Direct Dyn", " (Direct: per-batch Dyn)"


def plot_sqnr_comparison(
    sqnr_05: dict[str, Any],
    sqnr_nano: dict[str, Any],
    out_dir: Path,
    *,
    sqnr_ylim: dict[int, tuple[float, float]] | None = None,
) -> list[Path]:
    """Generate Figure 1: Multi-panel faceted Weight & Activation SQNR across models & stages.

    Uses common non-None layer subsets per block for cross-method mean/min/max. Default y-limits
    are computed per row from the plotted means (and direct/final ``min`` envelopes on activation
    rows) with margin so data is never clipped by hardcoded ranges; ``sqnr_ylim`` (row index 0..3
    -> ``(lo, hi)``) optionally overrides specific rows.
    """
    _setup_style()
    fig, axes = plt.subplots(4, 3, figsize=(15.0, 11.6), constrained_layout=False)
    fig.subplots_adjust(top=0.90, bottom=0.055, left=0.065, right=0.985, hspace=0.42, wspace=0.16)

    w_keys = {
        "mxfp8": "w_sqnr_mxfp8_db",
        "direct": "w_sqnr_hf8_direct_db",
        "final": "w_sqnr_hf8_final_db",
    }

    rows_spec = []
    act_direct_labels = []
    for data, prefix in ((sqnr_05, "WALL-OSS-0.5"), (sqnr_nano, "WALL-OSS-1.0-Nano")):
        a_key, d_lbl, row_tag = _direct_act_plot_spec(data)
        a_keys = {"mxfp8": "a_sqnr_mxfp8_db", "direct": a_key, "final": "a_sqnr_hf8_final_db"}
        rows_spec.append((data, f"{prefix}\nWeight SQNR (dB)", w_keys, "HiFloat8 Direct"))
        rows_spec.append((data, f"{prefix}\nActivation SQNR (dB){row_tag}", a_keys, d_lbl))
        act_direct_labels.append(d_lbl)

    overrides = sqnr_ylim or {}
    row_ylims: dict[int, tuple[float, float] | None] = {
        r_idx: (overrides[r_idx] if r_idx in overrides else _sqnr_row_ylim(data, m_keys, r_idx))
        for r_idx, (data, _, m_keys, _) in enumerate(rows_spec)
    }
    stages_spec = [
        ("vision", "Vision Encoder"),
        ("prefill", "VLM Prefill"),
        ("action", "Action Expert"),
    ]

    legend_handles = None
    for r_idx, (data, row_ylabel, m_keys, direct_lbl) in enumerate(rows_spec):
        for c_idx, (st_key, st_title) in enumerate(stages_spec):
            ax = axes[r_idx, c_idx]
            bids, series, btypes = _aggregate_sqnr_by_block(data, st_key, m_keys)
            x = np.asarray(bids, dtype=np.int32)

            if data is sqnr_nano and st_key in ("prefill", "action"):
                for bid, bt in zip(bids, btypes):
                    if "full_attn" in bt:
                        ax.axvspan(bid - 0.42, bid + 0.42, color="#E2E8F0", alpha=0.55, zorder=0)

            handles = []
            for m_name in ("mxfp8", "direct", "final"):
                st = PALETTE[m_name]
                y = series[m_name]["mean"]
                ymin = series[m_name]["min"]
                if np.all(np.isnan(y)):
                    continue
                valid = ~np.isnan(y)
                lw = 2.0 if m_name == "final" else 1.45
                zo = 4 if m_name == "final" else 2
                lbl = direct_lbl if m_name == "direct" else st["label"]
                (line,) = ax.plot(
                    x[valid],
                    y[valid],
                    color=st["color"],
                    linestyle=st["ls"],
                    linewidth=lw,
                    label=lbl,
                    zorder=zo,
                )
                handles.append(line)
                if m_name in ("direct", "final") and r_idx in (1, 3):
                    ax.fill_between(
                        x[valid],
                        ymin[valid],
                        y[valid],
                        color=st["color"],
                        alpha=0.11 if m_name == "final" else 0.07,
                        zorder=1,
                    )
            if legend_handles is None and len(handles) == 3:
                legend_handles = handles

            ylim = row_ylims[r_idx]
            if ylim is not None:
                ax.set_ylim(*ylim)
            if len(x) > 0:
                step = 4 if len(x) <= 28 else 8
                ax.set_xticks(list(range(0, int(x.max()) + 1, step)))
                ax.set_xlim(-0.6, float(x.max()) + 0.6)
            if r_idx == 0:
                ax.set_title(f"0.5 — {st_title} (Blocks 0..{len(x) - 1})")
            elif r_idx == 2:
                extra = " [Gray=Full Attn, White=GDN]" if st_key in ("prefill", "action") else ""
                ax.set_title(f"1.0-Nano — {st_title}{extra}", fontsize=9.3)
            if c_idx == 0:
                ax.set_ylabel(row_ylabel, fontsize=9.0, fontweight="bold")
            if r_idx in (0, 2):
                ax.tick_params(labelbottom=False)
            elif r_idx in (1, 3):
                ax.tick_params(labelbottom=True)
                ax.set_xlabel("Block Index")

    if legend_handles:
        shared_direct_lbl = (
            act_direct_labels[0]
            if act_direct_labels[0] == act_direct_labels[1]
            else "HiFloat8 Direct / Dyn (see row tag)"
        )
        legend_handles[1] = Line2D(
            [0], [0], color=PALETTE["direct"]["color"], linestyle=PALETTE["direct"]["ls"],
            linewidth=1.45, label=shared_direct_lbl,
        )
        fig.legend(
            handles=legend_handles[:3],
            loc="upper center",
            bbox_to_anchor=(0.52, 0.962),
            ncol=3,
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
        )
    fig.suptitle(
        "Per-Tensor HiFloat8 (Direct & Final MSE+SwiGLU) vs MXFP8 (1x128): Weight & Activation SQNR by VLA Stage",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ext in ("png", "svg"):
        out_path = out_dir / f"sqnr_comparison.{ext}"
        fig.savefig(out_path, dpi=220 if ext == "png" else None)
        written.append(out_path)
    plt.close(fig)
    return written


def _extract_mode_series(
    ol_data: dict[str, Any],
    mode_map: dict[str, str],
) -> dict[str, dict[str, Any]]:
    modes = ol_data.get("modes", {})
    out: dict[str, dict[str, Any]] = {}
    for canonical, m_key in mode_map.items():
        if m_key in modes:
            out[canonical] = modes[m_key]
    return out


def plot_open_loop_comparison(
    ol_05: dict[str, Any],
    ol_nano: dict[str, Any],
    out_dir: Path,
    *,
    mode_map_05: dict[str, str],
    mode_map_nano: dict[str, str],
    labels_05: dict[str, str] | None = None,
    labels_nano: dict[str, str] | None = None,
) -> list[Path]:
    """Generate Figure 2: Overall, Grouped-DoF, and Action Horizon LIBERO Open-Loop Error."""
    _setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.8), constrained_layout=False)
    fig.subplots_adjust(top=0.86, bottom=0.11, left=0.06, right=0.985, hspace=0.40, wspace=0.22)

    specs = [
        ("WALL-OSS-0.5 (40 LIBERO Trajectories)", ol_05, mode_map_05, labels_05 or {}),
        ("WALL-OSS-1.0-Nano (40 LIBERO Trajectories)", ol_nano, mode_map_nano, labels_nano or {}),
    ]
    method_order = ("mxfp8", "direct", "final")

    for row_idx, (title_prefix, ol_data, m_map, custom_lbls) in enumerate(specs):
        series = _extract_mode_series(ol_data, m_map)
        avail = [m for m in method_order if m in series]

        # Col 0: Unwrapped MAE & Continuous MAE
        ax0 = axes[row_idx, 0]
        x_pos = np.arange(len(avail))
        width = 0.36
        unw_vals = [float(series[m]["vs_bf16_unwrapped"]["mae"]) for m in avail]
        cont_vals = [float(series[m]["vs_bf16_continuous"]["mae"]) for m in avail]
        colors = [PALETTE[m]["color"] for m in avail]
        bars1 = ax0.bar(x_pos - width / 2, unw_vals, width, color=colors, alpha=0.92, label="Unwrapped MAE")
        bars2 = ax0.bar(
            x_pos + width / 2, cont_vals, width, color=colors, alpha=0.42, hatch="//", edgecolor=colors,
            label="Continuous MAE",
        )
        for b in bars1:
            ax0.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + max(unw_vals) * 0.015,
                f"{b.get_height():.4f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
        for b in bars2:
            ax0.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + max(unw_vals) * 0.015,
                f"{b.get_height():.4f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
            )
        ax0.set_xticks(x_pos)
        ax0.set_xticklabels([custom_lbls.get(m, PALETTE[m]["label"]) for m in avail], fontsize=8.3)
        ax0.set_ylabel("MAE vs BF16 Ref")
        ax0.set_ylim(0, max(unw_vals + cont_vals) * 1.30)
        ax0.set_title(f"{title_prefix}\nOverall Action MAE")
        if row_idx == 0:
            ax0.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.6, columnspacing=1.0)

        # Col 1: Grouped DoF Error Breakdown
        ax1 = axes[row_idx, 1]
        gx = np.arange(len(DOF_GROUPS))
        bw = 0.78 / max(1, len(avail))
        max_dof = 0.0
        for idx, m in enumerate(avail):
            pdim = series[m]["vs_bf16_unwrapped"]["per_dim"]
            gvals = [float(np.mean([pdim[d]["mae"] for d in dims])) for _, dims in DOF_GROUPS]
            max_dof = max(max_dof, max(gvals))
            offset = (idx - (len(avail) - 1) / 2.0) * bw
            ax1.bar(gx + offset, gvals, bw, color=PALETTE[m]["color"], alpha=0.88, label=PALETTE[m]["label"])
        ax1.set_xticks(gx)
        ax1.set_xticklabels([g[0] for g in DOF_GROUPS], fontsize=8.0)
        ax1.set_ylabel("Mean Unwrapped MAE")
        ax1.set_ylim(0, max_dof * 1.18)
        ax1.set_title("Per-DoF Group Error Breakdown")

        # Col 2: Error Across Action Horizon Step 0..H-1
        ax2 = axes[row_idx, 2]
        for m in avail:
            ph = series[m]["vs_bf16_unwrapped"].get("per_horizon", [])
            if not ph:
                continue
            steps = [int(h["step"]) for h in ph]
            maes = [float(h["mae"]) for h in ph]
            st = PALETTE[m]
            ax2.plot(
                steps,
                maes,
                color=st["color"],
                linestyle=st["ls"],
                linewidth=2.0 if m != "mxfp8" else 1.7,
                marker=st["marker"],
                markersize=3.8 if len(steps) > 20 else 4.4,
                markevery=max(1, len(steps) // 8),
                label=st["label"],
            )
        ax2.set_xlabel("Action Chunk Horizon Step")
        ax2.set_ylabel("Unwrapped MAE")
        ax2.set_title("Action Chunk Horizon Trajectory")

    handles, labels = axes[0, 2].get_legend_handles_labels()
    fig.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.945),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
    )
    fig.suptitle(
        "LIBERO Open-Loop Action Accuracy: MXFP8 (1x128) vs Per-Tensor HiFloat8 (Direct & Final)",
        fontsize=12.5,
        fontweight="bold",
        y=0.988,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ext in ("png", "svg"):
        out_path = out_dir / f"open_loop_comparison.{ext}"
        fig.savefig(out_path, dpi=220 if ext == "png" else None)
        written.append(out_path)
    plt.close(fig)
    return written


def _num_or_none(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, dict):
        for k in ("p50", "p50_ms", "median", "median_ms", "ms"):
            if isinstance(v.get(k), (int, float)):
                return float(v[k])
    return None


def _load_json_file(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _extract_stage_entry(perf: dict[str, Any]) -> dict[str, float | None]:
    stages = perf.get("stages") if isinstance(perf.get("stages"), dict) else {}
    out: dict[str, float | None] = {}
    for k in ("vision", "prefill", "action"):
        v = perf.get(k, perf.get(f"{k}_ms"))
        if v is None and k in stages:
            v = stages[k]
        out[k] = _num_or_none(v)
    ssum = _num_or_none(perf.get("stage_sum"))
    vals = [out["vision"], out["prefill"], out["action"]]
    if ssum is None and all(v is not None for v in vals):
        ssum = float(sum(vals))
    out["stage_sum"] = ssum
    return out


def _extract_req_e2e(req: dict[str, Any]) -> tuple[float | None, str]:
    src = req
    if "total_ms" not in src and isinstance(src.get("latency"), dict):
        src = src["latency"]
    p50 = _num_or_none(src.get("total_ms"))
    if p50 is None:
        p50 = _num_or_none(req.get("total_ms_p50"))
    n_samples = None
    samples = src.get("samples")
    if isinstance(samples, dict) and isinstance(samples.get("total_ms"), list):
        n_samples = len(samples["total_ms"])
    elif isinstance(req.get("runs"), (int, float)):
        n_samples = int(req["runs"])
    return p50, (f"{n_samples} runs" if n_samples else "")


def _extract_fleet_entry(f: dict[str, Any]) -> tuple[float | None, str]:
    for k in ("clean_rps", "rps", "throughput_rps", "peak_rps", "fleet_rps"):
        v = _num_or_none(f.get(k))
        if v is not None:
            note = str(f.get("note") or f.get("label") or "")
            return v, note
    load = f.get("load")
    if isinstance(load, dict):
        rps_vals: list[float] = []
        for rounds in load.values():
            if isinstance(rounds, list):
                for r in rounds:
                    if isinstance(r, dict) and isinstance(r.get("throughput_rps"), (int, float)):
                        rps_vals.append(float(r["throughput_rps"]))
        if rps_vals:
            cap = f.get("capacity")
            cap_s = f"{cap[0]}r" if isinstance(cap, (list, tuple)) and cap and cap[0] is not None else ""
            return max(rps_vals), cap_s or "max measured"
    return None, ""


def _parse_msprof_csvs(csv_paths: list[Path]) -> dict[str, Any]:
    total_us = 0.0
    count = 0
    for path in csv_paths:
        with path.open("r", newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            fields = list(reader.fieldnames or [])
            col = None
            for cand in ("Duration(us)", "Task Duration(us)", "Duration (us)", "dur(us)", "duration_us"):
                if cand in fields:
                    col = cand
                    break
            if col is None:
                for f_name in fields:
                    fl = f_name.lower()
                    if "duration" in fl and "us" in fl:
                        col = f_name
                        break
            if col is None:
                raise ValueError(f"no duration column found in msprof CSV {path} (headers={fields})")
            for row in reader:
                first_val = str(next(iter(row.values()), "")).strip().lower()
                if first_val in ("total", "total duration", "summary"):
                    continue
                raw = row.get(col)
                if raw is None or not str(raw).strip():
                    continue
                try:
                    dv = float(str(raw).strip())
                except ValueError:
                    continue
                total_us += dv
                count += 1
    if count == 0:
        raise ValueError(f"no task rows with numeric durations found in {csv_paths!r}")
    return {"tasks": int(count), "kernel_sum_ms": float(total_us / 1000.0)}


def load_msprof_summary(source: Any) -> dict[str, Any]:
    """Load measured msprof ``tasks`` and ``kernel_sum_ms`` from a summary dict, JSON, CSV, or export dir.

    Never substitutes ``stage_sum`` or hardcoded numbers: raises ``ValueError`` when measured fields are absent.
    """
    if isinstance(source, dict):
        src = (
            source["summary"]
            if isinstance(source.get("summary"), dict) and "kernel_sum_ms" not in source
            else source
        )
        tasks = src.get("tasks", src.get("num_tasks", src.get("task_count")))
        ksum = src.get("kernel_sum_ms", src.get("ksum_ms"))
        if tasks is None or ksum is None:
            raise ValueError("msprof summary must contain measured 'tasks' and 'kernel_sum_ms' (never stage_sum)")
        out: dict[str, Any] = {"tasks": int(tasks), "kernel_sum_ms": float(ksum)}
        for opt in ("mac_pct", "note"):
            if src.get(opt) is not None:
                out[opt] = src[opt]
        return out
    p = Path(source)
    if p.is_dir():
        csvs = sorted(p.rglob("op_summary*.csv")) or sorted(p.rglob("task_time*.csv"))
        if csvs:
            return _parse_msprof_csvs(csvs)
        for jname in ("msprof_summary.json", "summary.json"):
            if (p / jname).is_file():
                return load_msprof_summary(p / jname)
        raise ValueError(f"no exported op_summary/task_time CSV or msprof summary JSON found in {p}")
    if p.is_file() and p.suffix.lower() == ".json":
        return load_msprof_summary(_load_json_file(p))
    if p.is_file() and p.suffix.lower() == ".csv":
        return _parse_msprof_csvs([p])
    raise ValueError(f"msprof source {p} is not an existing JSON/CSV file or export directory")


_PERF_MODEL_SPECS = (
    (("wall-oss-0.5", "05", "0.5"), "WALL-OSS-0.5"),
    (("wall-oss-1.0-nano", "nano", "1.0-nano"), "WALL-OSS-1.0-Nano"),
)
_BAR_COLORS = ("#64748B", "#0072B2", "#D55E00", "#009E73", "#56B4E9", "#CC79A7")
_STAGE_COLORS = {"vision": "#0072B2", "prefill": "#009E73", "action": "#E69F00", "stage_sum": "#0F172A"}
_MODE_DEFAULT_LABELS = {
    "bf16": "BF16",
    "mxfp8": "MXFP8",
    "hf8_direct_dyn": "HF8 Direct Dyn",
    "hf8_final": "HF8 Final",
}


def _model_submap(mapping: dict | None, aliases: tuple[str, ...]) -> dict:
    if not isinstance(mapping, dict):
        return {}
    for k in aliases:
        v = mapping.get(k)
        if isinstance(v, dict):
            return v
    return {}


def _ordered_modes(*dicts: dict) -> list[str]:
    union: list[str] = []
    for d in dicts:
        for k in d:
            if k not in union:
                union.append(k)
    pref = ("bf16", "mxfp8", "hf8_direct_dyn", "hf8_final")
    return [k for k in pref if k in union] + [k for k in union if k not in pref]


def _mode_label(mode_key: str, custom: dict[str, str]) -> str:
    if mode_key in custom:
        return custom[mode_key]
    return _MODE_DEFAULT_LABELS.get(mode_key, str(mode_key).replace("_", " "))


def plot_perf_msprof_comparison(
    out_dir: Path,
    *,
    stage_perf: dict[str, dict[str, str | Path]] | None = None,
    req_latency: dict[str, dict[str, str | Path]] | None = None,
    fleet_perf: dict[str, dict[str, str | Path]] | None = None,
    msprof_data: dict[str, dict[str, Any]] | None = None,
    mode_labels: dict[str, str] | None = None,
) -> list[Path]:
    """Generate Figure 3 from supplied measured JSON/CSV sources (zero hardcoded benchmark numbers).

    Sources and statistical semantics per column:
    - Col 0 (side-by-side non-stacked bars, never cross-run residual stacking):
      ``stage_perf`` maps model -> mode -> stage-timing perf JSON path; reads ``vision``/``prefill``/
      ``action`` stage P50 values (top-level or nested ``stages``) and ``stage_sum`` from that SAME
      file (or sum of its three stage P50s when ``stage_sum`` is absent). ``req_latency`` maps
      model -> mode -> request-latency JSON path; reads ``total_ms.p50`` (top-level or ``latency``)
      and labels it ``E2E P50 (req_lat)`` with run count when available. Percentages are computed
      only relative to a measured ``bf16`` E2E ``total_ms.p50`` on this same E2E series when a
      ``bf16`` entry exists (otherwise only ``total_ms.p50`` values are labeled, no percentages).
      No cross-run residual bar is added.
    - Col 1 ``fleet_perf``: model -> mode -> fleet JSON path with ``clean_rps``/``rps``/
      ``throughput_rps`` (or ``row.json`` ``load`` rounds' ``throughput_rps`` max) and optional ``note``.
    - Col 2 ``msprof_data``: model -> mode -> summary dict with measured ``tasks`` and
      ``kernel_sum_ms`` (optional ``mac_pct``/``note``), JSON path with those fields, exported
      ``op_summary*.csv``/``task_time*.csv`` CSV path, or msprof export directory containing them.
      Never fills ``stage_sum`` or legacy task counts. Panels without supplied data show an
      explicit placeholder text and draw no bars.
    """
    _setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.2), constrained_layout=False)
    fig.subplots_adjust(top=0.84, bottom=0.11, left=0.055, right=0.985, hspace=0.44, wspace=0.23)

    ml = mode_labels or {}

    for row_idx, (aliases, title_prefix) in enumerate(_PERF_MODEL_SPECS):
        # Col 0: non-stacked stage components + stage_sum alongside independent E2E P50
        ax0 = axes[row_idx, 0]
        st_map = _model_submap(stage_perf, aliases)
        req_map = _model_submap(req_latency, aliases)
        modes = _ordered_modes(st_map, req_map)
        entries0 = []
        for m in modes:
            st = _extract_stage_entry(_load_json_file(st_map[m])) if m in st_map else None
            if m in req_map:
                tot, s_note = _extract_req_e2e(_load_json_file(req_map[m]))
            else:
                tot, s_note = None, ""
            has_st = st is not None and any(st[k] is not None for k in ("vision", "prefill", "action", "stage_sum"))
            if has_st or tot is not None:
                entries0.append((m, st if has_st else None, tot, s_note))

        if not entries0:
            ax0.text(
                0.5, 0.5, "No measured perf JSON supplied\n(pass --perf-json / --req-lat-json)",
                ha="center", va="center", fontsize=9.0, color="#475569", transform=ax0.transAxes,
            )
            ax0.set_title(f"{title_prefix}\nLatency (no data loaded)", fontsize=9.5)
            ax0.set_xticks([])
            ax0.set_ylim(0, 1)
        else:
            xs = np.arange(len(entries0), dtype=np.float64) * 1.15
            bar_w = 0.10
            st_offsets = {"vision": -0.30, "prefill": -0.19, "action": -0.08, "stage_sum": 0.03}
            max_h = 0.0
            # Percentages are relative to BF16 E2E ONLY when a measured bf16 total_ms.p50 is present
            bf16_tot = next((e[2] for e in entries0 if str(e[0]).lower() == "bf16" and e[2] is not None), None)
            for idx, (m, st, tot, s_note) in enumerate(entries0):
                xc = xs[idx]
                if st is not None:
                    for sk in ("vision", "prefill", "action", "stage_sum"):
                        val = st.get(sk)
                        if val is None:
                            continue
                        ax0.bar(
                            xc + st_offsets[sk], val, bar_w,
                            color=_STAGE_COLORS[sk], alpha=0.92,
                            hatch="//" if sk == "stage_sum" else "",
                        )
                        ax0.text(
                            xc + st_offsets[sk], val, f"{val:.1f}",
                            ha="center", va="bottom", fontsize=6.2,
                            fontweight="bold" if sk == "stage_sum" else "normal",
                        )
                        max_h = max(max_h, float(val))
                if tot is not None:
                    e2e_x = xc + 0.19
                    ax0.bar(e2e_x, tot, 0.13, color="#94A3B8", edgecolor="#0F172A", alpha=0.95)
                    lbl = f"{tot:.2f}"
                    if bf16_tot is not None and bf16_tot > 0 and str(m).lower() != "bf16":
                        pct = (tot - bf16_tot) / bf16_tot * 100.0
                        lbl = f"{tot:.2f}\n({pct:+.1f}%)"
                    if s_note:
                        lbl += f"\n({s_note})"
                    ax0.text(e2e_x, tot, lbl, ha="center", va="bottom", fontsize=6.8, fontweight="bold")
                    max_h = max(max_h, float(tot))
            ax0.set_xticks(xs)
            ax0.set_xticklabels([_mode_label(m, ml) for m, _, _, _ in entries0], fontsize=7.8)
            ax0.set_ylabel("Latency (ms)")
            ax0.set_ylim(0, max_h * 1.35 if max_h > 0 else 1.0)
            ax0.set_xlim(float(xs[0]) - 0.6, float(xs[-1]) + 0.6)
            ax0.set_title(f"{title_prefix}\nStage P50 & E2E P50 (separate bars)", fontsize=9.5)
            ax0.legend(
                handles=[
                    Patch(color=_STAGE_COLORS["vision"], label="Vision"),
                    Patch(color=_STAGE_COLORS["prefill"], label="Prefill"),
                    Patch(color=_STAGE_COLORS["action"], label="Action"),
                    Patch(facecolor=_STAGE_COLORS["stage_sum"], hatch="//", label="stage_sum"),
                    Patch(facecolor="#94A3B8", edgecolor="#0F172A", label="E2E P50 (req_lat)"),
                ],
                loc="upper right", ncol=2, fontsize=6.8, frameon=True,
            )

        # Col 1: fleet throughput from fleet JSON
        ax1 = axes[row_idx, 1]
        fl_map = _model_submap(fleet_perf, aliases)
        fl_entries = []
        for m in _ordered_modes(fl_map):
            rps, note = _extract_fleet_entry(_load_json_file(fl_map[m]))
            if rps is not None:
                fl_entries.append((m, rps, note))
        if not fl_entries:
            ax1.text(
                0.5, 0.5, "No measured fleet JSON supplied\n(pass --fleet-json)",
                ha="center", va="center", fontsize=9.0, color="#475569", transform=ax1.transAxes,
            )
            ax1.set_title(f"{title_prefix}\nFleet Throughput (no data loaded)", fontsize=9.5)
            ax1.set_xticks([])
            ax1.set_ylim(0, 1)
        else:
            x1 = np.arange(len(fl_entries))
            tput = [e[1] for e in fl_entries]
            colors1 = [_BAR_COLORS[i % len(_BAR_COLORS)] for i in range(len(fl_entries))]
            bars1 = ax1.bar(x1, tput, 0.54, color=colors1, alpha=0.92)
            for idx, b in enumerate(bars1):
                note = fl_entries[idx][2]
                txt = f"{b.get_height():.1f}" + (f"\n{note}" if note else "")
                ax1.text(
                    b.get_x() + b.get_width() / 2, b.get_height(), txt,
                    ha="center", va="bottom", fontsize=7.4, fontweight="bold",
                )
            ax1.set_xticks(x1)
            ax1.set_xticklabels([_mode_label(e[0], ml) for e in fl_entries], fontsize=8.0)
            ax1.set_ylabel("Throughput (req/s)")
            max_t = max(tput)
            ax1.set_ylim(0, max_t * 1.28 if max_t > 0 else 1.0)
            ax1.set_title(f"{title_prefix}\nFleet Throughput (measured JSON)", fontsize=9.5)

        # Col 2: msprof KernelSum from measured summary JSON or exported CSV
        ax2 = axes[row_idx, 2]
        ms_map = _model_submap(msprof_data, aliases)
        ms_entries = []
        for m in _ordered_modes(ms_map):
            summary = load_msprof_summary(ms_map[m])
            ms_entries.append((m, summary))
        if not ms_entries:
            ax2.text(
                0.5, 0.5,
                "No measured msprof KernelSum supplied\n"
                "(--msprof-json with measured tasks & kernel_sum_ms;\nno stage_sum substituted)",
                ha="center", va="center", fontsize=8.5, color="#475569", transform=ax2.transAxes,
            )
            ax2.set_title(f"{title_prefix}\nmsprof KernelSum (no data loaded)", fontsize=9.5)
            ax2.set_xticks([])
            ax2.set_ylim(0, 1)
        else:
            x2 = np.arange(len(ms_entries))
            ksum = [float(e[1]["kernel_sum_ms"]) for e in ms_entries]
            colors2 = [_BAR_COLORS[i % len(_BAR_COLORS)] for i in range(len(ms_entries))]
            bars2 = ax2.bar(x2, ksum, 0.56, color=colors2, alpha=0.92)
            for idx, b in enumerate(bars2):
                sm = ms_entries[idx][1]
                note = str(sm.get("note")) if sm.get("note") is not None else f"{int(sm['tasks']):,}t"
                if sm.get("mac_pct") is not None:
                    note += f"\n{float(sm['mac_pct']):.0f}% mac"
                ax2.text(
                    b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{b.get_height():.2f}\n{note}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                )
            ax2.set_xticks(x2)
            ax2.set_xticklabels([_mode_label(e[0], ml) for e in ms_entries], fontsize=7.8)
            ax2.set_ylabel("msprof KernelSum (ms)")
            max_k = max(ksum)
            ax2.set_ylim(0, max_k * 1.30 if max_k > 0 else 1.0)
            ax2.set_title(f"{title_prefix}\nmsprof Steady-State KernelSum (measured)", fontsize=9.5)

    fig.suptitle(
        "Ascend Runtime Performance & msprof (plotted only from supplied measured JSON/CSV sources)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ext in ("png", "svg"):
        out_path = out_dir / f"perf_msprof_comparison.{ext}"
        fig.savefig(out_path, dpi=220 if ext == "png" else None)
        written.append(out_path)
    plt.close(fig)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqnr-05", type=Path, default=None)
    parser.add_argument("--sqnr-nano", type=Path, default=None)
    parser.add_argument("--ol-05", type=Path, default=None)
    parser.add_argument("--ol-nano", type=Path, default=None)
    parser.add_argument("--perf-only", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/reports/assets"))
    parser.add_argument("--mxfp8-mode-05", default="mxfp8_all3")
    parser.add_argument("--direct-mode-05", default="hf8_dc_raw_static")
    parser.add_argument("--final-mode-05", default="hf8_final")
    parser.add_argument("--direct-mode-nano", default="hf8_dc_raw_attn1")
    parser.add_argument("--final-mode-nano", default="hf8_final")
    parser.add_argument("--sqnr-ylim", default=None, help='Optional JSON dict {"0": [lo, hi]} row ylim overrides')
    parser.add_argument("--perf-json", default=None, help="JSON dict or path: {model: {mode: perf stage JSON path}}")
    parser.add_argument(
        "--req-lat-json", default=None, help="JSON dict or path: {model: {mode: request-lat JSON path}}"
    )
    parser.add_argument("--fleet-json", default=None, help="JSON dict or path: {model: {mode: fleet JSON path}}")
    parser.add_argument(
        "--msprof-json", default=None, help="JSON dict or path: {model: {mode: msprof summary/CSV/export}}"
    )
    args = parser.parse_args(argv)

    def _parse_map_arg(raw: str | None) -> dict:
        if not raw:
            return {}
        s = raw.strip()
        if s.startswith("{"):
            return json.loads(s)
        return json.loads(Path(raw).read_text(encoding="utf-8"))

    written: list[Path] = []
    if not args.perf_only:
        if not (args.sqnr_05 and args.sqnr_nano and args.ol_05 and args.ol_nano):
            parser.error("--sqnr-05, --sqnr-nano, --ol-05, and --ol-nano are required unless --perf-only is set")
        sqnr_05 = json.loads(args.sqnr_05.read_text(encoding="utf-8"))
        sqnr_nano = json.loads(args.sqnr_nano.read_text(encoding="utf-8"))
        ol_05 = json.loads(args.ol_05.read_text(encoding="utf-8"))
        ol_nano = json.loads(args.ol_nano.read_text(encoding="utf-8"))
        sqnr_ylim = None
        if args.sqnr_ylim:
            sqnr_ylim = {
                int(k): (float(v[0]), float(v[1])) for k, v in json.loads(args.sqnr_ylim).items()
            }

        written.extend(plot_sqnr_comparison(sqnr_05, sqnr_nano, args.out_dir, sqnr_ylim=sqnr_ylim))
        written.extend(plot_open_loop_comparison(
            ol_05,
            ol_nano,
            args.out_dir,
            mode_map_05={
                "mxfp8": args.mxfp8_mode_05,
                "direct": args.direct_mode_05,
                "final": args.final_mode_05,
            },
            mode_map_nano={
                "mxfp8": "mxfp8",
                "direct": args.direct_mode_nano,
                "final": args.final_mode_nano,
            },
            labels_05={
                "mxfp8": "MXFP8\n(1x128, All-3)" if args.mxfp8_mode_05 == "mxfp8_all3" else "MXFP8\n(1x128, V+P)",
                "direct": "HF8 Direct\n(Static amax)",
                "final": "HF8 Final\n(MSE+SwiGLU)",
            },
            labels_nano={
                "mxfp8": "MXFP8\n(1x128, V+P)",
                "direct": "HF8 Direct\n(Static amax)",
                "final": "HF8 Final\n(MSE+SwiGLU)",
            },
        ))
    # Never overwrite existing Figure 3 with empty placeholder panels during SQNR/open-loop regeneration:
    # draw & write Figure 3 only on explicit --perf-only or when at least one perf/msprof input is supplied.
    perf_inputs = (args.perf_json, args.req_lat_json, args.fleet_json, args.msprof_json)
    if args.perf_only or any(perf_inputs):
        written.extend(plot_perf_msprof_comparison(
            args.out_dir,
            stage_perf=_parse_map_arg(args.perf_json),
            req_latency=_parse_map_arg(args.req_lat_json),
            fleet_perf=_parse_map_arg(args.fleet_json),
            msprof_data=_parse_map_arg(args.msprof_json),
        ))
    for p in written:
        print(f"wrote {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
