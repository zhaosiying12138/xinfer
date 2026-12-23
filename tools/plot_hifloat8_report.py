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
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
    series: dict[str, dict[str, np.ndarray]] = {}
    for m_name, key in metric_keys.items():
        means, mins, maxs = [], [], []
        for bid in block_ids:
            vals = [float(r[key]) for r in buckets[bid] if r.get(key) is not None]
            if vals:
                means.append(float(np.mean(vals)))
                mins.append(float(np.min(vals)))
                maxs.append(float(np.max(vals)))
            else:
                means.append(np.nan)
                mins.append(np.nan)
                maxs.append(np.nan)
        series[m_name] = {
            "mean": np.asarray(means, dtype=np.float64),
            "min": np.asarray(mins, dtype=np.float64),
            "max": np.asarray(maxs, dtype=np.float64),
        }
    block_types = [btype_by_idx[bid] for bid in block_ids]
    return block_ids, series, block_types


def plot_sqnr_comparison(
    sqnr_05: dict[str, Any],
    sqnr_nano: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    """Generate Figure 1: Multi-panel faceted Weight & Activation SQNR across models & stages."""
    _setup_style()
    fig, axes = plt.subplots(4, 3, figsize=(15.0, 11.6), constrained_layout=False)
    fig.subplots_adjust(top=0.90, bottom=0.055, left=0.065, right=0.985, hspace=0.42, wspace=0.16)

    w_keys = {
        "mxfp8": "w_sqnr_mxfp8_db",
        "direct": "w_sqnr_hf8_direct_db",
        "final": "w_sqnr_hf8_final_db",
    }
    a_keys = {
        "mxfp8": "a_sqnr_mxfp8_db",
        "direct": "a_sqnr_hf8_direct_db",
        "final": "a_sqnr_hf8_final_db",
    }

    rows_spec = [
        (sqnr_05, "WALL-OSS-0.5\nWeight SQNR (dB)", w_keys, (31.0, 32.0)),
        (sqnr_05, "WALL-OSS-0.5\nActivation SQNR (dB)", a_keys, (26.5, 34.5)),
        (sqnr_nano, "WALL-OSS-1.0-Nano\nWeight SQNR (dB)", w_keys, (31.0, 32.0)),
        (sqnr_nano, "WALL-OSS-1.0-Nano\nActivation SQNR (dB)", a_keys, (28.2, 33.8)),
    ]
    stages_spec = [
        ("vision", "Vision Encoder"),
        ("prefill", "VLM Prefill"),
        ("action", "Action Expert"),
    ]

    legend_handles = None
    for r_idx, (data, row_ylabel, m_keys, ylim) in enumerate(rows_spec):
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
                (line,) = ax.plot(
                    x[valid],
                    y[valid],
                    color=st["color"],
                    linestyle=st["ls"],
                    linewidth=lw,
                    label=st["label"],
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
        fig.legend(
            handles=legend_handles,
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


def plot_perf_msprof_comparison(out_dir: Path) -> list[Path]:
    """Generate Figure 3: Ascend 950DT E2E Stage Latency, Fleet Throughput, & msprof Profile."""
    _setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.2), constrained_layout=False)
    fig.subplots_adjust(top=0.84, bottom=0.11, left=0.055, right=0.985, hspace=0.44, wspace=0.23)

    # Col 0: Stacked stage-timed E2E latency (NPU, NPUGraph replay, CANN 9.3.0)
    stage_colors = {
        "Vision": "#0072B2",
        "Prefill": "#009E73",
        "Action": "#E69F00",
        "Host / Graph": "#94A3B8",
    }
    stage_rows = [
        (
            "WALL-OSS-0.5\nStage-Timed E2E Latency (P50)",
            ["BF16", "MXFP8\n(1x128)", "HF8 Direct\nDyn", "HF8 Final\n(Static)"],
            [
                (13.128, 16.852, 7.448, 7.562, 44.990),
                (18.841, 21.385, 7.434, 7.300, 54.960),
                (11.102, 10.857, 22.655, 6.896, 51.510),
                (7.496, 8.619, 7.078, 6.447, 29.640),
            ],
        ),
        (
            "WALL-OSS-1.0-Nano\nStage-Timed E2E Latency (P50)",
            ["BF16", "MXFP8\n(1x128)", "HF8 Direct\nDyn", "HF8 Final\n(Static)"],
            [
                (4.430, 6.642, 5.468, 7.150, 23.690),
                (4.129, 5.646, 5.469, 7.146, 22.390),
                (5.626, 5.428, 8.873, 6.943, 26.870),
                (4.457, 4.450, 4.959, 5.054, 18.920),
            ],
        ),
    ]

    # Col 1: Multi-robot fleet peak clean throughput (req/s) & capacity
    fleet_rows = [
        (
            "WALL-OSS-0.5\nFleet Peak Throughput & Capacity",
            ["BF16", "MXFP8\n(1x128)", "HF8 Direct\nDyn", "HF8 Final\n(Static)"],
            [34.4, 25.1, 39.8, 59.2],
            ["6r linear\n(0 uf <=6r)", "4r linear\n(0 uf <=5r)", "knee 7r\n(0 err)", "10r linear\n(0 uf <=12r)"],
            ["#64748B", "#0072B2", "#D55E00", "#009E73"],
        ),
        (
            "WALL-OSS-1.0-Nano\nFleet Peak Throughput & Capacity",
            ["BF16", "MXFP8\n(1x128)", "HF8 Direct\nDyn", "HF8 Final\n(Static)"],
            [82.8, 91.3, 82.5, 111.3],
            ["knee 15r", "knee 16r", "15r linear", "knee 20r\n(0 err @21r)"],
            ["#64748B", "#0072B2", "#D55E00", "#009E73"],
        ),
    ]

    # Col 2: msprof steady-state 1-iteration KernelSum (ms) & AI Core MAC %
    msprof_rows = [
        (
            "WALL-OSS-0.5\nmsprof Steady-State KernelSum",
            ["BF16", "MXFP8\n(1x128)", "HF8 Direct\nDyn", "HF8 Final\n(TL Vec)", "HF8 Final"],
            [38.799, 48.863, 45.877, 25.760, 24.225],
            ["2,543t\n76% mac", "2,943t\n67% mac", "3,601t\n78% mac", "2,837t\npure TL", "2,837t\n78% mac"],
            ["#64748B", "#0072B2", "#D55E00", "#56B4E9", "#009E73"],
        ),
        (
            "WALL-OSS-1.0-Nano\nmsprof Steady-State KernelSum",
            ["BF16", "MXFP8\n(1x128)", "HF8 Direct\nDyn", "HF8 Final\n(TL Vec)", "HF8 Final"],
            [17.436, 16.123, 21.101, 15.560, 14.869],
            ["2,156t\n65% mac", "2,194t\n50% mac", "3,217t\n55% mac", "2,278t\npure TL", "2,278t\n59% mac"],
            ["#64748B", "#0072B2", "#D55E00", "#56B4E9", "#009E73"],
        ),
    ]

    stage_handles = None
    for row_idx in range(2):
        # Col 0
        ax0 = axes[row_idx, 0]
        title0, xlabels0, vals0 = stage_rows[row_idx]
        x0 = np.arange(len(xlabels0))
        vis = np.array([v[0] for v in vals0])
        pre = np.array([v[1] for v in vals0])
        act = np.array([v[2] for v in vals0])
        hst = np.array([v[3] for v in vals0])
        tot = np.array([v[4] for v in vals0])
        b_v = ax0.bar(x0, vis, 0.54, color=stage_colors["Vision"], label="Vision")
        b_p = ax0.bar(x0, pre, 0.54, bottom=vis, color=stage_colors["Prefill"], label="Prefill")
        b_a = ax0.bar(x0, act, 0.54, bottom=vis + pre, color=stage_colors["Action"], label="Action")
        b_h = ax0.bar(x0, hst, 0.54, bottom=vis + pre + act, color=stage_colors["Host / Graph"], label="Host / Graph")
        if stage_handles is None:
            stage_handles = [b_v, b_p, b_a, b_h]
        for idx, tval in enumerate(tot):
            lbl = f"{tval:.2f}"
            if idx == 3:
                pct = (tval - tot[0]) / tot[0] * 100.0
                lbl = f"{tval:.2f}\n({pct:+.1f}%)"
            ax0.text(
                idx,
                tval + float(tot.max()) * 0.02,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.7,
                fontweight="bold" if idx == 3 else "normal",
                color="#006B4E" if idx == 3 else "#0F172A",
            )
        ax0.set_xticks(x0)
        ax0.set_xticklabels(xlabels0, fontsize=8.0)
        ax0.set_ylabel("Latency (ms)")
        ax0.set_ylim(0, float(tot.max()) * 1.28)
        ax0.set_title(title0)

        # Col 1
        ax1 = axes[row_idx, 1]
        title1, xlabels1, tput, notes1, colors1 = fleet_rows[row_idx]
        x1 = np.arange(len(xlabels1))
        bars1 = ax1.bar(x1, tput, 0.54, color=colors1, alpha=0.92)
        for idx, (b, note) in enumerate(zip(bars1, notes1)):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + max(tput) * 0.02,
                f"{b.get_height():.1f}\n{note}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold" if idx == len(bars1) - 1 else "normal",
                color="#006B4E" if idx == len(bars1) - 1 else "#0F172A",
            )
        ax1.set_xticks(x1)
        ax1.set_xticklabels(xlabels1, fontsize=7.9)
        ax1.set_ylabel("Clean Throughput (req/s)")
        ax1.set_ylim(0, max(tput) * 1.32)
        ax1.set_title(title1)

        # Col 2
        ax2 = axes[row_idx, 2]
        title2, xlabels2, ksum, notes2, colors2 = msprof_rows[row_idx]
        x2 = np.arange(len(xlabels2))
        bars2 = ax2.bar(x2, ksum, 0.56, color=colors2, alpha=0.92)
        for idx, (b, note) in enumerate(zip(bars2, notes2)):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + max(ksum) * 0.02,
                f"{b.get_height():.2f}\n{note}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if idx == len(bars2) - 1 else "normal",
                color="#006B4E" if idx == len(bars2) - 1 else "#0F172A",
            )
        ax2.set_xticks(x2)
        ax2.set_xticklabels(xlabels2, fontsize=7.6)
        ax2.set_ylabel("Steady KernelSum (ms)")
        ax2.set_ylim(0, max(ksum) * 1.34)
        ax2.set_title(title2)

    if stage_handles is not None:
        fig.legend(
            handles=stage_handles,
            labels=["Vision", "Prefill", "Action", "Host / Graph"],
            loc="upper center",
            bbox_to_anchor=(0.19, 0.942),
            ncol=4,
            frameon=True,
            fontsize=8.2,
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            columnspacing=0.9,
        )
    fig.suptitle(
        "Ascend 950DT (CANN 9.3.0) Runtime Performance: Stage Latency, Fleet Throughput, & msprof Profile",
        fontsize=12.5,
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
    args = parser.parse_args(argv)

    written: list[Path] = []
    if not args.perf_only:
        if not (args.sqnr_05 and args.sqnr_nano and args.ol_05 and args.ol_nano):
            parser.error("--sqnr-05, --sqnr-nano, --ol-05, and --ol-nano are required unless --perf-only is set")
        sqnr_05 = json.loads(args.sqnr_05.read_text(encoding="utf-8"))
        sqnr_nano = json.loads(args.sqnr_nano.read_text(encoding="utf-8"))
        ol_05 = json.loads(args.ol_05.read_text(encoding="utf-8"))
        ol_nano = json.loads(args.ol_nano.read_text(encoding="utf-8"))

        written.extend(plot_sqnr_comparison(sqnr_05, sqnr_nano, args.out_dir))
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
    written.extend(plot_perf_msprof_comparison(args.out_dir))
    for p in written:
        print(f"wrote {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
