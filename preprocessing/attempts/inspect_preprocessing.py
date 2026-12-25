"""
SAR RFI Pipeline — Step-by-Step Visual Inspector
--------------------------------------------------
Plots intermediate outputs after every processing step for a list
of images, so you can sanity-check the pipeline before running it
on the full dataset.

Usage:
    python inspect_pipeline.py --images img1.png img2.png img3.png
    python inspect_pipeline.py --images img1.png --save          # write PNGs to disk
    python inspect_pipeline.py --images img1.png --save --out_dir ./inspection_output
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ══════════════════════════════════════════════════════════════════
#  Pipeline steps (mirrored from preprocess_sar_rfi.py)
#  Each function takes / returns float32 or uint8 as documented.
# ══════════════════════════════════════════════════════════════════

def step_log_scaling(image_bgr_uint8):
    """
    Step 1 — Log scaling.
    Input : BGR uint8  [0, 255]
    Output: BGR float32, each channel ∈ [0, 1]  (log10(1 + 9x) mapping)
    """
    img_float = image_bgr_uint8.astype(np.float32) / 255.0
    return np.log1p(img_float * 9) / np.log(10)


def step_background_removal(channel_float):
    """
    Step 2 — Top-hat background removal (single channel).
    Input : float32 channel
    Output: uint8 residual [0, 255]
    """
    ch_uint8 = cv2.normalize(channel_float, None, 0, 255,
                             cv2.NORM_MINMAX).astype(np.uint8)

    k_h     = cv2.getStructuringElement(cv2.MORPH_RECT,  (41,  1))
    k_v     = cv2.getStructuringElement(cv2.MORPH_RECT,  ( 1, 41))
    k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (21, 21))

    th_h = cv2.morphologyEx(ch_uint8, cv2.MORPH_TOPHAT, k_h)
    th_v = cv2.morphologyEx(ch_uint8, cv2.MORPH_TOPHAT, k_v)
    th_x = cv2.morphologyEx(ch_uint8, cv2.MORPH_TOPHAT, k_cross)

    combined = cv2.max(th_h, th_v)
    combined = cv2.max(combined, th_x)
    return combined


def step_directional_filter(channel_float):
    """
    Step 3 — Gabor directional enhancement (single channel).
    Input : float32 channel
    Output: float32 Gabor response
    """
    ksize = 15
    sigma = 3.0
    lambd = 8.0
    gamma = 0.5

    g_h = cv2.getGaborKernel((ksize, ksize), sigma, 0,         lambd, gamma, 0, ktype=cv2.CV_32F)
    g_v = cv2.getGaborKernel((ksize, ksize), sigma, np.pi / 2, lambd, gamma, 0, ktype=cv2.CV_32F)

    res_h = cv2.filter2D(channel_float, cv2.CV_32F, g_h)
    res_v = cv2.filter2D(channel_float, cv2.CV_32F, g_v)
    return cv2.max(res_h, res_v)


def step_clahe(channel_uint8):
    """
    Step 4 — CLAHE contrast enhancement (single channel).
    Input : uint8 channel
    Output: uint8 channel
    """
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(channel_uint8)


# ══════════════════════════════════════════════════════════════════
#  Intermediate-result collector
# ══════════════════════════════════════════════════════════════════

STEP_NAMES = [
    "0 · Original",
    "1 · Log scaling",
    "2 · Background removal",
    "3 · Directional filter (Gabor)",
    "4 · CLAHE  [final]",
]

def collect_steps(image_bgr):
    """
    Run the pipeline on one image and return a list of
    (step_name, display_image_uint8_BGR) tuples — one per step.
    """
    steps = []

    # ── Step 0: original ─────────────────────────────────────────
    steps.append(("0 · Original", image_bgr.copy()))

    # ── Step 1: log scaling ───────────────────────────────────────
    img_log = step_log_scaling(image_bgr)
    log_display = cv2.normalize(img_log, None, 0, 255,
                                cv2.NORM_MINMAX).astype(np.uint8)
    steps.append(("1 · Log scaling", log_display))

    # ── Steps 2-4: per-channel ────────────────────────────────────
    # Collect each stage across channels so we can merge for display
    bg_channels    = []
    gabor_channels = []
    clahe_channels = []

    for i in range(3):
        channel = img_log[:, :, i]

        # Step 2 — background removal
        bg = step_background_removal(channel)
        bg_channels.append(bg)

        # Step 3 — Gabor
        bg_float = bg.astype(np.float32) / 255.0
        gabor    = step_directional_filter(bg_float)
        gabor_uint8 = cv2.normalize(gabor, None, 0, 255,
                                    cv2.NORM_MINMAX).astype(np.uint8)
        gabor_channels.append(gabor_uint8)

        # Step 4 — CLAHE
        final = step_clahe(gabor_uint8)
        clahe_channels.append(final)

    steps.append(("2 · Background removal",        cv2.merge(bg_channels)))
    steps.append(("3 · Directional filter (Gabor)", cv2.merge(gabor_channels)))
    steps.append(("4 · CLAHE  [final]",             cv2.merge(clahe_channels)))

    return steps


# ══════════════════════════════════════════════════════════════════
#  Plotting
# ══════════════════════════════════════════════════════════════════

# Colour theme
BG       = "#0d0d0d"
PANEL_BG = "#161616"
BORDER   = "#2a2a2a"
TEXT     = "#d8d8d8"
ACCENT   = "#4fc3f7"   # icy blue — stands out against dark SAR imagery


def _dark_ax(ax, title=""):
    ax.set_facecolor(PANEL_BG)
    for s in ax.spines.values():
        s.set_edgecolor(BORDER)
    ax.tick_params(colors=TEXT, labelsize=7)
    if title:
        ax.set_title(title, color=TEXT, fontsize=8.5,
                     pad=5, fontweight="bold")
    return ax


def plot_pipeline_steps(image_path, steps, save=False, out_dir=None):
    """
    One figure per image.
    Rows  = pipeline steps  (one merged RGB view + per-channel breakdown)
    Cols  = merged | R | G | B
    """
    n_steps = len(steps)
    n_cols  = 4          # merged + 3 channels

    fig = plt.figure(figsize=(n_cols * 4, n_steps * 3.2))
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(n_steps, n_cols, figure=fig,
                           hspace=0.12, wspace=0.06)

    ch_labels = ["R", "G", "B"]
    ch_cmaps  = ["Reds_r", "Greens_r", "Blues_r"]

    for row, (step_name, img_bgr) in enumerate(steps):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # ── Merged (col 0) ────────────────────────────────────────
        ax = _dark_ax(fig.add_subplot(gs[row, 0]))
        ax.imshow(img_rgb)
        ax.axis("off")
        # Step label on the left edge
        ax.text(-0.04, 0.5, step_name,
                transform=ax.transAxes,
                rotation=90, va="center", ha="right",
                color=ACCENT, fontsize=8, fontweight="bold")

        # Column header for first row only
        if row == 0:
            ax.set_title("Merged (RGB)", color=TEXT, fontsize=8.5,
                         pad=5, fontweight="bold")

        # ── Per-channel (cols 1-3) ────────────────────────────────
        r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
        for col, (ch_data, cmap, label) in enumerate(
                zip([r, g, b], ch_cmaps, ch_labels), start=1):
            ax_ch = _dark_ax(fig.add_subplot(gs[row, col]))
            ax_ch.imshow(ch_data, cmap=cmap, vmin=0, vmax=255)
            ax_ch.axis("off")
            if row == 0:
                ax_ch.set_title(f"Channel {label}", color=TEXT,
                                fontsize=8.5, pad=5, fontweight="bold")

    # Horizontal dividers between rows
    for row in range(1, n_steps):
        y = 1.0 - row / n_steps
        fig.add_artist(plt.Line2D([0.01, 0.99], [y, y],
                                  transform=fig.transFigure,
                                  color=BORDER, lw=0.6, zorder=10))

    fig.suptitle(
        f"Pipeline inspection  —  {Path(image_path).name}",
        color=ACCENT, fontsize=12, y=0.995, fontweight="bold"
    )

    if save:
        out_dir = Path(out_dir) if out_dir else Path(image_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (Path(image_path).stem + "_pipeline_inspection.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  [saved] {out_path}")

    return fig


def plot_difference_maps(image_path, steps, save=False, out_dir=None):
    """
    Optional companion figure: absolute pixel-difference between
    consecutive steps (merged and per-channel), so you can see
    exactly what each step added or removed.
    """
    n_diffs = len(steps) - 1
    n_cols  = 4

    fig = plt.figure(figsize=(n_cols * 4, n_diffs * 3.0))
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(n_diffs, n_cols, figure=fig,
                           hspace=0.12, wspace=0.06)

    for row in range(n_diffs):
        name_a, img_a = steps[row]
        name_b, img_b = steps[row + 1]
        diff_label = f"Δ  {name_a.split('·')[0].strip()} → {name_b.split('·')[0].strip()}"

        a_rgb = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB).astype(float)
        b_rgb = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB).astype(float)
        diff  = np.abs(b_rgb - a_rgb)

        # Merged diff (col 0)
        ax = _dark_ax(fig.add_subplot(gs[row, 0]))
        ax.imshow(diff.astype(np.uint8))
        ax.axis("off")
        ax.text(-0.04, 0.5, diff_label,
                transform=ax.transAxes,
                rotation=90, va="center", ha="right",
                color=ACCENT, fontsize=7.5, fontweight="bold")
        if row == 0:
            ax.set_title("Diff merged", color=TEXT, fontsize=8.5,
                         pad=5, fontweight="bold")

        # Per-channel diffs
        ch_labels = ["R", "G", "B"]
        ch_cmaps  = ["inferno", "inferno", "inferno"]
        for col, (ch_idx, label, cmap) in enumerate(
                zip([0, 1, 2], ch_labels, ch_cmaps), start=1):
            ax_ch = _dark_ax(fig.add_subplot(gs[row, col]))
            im = ax_ch.imshow(diff[:, :, ch_idx], cmap=cmap, vmin=0, vmax=255)
            ax_ch.axis("off")
            mean_diff = diff[:, :, ch_idx].mean()
            ax_ch.set_title(
                f"Δ {label}  (μ={mean_diff:.1f})" if row == 0
                else f"μ={mean_diff:.1f}",
                color=TEXT, fontsize=7.5, pad=4
            )

    fig.suptitle(
        f"Step-to-step differences  —  {Path(image_path).name}",
        color=ACCENT, fontsize=12, y=0.995, fontweight="bold"
    )

    if save:
        out_dir = Path(out_dir) if out_dir else Path(image_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (Path(image_path).stem + "_diff_maps.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  [saved] {out_path}")

    return fig


# ══════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Visualise every pipeline step for a list of SAR images."
    )
    parser.add_argument(
        "--images", nargs="+", required=True,
        help="One or more image paths to inspect."
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save figures to disk instead of (or in addition to) showing them."
    )
    parser.add_argument(
        "--out_dir", default=None,
        help="Directory to write saved figures (default: same folder as each image)."
    )
    parser.add_argument(
        "--diff", action="store_true",
        help="Also produce step-to-step difference maps."
    )
    parser.add_argument(
        "--no_show", action="store_true",
        help="Do not call plt.show() — useful for headless/batch runs (implies --save)."
    )
    args = parser.parse_args()

    if args.no_show:
        args.save = True
        import matplotlib
        matplotlib.use("Agg")

    for img_path in args.images:
        p = Path(img_path)
        if not p.exists():
            print(f"[WARN] File not found: {img_path} — skipping.")
            continue

        print(f"\nInspecting: {p.name}")
        image = cv2.imread(str(p))
        if image is None:
            print(f"[WARN] Could not read {img_path} — skipping.")
            continue

        steps = collect_steps(image)

        plot_pipeline_steps(img_path, steps,
                            save=args.save, out_dir=args.out_dir)

        if args.diff:
            plot_difference_maps(img_path, steps,
                                 save=args.save, out_dir=args.out_dir)

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()