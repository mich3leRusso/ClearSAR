"""
SAR RFI Pipeline — Step-by-Step Visual Inspector
--------------------------------------------------
Plots intermediate outputs after every processing step for a list of
images, so you can sanity-check the pipeline before running it on the
full dataset.

Steps visualised:
    0  Original
    1  Log scaling
    2a Robust normalization  (pre background removal)
    2b Background removal    (top-hat)
    3  Directional filter    (Gabor)
    4a Robust normalization  (pre CLAHE)
    4b Adaptive CLAHE        [final]

Each step is shown as a merged RGB view + per-channel breakdown.
An optional difference-map figure shows what each step changed.
A histogram panel shows the distribution before/after the two
normalization steps so you can verify percentile clipping behaviour.

Usage:
    python inspect_pipeline.py --images img1.png img2.png img3.png
    python inspect_pipeline.py --images img1.png --save
    python inspect_pipeline.py --images img1.png --save --out_dir ./out
    python inspect_pipeline.py --images img1.png --diff
    python inspect_pipeline.py --images *.png --no_show --save --diff
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ══════════════════════════════════════════════════════════════════
#  Utility functions  (kept in sync with preprocess_sar_rfi.py)
# ══════════════════════════════════════════════════════════════════

def robust_normalize(channel, p_low=1, p_high=99):
    """
    Percentile-clipped normalization to uint8.

    WHY THIS INSTEAD OF NORM_MINMAX:
    NORM_MINMAX stretches the full [min, max] to [0, 255].
    In SAR imagery a single bright pixel (ship, strong RFI) can pull
    max to an extreme value, compressing the rest of the scene into a
    narrow range and making RFI invisible. Clipping to the 1st–99th
    percentile anchors the stretch to the bulk of the distribution,
    giving consistent scaling regardless of scene content.

    Input:  float32 or uint8 channel (any range)
    Output: uint8 [0, 255]
    """
    p_lo = np.percentile(channel, p_low)
    p_hi = np.percentile(channel, p_high)

    if p_hi - p_lo < 1e-6:          # flat channel — no-data / black border
        return np.zeros_like(channel, dtype=np.uint8)

    clipped = np.clip(channel, p_lo, p_hi)
    return ((clipped - p_lo) / (p_hi - p_lo) * 255.0).astype(np.uint8)


def get_adaptive_clahe(channel_uint8):
    """
    Choose CLAHE clipLimit based on histogram shape (uni vs bimodal).

    WHY ADAPTIVE:
    Mixed scenes (ocean + land) produce bimodal histograms. A high
    clipLimit over-enhances the inter-peak valley, creating artificial
    contrast bands that can look like RFI. Detecting bimodality and
    reducing clipLimit from 2.5 → 1.5 suppresses this artefact while
    still boosting genuine RFI contrast in homogeneous scenes.

    Returns (clahe_object, is_bimodal, n_peaks) for inspection display.
    """
    hist = cv2.calcHist([channel_uint8], [0], None, [256], [0, 256]).flatten()
    hist_smooth = cv2.GaussianBlur(
        hist.reshape(1, -1).astype(np.float32), (1, 15), 0
    ).flatten()

    threshold = hist_smooth.max() * 0.15
    peaks = np.where(
        (hist_smooth[1:-1] > hist_smooth[:-2]) &
        (hist_smooth[1:-1] > hist_smooth[2:])  &
        (hist_smooth[1:-1] > threshold)
    )[0]

    is_bimodal = len(peaks) >= 2
    clip_limit = 1.5 if is_bimodal else 2.5
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return clahe, is_bimodal, len(peaks), hist_smooth


def apply_directional_enhancement(channel_float):
    """Gabor H+V enhancement. See preprocess_sar_rfi.py for full docs."""
    ksize, sigma, lambd, gamma = 15, 3.0, 8.0, 0.5
    g_h = cv2.getGaborKernel((ksize, ksize), sigma, 0,         lambd, gamma, 0, ktype=cv2.CV_32F)
    g_v = cv2.getGaborKernel((ksize, ksize), sigma, np.pi / 2, lambd, gamma, 0, ktype=cv2.CV_32F)
    return cv2.max(
        cv2.filter2D(channel_float, cv2.CV_32F, g_h),
        cv2.filter2D(channel_float, cv2.CV_32F, g_v),
    )


def remove_background_tophat(channel_uint8):
    """Top-hat background removal. See preprocess_sar_rfi.py for full docs."""
    k_h     = cv2.getStructuringElement(cv2.MORPH_RECT,  (41,  1))
    k_v     = cv2.getStructuringElement(cv2.MORPH_RECT,  ( 1, 41))
    k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (21, 21))
    combined = cv2.max(
        cv2.morphologyEx(channel_uint8, cv2.MORPH_TOPHAT, k_h),
        cv2.morphologyEx(channel_uint8, cv2.MORPH_TOPHAT, k_v),
    )
    return cv2.max(combined, cv2.morphologyEx(channel_uint8, cv2.MORPH_TOPHAT, k_cross))


# ══════════════════════════════════════════════════════════════════
#  Step collector — runs the pipeline and snapshots every stage
# ══════════════════════════════════════════════════════════════════

def collect_steps(image_bgr):
    """
    Run the full pipeline on one image and return:
      steps      : list of (label, uint8_BGR_image)
      clahe_info : list of (is_bimodal, n_peaks, hist_smooth) per channel
                   for the adaptive CLAHE step
    """
    steps = []

    # ── Step 0: original ─────────────────────────────────────────
    steps.append(("0 · Original", image_bgr.copy()))

    # ── Step 1: log scaling ───────────────────────────────────────
    img_float = image_bgr.astype(np.float32) / 255.0
    img_log   = np.log1p(img_float * 9) / np.log(10)
    # Display: use robust_normalize so the log image isn't washed out
    log_display = cv2.merge([
        robust_normalize(img_log[:, :, i]) for i in range(3)
    ])
    steps.append(("1 · Log scaling", log_display))

    # ── Per-channel steps 2a → 4b ─────────────────────────────────
    rob1_channels  = []   # after first robust normalize
    bg_channels    = []   # after top-hat
    gabor_channels = []   # after Gabor
    rob2_channels  = []   # after second robust normalize
    clahe_channels = []   # final

    clahe_info = []        # (is_bimodal, n_peaks, hist_smooth) per channel

    for i in range(3):
        channel = img_log[:, :, i]

        # 2a. Robust normalization (pre background removal)
        ch_uint8 = robust_normalize(channel)
        rob1_channels.append(ch_uint8)

        # 2b. Background removal
        bg = remove_background_tophat(ch_uint8)
        bg_channels.append(bg)

        # 3. Gabor directional filter
        bg_float    = bg.astype(np.float32) / 255.0
        gabor_resp  = apply_directional_enhancement(bg_float)
        gabor_uint8 = robust_normalize(gabor_resp)   # 4a robust norm
        gabor_channels.append(gabor_resp)            # raw response for display
        rob2_channels.append(gabor_uint8)

        # 4b. Adaptive CLAHE
        clahe, is_bimodal, n_peaks, hist_s = get_adaptive_clahe(gabor_uint8)
        clahe_info.append((is_bimodal, n_peaks, hist_s))
        clahe_channels.append(clahe.apply(gabor_uint8))

    # Merge channels and snapshot each stage
    steps.append(("2a · Robust norm (pre BG)",    cv2.merge(rob1_channels)))
    steps.append(("2b · Background removal",       cv2.merge(bg_channels)))

    # Gabor: normalize per-channel for display
    gabor_display = cv2.merge([robust_normalize(gabor_channels[i]) for i in range(3)])
    steps.append(("3  · Directional filter",       gabor_display))
    steps.append(("4a · Robust norm (pre CLAHE)",  cv2.merge(rob2_channels)))
    steps.append(("4b · Adaptive CLAHE  [final]",  cv2.merge(clahe_channels)))

    return steps, clahe_info


# ══════════════════════════════════════════════════════════════════
#  Plotting helpers
# ══════════════════════════════════════════════════════════════════

BG       = "#0d0d0d"
PANEL_BG = "#161616"
BORDER   = "#2a2a2a"
TEXT     = "#d8d8d8"
ACCENT   = "#4fc3f7"
CH_CLR   = {"R": "#e05555", "G": "#55c97a", "B": "#5588e0"}


def _dark_ax(ax, title=""):
    ax.set_facecolor(PANEL_BG)
    for s in ax.spines.values():
        s.set_edgecolor(BORDER)
    ax.tick_params(colors=TEXT, labelsize=7)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    if title:
        ax.set_title(title, color=TEXT, fontsize=8.5, pad=5, fontweight="bold")
    return ax


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  [saved] {path}")


# ══════════════════════════════════════════════════════════════════
#  Figure 1 — pipeline step grid
# ══════════════════════════════════════════════════════════════════

def plot_pipeline_steps(image_path, steps, clahe_info,
                        save=False, out_dir=None):
    """
    Grid: rows = pipeline steps, cols = merged RGB | R | G | B.
    CLAHE rows carry an extra annotation showing detected modality.
    """
    n_steps = len(steps)
    fig = plt.figure(figsize=(4 * 4, n_steps * 3.2))
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(n_steps, 4, figure=fig, hspace=0.12, wspace=0.06)

    ch_labels = ["R", "G", "B"]
    ch_cmaps  = ["Reds_r", "Greens_r", "Blues_r"]

    for row, (step_name, img_bgr) in enumerate(steps):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Merged column
        ax = _dark_ax(fig.add_subplot(gs[row, 0]))
        ax.imshow(img_rgb)
        ax.axis("off")
        ax.text(-0.04, 0.5, step_name,
                transform=ax.transAxes, rotation=90,
                va="center", ha="right",
                color=ACCENT, fontsize=8, fontweight="bold")
        if row == 0:
            ax.set_title("Merged (RGB)", color=TEXT, fontsize=8.5,
                         pad=5, fontweight="bold")

        # Per-channel columns
        r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
        is_clahe_row = "CLAHE" in step_name

        for col, (ch_data, cmap, label) in enumerate(
                zip([r, g, b], ch_cmaps, ch_labels), start=1):
            ax_ch = _dark_ax(fig.add_subplot(gs[row, col]))
            ax_ch.imshow(ch_data, cmap=cmap, vmin=0, vmax=255)
            ax_ch.axis("off")

            if row == 0:
                ax_ch.set_title(f"Channel {label}", color=TEXT,
                                fontsize=8.5, pad=5, fontweight="bold")

            # Annotate adaptive CLAHE decision per channel
            if is_clahe_row and clahe_info:
                ch_idx = col - 1
                is_bim, n_pk, _ = clahe_info[ch_idx]
                tag   = f"bimodal ({n_pk}pk) → clip=1.5" if is_bim else f"unimodal ({n_pk}pk) → clip=2.5"
                color = "#e0c455" if is_bim else "#55c97a"
                ax_ch.text(0.5, 0.03, tag,
                           transform=ax_ch.transAxes,
                           ha="center", va="bottom",
                           color=color, fontsize=6.5,
                           bbox=dict(facecolor="#111111", edgecolor="none",
                                     alpha=0.75, pad=2))

    # Row dividers
    for row in range(1, n_steps):
        y = 1.0 - row / n_steps
        fig.add_artist(plt.Line2D([0.01, 0.99], [y, y],
                                  transform=fig.transFigure,
                                  color=BORDER, lw=0.6))

    fig.suptitle(f"Pipeline inspection  —  {Path(image_path).name}",
                 color=ACCENT, fontsize=12, y=0.997, fontweight="bold")

    if save:
        out_dir = Path(out_dir) if out_dir else Path(image_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        _save(fig, out_dir / (Path(image_path).stem + "_pipeline.png"))

    return fig


# ══════════════════════════════════════════════════════════════════
#  Figure 2 — difference maps
# ══════════════════════════════════════════════════════════════════

def plot_difference_maps(image_path, steps, save=False, out_dir=None):
    """
    Absolute pixel-difference between consecutive steps.
    Shows how much each step changes the image per channel.
    """
    n_diffs = len(steps) - 1
    fig = plt.figure(figsize=(4 * 4, n_diffs * 3.0))
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(n_diffs, 4, figure=fig, hspace=0.12, wspace=0.06)

    for row in range(n_diffs):
        name_a, img_a = steps[row]
        name_b, img_b = steps[row + 1]
        label = (f"Δ {name_a.split('·')[0].strip()} "
                 f"→ {name_b.split('·')[0].strip()}")

        a = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB).astype(float)
        b = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB).astype(float)
        diff = np.abs(b - a)

        ax = _dark_ax(fig.add_subplot(gs[row, 0]))
        ax.imshow(diff.astype(np.uint8))
        ax.axis("off")
        ax.text(-0.04, 0.5, label,
                transform=ax.transAxes, rotation=90,
                va="center", ha="right",
                color=ACCENT, fontsize=7.5, fontweight="bold")
        if row == 0:
            ax.set_title("Diff merged", color=TEXT,
                         fontsize=8.5, pad=5, fontweight="bold")

        for col, (ch_idx, ch_label) in enumerate(zip([0, 1, 2], ["R", "G", "B"]), start=1):
            ax_ch = _dark_ax(fig.add_subplot(gs[row, col]))
            ax_ch.imshow(diff[:, :, ch_idx], cmap="inferno", vmin=0, vmax=255)
            ax_ch.axis("off")
            mu = diff[:, :, ch_idx].mean()
            title = (f"Δ {ch_label}  (μ={mu:.1f})" if row == 0
                     else f"μ={mu:.1f}")
            ax_ch.set_title(title, color=TEXT, fontsize=7.5, pad=4)

    fig.suptitle(f"Step-to-step differences  —  {Path(image_path).name}",
                 color=ACCENT, fontsize=12, y=0.997, fontweight="bold")

    if save:
        out_dir = Path(out_dir) if out_dir else Path(image_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        _save(fig, out_dir / (Path(image_path).stem + "_diffs.png"))

    return fig


# ══════════════════════════════════════════════════════════════════
#  Figure 3 — histogram panel for normalization steps
# ══════════════════════════════════════════════════════════════════

def plot_normalization_histograms(image_path, steps, clahe_info,
                                  save=False, out_dir=None):
    """
    Side-by-side histograms for the two normalization checkpoints
    (pre background-removal and pre CLAHE) to verify that percentile
    clipping is behaving as expected and that bimodality is detected
    correctly.

    WHY THIS IS USEFUL:
    The whole point of robust_normalize is to produce a consistent
    distribution regardless of scene content. If these histograms
    look wildly different across images in your dataset, that is a
    sign the percentile bounds need adjustment.
    The CLAHE panel also overlays the smoothed histogram used for
    peak detection so you can verify the bimodality threshold.
    """
    # Locate the relevant steps by name fragment
    def _get(name_frag):
        for n, img in steps:
            if name_frag in n:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return None

    img_rob1  = _get("pre BG")
    img_rob2  = _get("pre CLAHE")
    img_final = _get("CLAHE")

    if img_rob1 is None or img_rob2 is None:
        print("[WARN] Could not locate normalization steps for histogram plot.")
        return None

    ch_labels = ["R", "G", "B"]
    n_rows = 2   # row 0: pre-BG norm; row 1: pre-CLAHE norm + CLAHE peaks
    fig, axes = plt.subplots(n_rows, 3, figsize=(14, 7))
    fig.patch.set_facecolor(BG)

    row_titles = [
        "2a · Robust norm (pre background removal)",
        "4a · Robust norm (pre CLAHE)  +  adaptive CLAHE peak detection",
    ]

    for row, (img, row_title) in enumerate(zip([img_rob1, img_rob2], row_titles)):
        for col, (ch_label, color) in enumerate(zip(ch_labels, ["#e05555", "#55c97a", "#5588e0"])):
            ax = _dark_ax(axes[row, col])
            ch = img[:, :, col].flatten()
            ax.hist(ch, bins=128, color=color, alpha=0.7, edgecolor="none",
                    label="pixel distribution")

            if row == 1 and clahe_info:
                # Overlay the smoothed histogram used for bimodality detection
                _, _, hist_smooth = clahe_info[col]
                # Scale to match hist y-axis
                scale = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1
                # hist_smooth is computed on the uint8 image — re-scale for overlay
                hs_scaled = hist_smooth / hist_smooth.max() * ch.size * 0.15
                ax.plot(np.arange(256), hs_scaled,
                        color="#ffffff", lw=1.2, alpha=0.6, label="smoothed hist")

                is_bim, n_pk, _ = clahe_info[col]
                tag = (f"bimodal ({n_pk} peaks) → clip=1.5"
                       if is_bim else f"unimodal ({n_pk} peak) → clip=2.5")
                tag_color = "#e0c455" if is_bim else "#55c97a"
                ax.text(0.98, 0.97, tag,
                        transform=ax.transAxes, ha="right", va="top",
                        color=tag_color, fontsize=7.5,
                        bbox=dict(facecolor="#111111", edgecolor="none",
                                  alpha=0.8, pad=3))

            ax.set_xlim(0, 255)
            ax.set_xlabel("Pixel value")
            ax.set_ylabel("Count")
            ax.set_title(f"{row_title}\nChannel {ch_label}",
                         color=TEXT, fontsize=8, pad=4, fontweight="bold")

    fig.suptitle(f"Normalization histograms  —  {Path(image_path).name}",
                 color=ACCENT, fontsize=12, y=1.01, fontweight="bold")
    plt.tight_layout()

    if save:
        out_dir = Path(out_dir) if out_dir else Path(image_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        _save(fig, out_dir / (Path(image_path).stem + "_histograms.png"))

    return fig


# ══════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Visualise every pipeline step for a list of SAR images."
    )
    parser.add_argument("--images", nargs="+", required=True,
                        help="Image paths to inspect.")
    parser.add_argument("--save", action="store_true",
                        help="Save figures to disk.")
    parser.add_argument("--out_dir", default=None,
                        help="Output directory for saved figures.")
    parser.add_argument("--diff", action="store_true",
                        help="Also produce step-to-step difference maps.")
    parser.add_argument("--hist", action="store_true",
                        help="Also produce normalization histogram panels.")
    parser.add_argument("--no_show", action="store_true",
                        help="Headless mode — implies --save, skips plt.show().")
    args = parser.parse_args()

    if args.no_show:
        args.save = True
        import matplotlib
        matplotlib.use("Agg")

    for img_path in args.images:
        p = Path(img_path)
        if not p.exists():
            print(f"[WARN] Not found: {img_path} — skipping.")
            continue

        print(f"\nInspecting: {p.name}")
        image = cv2.imread(str(p))
        if image is None:
            print(f"[WARN] Could not read {img_path} — skipping.")
            continue

        steps, clahe_info = collect_steps(image)

        plot_pipeline_steps(img_path, steps, clahe_info,
                            save=args.save, out_dir=args.out_dir)

        if args.diff:
            plot_difference_maps(img_path, steps,
                                 save=args.save, out_dir=args.out_dir)

        if args.hist:
            plot_normalization_histograms(img_path, steps, clahe_info,
                                         save=args.save, out_dir=args.out_dir)

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()