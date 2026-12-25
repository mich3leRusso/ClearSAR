"""
inspect_pipeline.py
────────────────────
Step-by-step visual inspector for the SAR RFI preprocessing pipeline.

For each image the script produces up to three figures:

  *_pipeline.png   — main grid: rows = steps, cols = merged RGB + R/G/B
  *_tuning.png     — amplify/blur parameter sweep so you can pick values
                     without re-running the script multiple times
  *_targets.png    — zoomed-in crops around each labelled RFI box,
                     showing original vs processed side-by-side
                     (requires a matching .txt label file)

Usage
─────
    python inspect_pipeline.py --images img1.png img2.png
    python inspect_pipeline.py --images img1.png --labels lbl1.txt
    python inspect_pipeline.py --images img1.png --save --out_dir ./out
    python inspect_pipeline.py --images img1.png --tuning --targets
    python inspect_pipeline.py --images *.png --no_show --save --out_dir ./out
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec


# ══════════════════════════════════════════════════════════════════
#  Pipeline steps (kept in sync with preprocess_sar_rfi.py)
# ══════════════════════════════════════════════════════════════════

def estimate_background(channel_float, vertical_blur_px=31):
    """Vertical-only blur to estimate smooth scene background."""
    kernel = np.ones((vertical_blur_px, 1), dtype=np.float32) / vertical_blur_px
    return cv2.filter2D(channel_float, -1, kernel)


def extract_residual(channel_float, vertical_blur_px=31, amplify=8.0):
    """Subtract background, amplify, re-center at 128."""
    return (channel_float - estimate_background(channel_float, vertical_blur_px)) \
           * amplify + 128.0


def percentile_stretch(channel_float, p_low=1, p_high=99):
    """Percentile-clipped stretch to uint8."""
    p_lo = np.percentile(channel_float, p_low)
    p_hi = np.percentile(channel_float, p_high)
    if p_hi - p_lo < 1e-6:
        return np.zeros_like(channel_float, dtype=np.uint8)
    clipped = np.clip(channel_float, p_lo, p_hi)
    return ((clipped - p_lo) / (p_hi - p_lo) * 255.0).astype(np.uint8)


def run_pipeline(image_bgr, vertical_blur_px=31, amplify=8.0):
    """Return processed BGR uint8 image."""
    img_float = image_bgr.astype(np.float32)
    channels  = []
    for i in range(3):
        residual = extract_residual(img_float[:, :, i], vertical_blur_px, amplify)
        channels.append(percentile_stretch(residual))
    return cv2.merge(channels)


# ══════════════════════════════════════════════════════════════════
#  Step snapshots for the main pipeline figure
# ══════════════════════════════════════════════════════════════════

def collect_steps(image_bgr, vertical_blur_px=31, amplify=8.0):
    """
    Return list of (label, uint8_BGR) for every intermediate stage.
    """
    img_float = image_bgr.astype(np.float32)
    steps = [("0 · Original", image_bgr.copy())]

    bg_channels  = []
    res_channels = []
    out_channels = []

    for i in range(3):
        ch = img_float[:, :, i]
        bg = estimate_background(ch, vertical_blur_px)
        bg_channels.append(percentile_stretch(bg))

        res = (ch - bg) * amplify + 128.0
        res_channels.append(percentile_stretch(res))

        out_channels.append(percentile_stretch(res))

    steps.append(("1 · Background estimate\n(vertical blur)", cv2.merge(bg_channels)))
    steps.append((f"2 · Residual  (amplify×{amplify})\n+ re-center at 128",
                  cv2.merge(res_channels)))
    steps.append(("3 · Percentile stretch  [final]", cv2.merge(out_channels)))

    return steps


# ══════════════════════════════════════════════════════════════════
#  Label parsing
# ══════════════════════════════════════════════════════════════════

def load_labels(label_path, img_w, img_h):
    """
    Parse YOLO .txt and return list of pixel boxes (x1,y1,x2,y2).
    Returns empty list if file is missing or empty.
    """
    p = Path(label_path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    boxes = []
    with open(p) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            _, cx, cy, bw, bh = [float(x) for x in parts]
            x1 = int((cx - bw / 2) * img_w)
            y1 = int((cy - bh / 2) * img_h)
            x2 = int((cx + bw / 2) * img_w)
            y2 = int((cy + bh / 2) * img_h)
            boxes.append((max(0, x1), max(0, y1),
                          min(img_w, x2), min(img_h, y2)))
    return boxes


def _draw_boxes(ax, boxes, img_w, img_h):
    for (x1, y1, x2, y2) in boxes:
        ax.add_patch(patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=1.2, edgecolor="#ff4444", facecolor="none"
        ))


# ══════════════════════════════════════════════════════════════════
#  Colour theme
# ══════════════════════════════════════════════════════════════════

BG       = "#0d0d0d"
PANEL_BG = "#161616"
BORDER   = "#2a2a2a"
TEXT     = "#d8d8d8"
ACCENT   = "#4fc3f7"


def _dark_ax(ax, title=""):
    ax.set_facecolor(PANEL_BG)
    for s in ax.spines.values():
        s.set_edgecolor(BORDER)
    ax.tick_params(colors=TEXT, labelsize=7)
    if title:
        ax.set_title(title, color=TEXT, fontsize=8, pad=4, fontweight="bold")
    return ax


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  [saved] {path}")


# ══════════════════════════════════════════════════════════════════
#  Figure 1 — main pipeline step grid
# ══════════════════════════════════════════════════════════════════

def plot_pipeline_steps(image_path, image_bgr, steps, boxes,
                        save=False, out_dir=None):
    """
    Grid of rows × cols where:
      rows = pipeline steps
      cols = merged RGB | channel R | channel G | channel B

    RFI label boxes are drawn on every panel so you can track
    how visible the targets are at each processing stage.
    """
    h, w = image_bgr.shape[:2]
    n_steps = len(steps)
    fig = plt.figure(figsize=(4 * 4, n_steps * 3.2))
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(n_steps, 4, figure=fig, hspace=0.15, wspace=0.06)

    ch_cmaps  = ["Reds_r", "Greens_r", "Blues_r"]
    ch_labels = ["R", "G", "B"]

    for row, (step_name, img_bgr) in enumerate(steps):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Merged column
        ax = _dark_ax(fig.add_subplot(gs[row, 0]))
        ax.imshow(img_rgb)
        ax.axis("off")
        _draw_boxes(ax, boxes, w, h)
        ax.text(-0.04, 0.5, step_name,
                transform=ax.transAxes, rotation=90,
                va="center", ha="right",
                color=ACCENT, fontsize=7.5, fontweight="bold")
        if row == 0:
            ax.set_title("Merged RGB", color=TEXT, fontsize=8.5,
                         pad=5, fontweight="bold")

        # Per-channel columns
        for col, (cmap, label) in enumerate(zip(ch_cmaps, ch_labels), start=1):
            ax_ch = _dark_ax(fig.add_subplot(gs[row, col]))
            ax_ch.imshow(img_rgb[:, :, col - 1], cmap=cmap, vmin=0, vmax=255)
            ax_ch.axis("off")
            _draw_boxes(ax_ch, boxes, w, h)
            if row == 0:
                ax_ch.set_title(f"Channel {label}", color=TEXT,
                                fontsize=8.5, pad=5, fontweight="bold")

    # Row dividers
    for row in range(1, n_steps):
        y = 1.0 - row / n_steps
        fig.add_artist(plt.Line2D([0.01, 0.99], [y, y],
                                  transform=fig.transFigure,
                                  color=BORDER, lw=0.6))

    lbl_note = f"  ({len(boxes)} RFI boxes shown in red)" if boxes else "  (no labels found)"
    fig.suptitle(
        f"Pipeline inspection  —  {Path(image_path).name}{lbl_note}",
        color=ACCENT, fontsize=11, y=0.997, fontweight="bold"
    )

    if save:
        out_dir = Path(out_dir) if out_dir else Path(image_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        _save(fig, out_dir / (Path(image_path).stem + "_pipeline.png"))

    return fig


# ══════════════════════════════════════════════════════════════════
#  Figure 2 — parameter tuning sweep
# ══════════════════════════════════════════════════════════════════

def plot_tuning_sweep(image_path, image_bgr, boxes,
                      save=False, out_dir=None):
    """
    Grid sweep over (vertical_blur_px) × (amplify) combinations.

    Use this to pick the right parameter values before processing
    your full dataset. Look for the combination where labelled RFI
    boxes are most clearly visible as bright horizontal bands.

    WHY THIS MATTERS:
    vertical_blur_px controls how much background is removed — too
    small and scene gradients bleed into the residual; too large and
    the blur starts to average away tall RFI targets.
    amplify controls how strongly the residual is stretched — too low
    and faint RFI is invisible; too high and noise dominates.
    """
    blur_values   = [15, 25, 31, 45, 63]
    amplify_values = [4, 6, 8, 12, 16]

    n_rows = len(blur_values)
    n_cols = len(amplify_values)
    h, w   = image_bgr.shape[:2]

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 3, n_rows * 2.5))
    fig.patch.set_facecolor(BG)

    for r, blur in enumerate(blur_values):
        for c, amp in enumerate(amplify_values):
            processed = run_pipeline(image_bgr,
                                     vertical_blur_px=blur, amplify=amp)
            img_rgb   = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)

            ax = axes[r, c]
            ax.set_facecolor(PANEL_BG)
            ax.imshow(img_rgb)
            ax.axis("off")
            _draw_boxes(ax, boxes, w, h)

            # Label axes
            if r == 0:
                ax.set_title(f"amp={amp}", color=ACCENT,
                             fontsize=8, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"blur={blur}px", color=ACCENT,
                              fontsize=8, fontweight="bold")
                ax.yaxis.label.set_rotation(0)
                ax.yaxis.label.set_ha("right")

    fig.suptitle(
        f"Parameter sweep  —  {Path(image_path).name}\n"
        "rows=vertical_blur_px  cols=amplify  |  RFI boxes in red",
        color=ACCENT, fontsize=10, y=1.01, fontweight="bold"
    )
    plt.tight_layout()

    if save:
        out_dir = Path(out_dir) if out_dir else Path(image_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        _save(fig, out_dir / (Path(image_path).stem + "_tuning.png"))

    return fig


# ══════════════════════════════════════════════════════════════════
#  Figure 3 — zoomed target crops
# ══════════════════════════════════════════════════════════════════

def plot_target_crops(image_path, image_bgr, boxes,
                      vertical_blur_px=31, amplify=8.0,
                      context_px=30,
                      save=False, out_dir=None):
    """
    For each labelled RFI box: show a zoomed crop of the original
    and the processed image side-by-side.

    WHY THIS IS THE MOST IMPORTANT FIGURE:
    The whole pipeline exists to make these small, low-contrast targets
    more visible to the detector. This figure answers directly whether
    it is succeeding — you should see the labelled region as a clearly
    brighter horizontal band in the processed crop compared to the
    original.

    context_px: pixels of surrounding context to include in each crop.
        Set larger for small boxes to give spatial context.
    """
    if not boxes:
        print(f"  [SKIP] No labels for {Path(image_path).name} — skipping target crops.")
        return None

    processed = run_pipeline(image_bgr, vertical_blur_px, amplify)
    orig_rgb  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    proc_rgb  = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    H, W      = image_bgr.shape[:2]

    n_boxes = len(boxes)
    fig, axes = plt.subplots(n_boxes, 4,
                             figsize=(16, max(2.5 * n_boxes, 4)))
    fig.patch.set_facecolor(BG)

    if n_boxes == 1:
        axes = [axes]   # ensure always 2D

    col_titles = ["Original crop", "Processed crop",
                  "Original (R channel)", "Processed (R channel)"]

    for row, (x1, y1, x2, y2) in enumerate(boxes):
        # Expand crop with context
        cx1 = max(0,  x1 - context_px)
        cy1 = max(0,  y1 - context_px)
        cx2 = min(W,  x2 + context_px)
        cy2 = min(H,  y2 + context_px)

        orig_crop = orig_rgb[cy1:cy2, cx1:cx2]
        proc_crop = proc_rgb[cy1:cy2, cx1:cx2]

        # Offset of the box within the crop
        bx1 = x1 - cx1;  by1 = y1 - cy1
        bx2 = x2 - cx1;  by2 = y2 - cy1
        box_in_crop = [(bx1, by1, bx2, by2)]

        imgs = [orig_crop, proc_crop,
                orig_crop[:, :, 0], proc_crop[:, :, 0]]
        cmaps = [None, None, "Reds_r", "Reds_r"]

        for col, (img_show, cmap, title) in enumerate(
                zip(imgs, cmaps, col_titles)):
            ax = axes[row][col]
            ax.set_facecolor(PANEL_BG)
            ax.imshow(img_show, cmap=cmap,
                      vmin=0 if cmap else None,
                      vmax=255 if cmap else None)
            ax.axis("off")
            _draw_boxes(ax, box_in_crop, cx2 - cx1, cy2 - cy1)

            if row == 0:
                ax.set_title(title, color=TEXT, fontsize=8.5,
                             pad=4, fontweight="bold")

        # Box size annotation
        axes[row][0].text(
            0.01, 0.99,
            f"Box {row+1}: {x2-x1}×{y2-y1}px  "
            f"orig_mean={orig_rgb[y1:y2, x1:x2].mean():.1f}  "
            f"proc_mean={proc_rgb[y1:y2, x1:x2].mean():.1f}",
            transform=axes[row][0].transAxes,
            va="top", color=ACCENT, fontsize=7,
            bbox=dict(facecolor="#000000", alpha=0.6, pad=2, edgecolor="none")
        )

    fig.suptitle(
        f"Target crops  —  {Path(image_path).name}  "
        f"(blur={vertical_blur_px}px  amp={amplify})",
        color=ACCENT, fontsize=11, y=1.005, fontweight="bold"
    )
    plt.tight_layout()

    if save:
        out_dir = Path(out_dir) if out_dir else Path(image_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        _save(fig, out_dir / (Path(image_path).stem + "_targets.png"))

    return fig


# ══════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Inspect the SAR RFI preprocessing pipeline step by step."
    )
    parser.add_argument("--images",  nargs="+", required=True,
                        help="Image paths to inspect.")
    parser.add_argument("--labels",  nargs="*", default=None,
                        help="Matching YOLO .txt label files (same order as --images). "
                             "If omitted, the script looks for <image_stem>.txt in the "
                             "same directory as each image.")
    parser.add_argument("--blur",    type=int,   default=31,
                        help="vertical_blur_px for pipeline (default 31).")
    parser.add_argument("--amplify", type=float, default=8.0,
                        help="Residual amplification factor (default 8.0).")
    parser.add_argument("--tuning",  action="store_true",
                        help="Also produce blur×amplify parameter sweep figure.")
    parser.add_argument("--targets", action="store_true",
                        help="Also produce zoomed target crop figure.")
    parser.add_argument("--save",    action="store_true",
                        help="Save figures to disk.")
    parser.add_argument("--out_dir", default=None,
                        help="Output directory for saved figures.")
    parser.add_argument("--no_show", action="store_true",
                        help="Headless mode — implies --save, skips plt.show().")
    args = parser.parse_args()

    if args.no_show:
        args.save = True
        import matplotlib
        matplotlib.use("Agg")

    for idx, img_path in enumerate(args.images):
        p = Path(img_path)
        if not p.exists():
            print(f"[WARN] Not found: {img_path} — skipping.")
            continue

        image = cv2.imread(str(p))
        if image is None:
            print(f"[WARN] Could not read {img_path} — skipping.")
            continue

        h, w = image.shape[:2]
        print(f"\nInspecting: {p.name}  ({w}×{h}px)")

        # Resolve label file
        if args.labels and idx < len(args.labels):
            label_path = args.labels[idx]
        else:
            label_path = p.parent / "labels" / p.with_suffix(".txt")
            # label_path = p.with_suffix(".txt")

        boxes = load_labels(label_path, w, h)
        print(f"  Labels: {label_path}  →  {len(boxes)} box(es)")

        # ── Figure 1: pipeline steps ──────────────────────────────
        steps = collect_steps(image, args.blur, args.amplify)
        plot_pipeline_steps(img_path, image, steps, boxes,
                            save=args.save, out_dir=args.out_dir)

        # ── Figure 2: parameter tuning sweep ─────────────────────
        if args.tuning:
            plot_tuning_sweep(img_path, image, boxes,
                              save=args.save, out_dir=args.out_dir)

        # ── Figure 3: zoomed target crops ─────────────────────────
        if args.targets:
            plot_target_crops(img_path, image, boxes,
                              vertical_blur_px=args.blur,
                              amplify=args.amplify,
                              save=args.save, out_dir=args.out_dir)

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()