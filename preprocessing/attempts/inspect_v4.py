"""
inspect_pipeline.py
────────────────────
Step-by-step visual inspector for the SAR RFI preprocessing pipeline.

For each image the script produces up to three figures:

  *_pipeline.png  — step grid: Original → Background → Residual → Final
                    RFI label boxes drawn on every panel
  *_tuning.png    — parameter sweep over edge_soften_px × tanh_scale
                    (vertical_blur_px is fixed at 41 — see rationale below)
  *_targets.png   — zoomed crops around each labelled RFI box,
                    original vs processed side-by-side with mean DN stats

FIXED vs TUNABLE PARAMETERS
────────────────────────────
vertical_blur_px = 41  FIXED — derived from observed ~10px target height
                               (rule: 4× target height). Only change this
                               if you encounter targets significantly taller
                               than 10px.

edge_soften_px   = 5   TUNE  — horizontal pre-blur for coastline artifacts.
                               Sweep range: 1 (off) → 5 → 11 → 15
                               Check the tuning figure for artifact suppression
                               without RFI streak degradation.

tanh_scale       = 50  TUNE  — DN value where tanh compression engages.
                               Sweep range: 20 → 35 → 50 → 70 → 100
                               Lower = more compression of strong RFI.
                               Higher = more linear treatment of faint RFI.

Usage
─────
    python inspect_pipeline.py --images img1.png img2.png
    python inspect_pipeline.py --images img1.png --labels lbl1.txt
    python inspect_pipeline.py --images img1.png --tuning --targets --save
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
#  Pipeline functions (kept in sync with preprocess_sar_rfi.py)
# ══════════════════════════════════════════════════════════════════

def estimate_background(channel_float, vertical_blur_px=41, edge_soften_px=5):
    """Vertical background estimation with optional horizontal edge softening."""
    ch = channel_float
    if edge_soften_px > 1:
        ksize = edge_soften_px if edge_soften_px % 2 == 1 else edge_soften_px + 1
        ch = cv2.GaussianBlur(ch, (ksize, 1), 0)
    kernel = np.ones((vertical_blur_px, 1), dtype=np.float32) / vertical_blur_px
    return cv2.filter2D(ch, -1, kernel)


def extract_residual(channel_float, vertical_blur_px=41,
                     edge_soften_px=5, tanh_scale=50.0):
    """Background subtraction + tanh compression, re-centered at 128."""
    background    = estimate_background(channel_float, vertical_blur_px, edge_soften_px)
    residual      = channel_float - background
    residual_norm = residual / tanh_scale
    return np.tanh(residual_norm) * 100.0 + 128.0


def percentile_stretch(channel_float, p_low=1, p_high=99):
    """Percentile-clipped stretch to uint8."""
    p_lo = np.percentile(channel_float, p_low)
    p_hi = np.percentile(channel_float, p_high)
    if p_hi - p_lo < 1e-6:
        return np.zeros_like(channel_float, dtype=np.uint8)
    clipped = np.clip(channel_float, p_lo, p_hi)
    return ((clipped - p_lo) / (p_hi - p_lo) * 255.0).astype(np.uint8)


def run_pipeline(image_bgr, vertical_blur_px=41,
                 edge_soften_px=5, tanh_scale=50.0):
    """Run full pipeline and return BGR uint8 result."""
    img_float = image_bgr.astype(np.float32)
    channels  = []
    for i in range(3):
        residual = extract_residual(img_float[:, :, i],
                                    vertical_blur_px, edge_soften_px, tanh_scale)
        channels.append(percentile_stretch(residual))
    return cv2.merge(channels)


# ══════════════════════════════════════════════════════════════════
#  Step snapshots for the pipeline figure
# ══════════════════════════════════════════════════════════════════

def collect_steps(image_bgr, vertical_blur_px=41,
                  edge_soften_px=5, tanh_scale=50.0):
    """
    Run the pipeline and return (label, uint8_BGR) for every stage.

    Steps returned:
        0 · Original
        1 · Background estimate   (what the pipeline subtracts)
        2 · Residual + tanh       (the core anomaly signal)
        3 · Percentile stretch    (final model input)
    """
    img_float = image_bgr.astype(np.float32)
    steps     = [("0 · Original", image_bgr.copy())]

    bg_channels  = []
    res_channels = []
    out_channels = []

    for i in range(3):
        ch = img_float[:, :, i]

        # Background estimate — shown so you can verify it
        # correctly captures scene gradients and NOT the RFI
        bg = estimate_background(ch, vertical_blur_px, edge_soften_px)
        bg_channels.append(percentile_stretch(bg))

        # Residual after tanh — this is what the model actually sees
        # before the final stretch
        res = extract_residual(ch, vertical_blur_px, edge_soften_px, tanh_scale)
        res_uint8 = percentile_stretch(res)
        res_channels.append(res_uint8)
        out_channels.append(res_uint8)

    steps.append((
        f"1 · Background estimate\n"
        f"(blur={vertical_blur_px}px  soften={edge_soften_px}px)",
        cv2.merge(bg_channels)
    ))
    steps.append((
        f"2 · Residual + tanh\n"
        f"(tanh_scale={tanh_scale})",
        cv2.merge(res_channels)
    ))
    steps.append((
        "3 · Percentile stretch  [final]",
        cv2.merge(out_channels)
    ))

    return steps


# ══════════════════════════════════════════════════════════════════
#  Label helpers
# ══════════════════════════════════════════════════════════════════

def load_labels(label_path, img_w, img_h):
    """Parse YOLO .txt → list of pixel boxes (x1, y1, x2, y2)."""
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


def _draw_boxes(ax, boxes):
    for (x1, y1, x2, y2) in boxes:
        ax.add_patch(patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=1.2, edgecolor="#ff4444", facecolor="none"
        ))


# ══════════════════════════════════════════════════════════════════
#  Theme helpers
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
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"  [saved] {path}")


# ══════════════════════════════════════════════════════════════════
#  Figure 1 — pipeline step grid
# ══════════════════════════════════════════════════════════════════

def plot_pipeline_steps(image_path, image_bgr, steps, boxes,
                        save=False, out_dir=None):
    """
    Grid: rows = pipeline steps, cols = merged RGB | R | G | B.

    The background estimate row is particularly important to inspect:
      - It should look like a smooth, blurred version of the scene
      - It should NOT contain any thin horizontal lines
      - If it does, the blur is too small or edge_soften_px too low

    RFI label boxes are drawn on every panel so you can track
    target visibility across stages.
    """
    h, w    = image_bgr.shape[:2]
    n_steps = len(steps)
    fig     = plt.figure(figsize=(4 * 4, n_steps * 3.2))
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
        _draw_boxes(ax, boxes)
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
            _draw_boxes(ax_ch, boxes)
            if row == 0:
                ax_ch.set_title(f"Channel {label}", color=TEXT,
                                fontsize=8.5, pad=5, fontweight="bold")

    # Row dividers
    for row in range(1, n_steps):
        y = 1.0 - row / n_steps
        fig.add_artist(plt.Line2D([0.01, 0.99], [y, y],
                                  transform=fig.transFigure,
                                  color=BORDER, lw=0.6))

    lbl_note = (f"  ({len(boxes)} RFI boxes in red)"
                if boxes else "  (no labels found)")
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
    Grid sweep over edge_soften_px (rows) × tanh_scale (cols).

    vertical_blur_px is fixed at 41px and NOT swept — it is
    determined by target height (4× ~10px = 41px) and should
    only be changed if you find targets significantly taller than
    10px in your dataset.

    HOW TO READ THIS FIGURE:
    - Look at the red boxes: the ideal cell is the one where the
      labelled RFI regions appear as the clearest bright horizontal
      bands against a neutral gray background
    - Rows: more softening (higher edge_soften_px) suppresses
      coastline edge artifacts; too much softens the image globally
    - Cols: lower tanh_scale compresses strong RFI more aggressively;
      higher tanh_scale is more linear and better for faint RFI
    - If you see a strong bright/dark stripe at the land/ocean edge
      in the top-left cell, increase edge_soften_px
    - If RFI boxes are not visible in any cell, the targets in this
      image may be genuinely too faint — check the raw pixel values
    """
    soften_values  = [1, 5, 11, 15]       # 1 = disabled
    tanh_values    = [20, 35, 50, 70, 100]
    FIXED_BLUR     = 41

    h, w    = image_bgr.shape[:2]
    n_rows  = len(soften_values)
    n_cols  = len(tanh_values)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 3.0, n_rows * 2.5))
    fig.patch.set_facecolor(BG)

    for r, soften in enumerate(soften_values):
        for c, tanh_s in enumerate(tanh_values):
            processed = run_pipeline(image_bgr,
                                     vertical_blur_px=FIXED_BLUR,
                                     edge_soften_px=soften,
                                     tanh_scale=tanh_s)
            img_rgb   = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)

            ax = axes[r, c]
            ax.set_facecolor(PANEL_BG)
            for s in ax.spines.values():
                s.set_edgecolor(BORDER)
            ax.imshow(img_rgb)
            ax.axis("off")
            _draw_boxes(ax, boxes)

            if r == 0:
                ax.set_title(f"tanh={tanh_s}", color=ACCENT,
                             fontsize=8.5, fontweight="bold", pad=3)
            if c == 0:
                ax.set_ylabel(
                    f"soften={'off' if soften == 1 else f'{soften}px'}",
                    color=ACCENT, fontsize=8.5, fontweight="bold"
                )
                ax.yaxis.label.set_rotation(0)
                ax.yaxis.label.set_ha("right")
                ax.yaxis.set_label_coords(-0.02, 0.5)

    fig.suptitle(
        f"Parameter sweep  —  {Path(image_path).name}  "
        f"(blur fixed at {FIXED_BLUR}px)\n"
        "rows = edge_soften_px   cols = tanh_scale   "
        "RFI boxes in red",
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
                      vertical_blur_px=41, edge_soften_px=5,
                      tanh_scale=50.0, context_px=30,
                      save=False, out_dir=None):
    """
    Zoomed crop for each labelled RFI box: original vs processed.

    WHY THIS IS THE MOST IMPORTANT FIGURE:
    The entire pipeline exists to make these specific targets more
    visible. This figure answers directly whether it is succeeding.

    What to look for:
    - The labelled region should appear as a distinct bright horizontal
      band in the processed crop — clearly brighter than its vertical
      neighbours (which should be close to mid-gray / 128)
    - The mean DN annotation shows quantitative contrast improvement.
      A good result: processed_mean noticeably above 128, while the
      immediate surrounding rows are close to 128.
    - If original and processed look identical, the target is likely
      too faint for the current tanh_scale — try lowering it.
    - If the entire crop is bright (not just the box), the background
      removal is incomplete — try increasing vertical_blur_px or
      edge_soften_px.

    context_px : pixels of surrounding context included in each crop.
    """
    if not boxes:
        print(f"  [SKIP] No labels for {Path(image_path).name}.")
        return None

    processed = run_pipeline(image_bgr, vertical_blur_px,
                             edge_soften_px, tanh_scale)
    orig_rgb  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    proc_rgb  = cv2.cvtColor(processed,  cv2.COLOR_BGR2RGB)
    H, W      = image_bgr.shape[:2]

    n_boxes = len(boxes)
    fig, axes = plt.subplots(n_boxes, 4,
                             figsize=(16, max(2.8 * n_boxes, 4)))
    fig.patch.set_facecolor(BG)
    if n_boxes == 1:
        axes = [axes]

    col_titles = ["Original (merged)", "Processed (merged)",
                  "Original (R ch.)",  "Processed (R ch.)"]

    for row, (x1, y1, x2, y2) in enumerate(boxes):
        # Expand crop with context, clamped to image bounds
        cx1 = max(0, x1 - context_px)
        cy1 = max(0, y1 - context_px)
        cx2 = min(W, x2 + context_px)
        cy2 = min(H, y2 + context_px)

        orig_crop = orig_rgb[cy1:cy2, cx1:cx2]
        proc_crop = proc_rgb[cy1:cy2, cx1:cx2]

        # Box position within crop
        bx1, by1 = x1 - cx1, y1 - cy1
        bx2, by2 = x2 - cx1, y2 - cy1
        box_in_crop = [(bx1, by1, bx2, by2)]

        imgs  = [orig_crop, proc_crop,
                 orig_crop[:, :, 0], proc_crop[:, :, 0]]
        cmaps = [None,       None,
                 "Reds_r",   "Reds_r"]

        for col, (img_show, cmap, title) in enumerate(
                zip(imgs, cmaps, col_titles)):
            ax = axes[row][col]
            ax.set_facecolor(PANEL_BG)
            for s in ax.spines.values():
                s.set_edgecolor(BORDER)
            ax.imshow(img_show,
                      cmap=cmap,
                      vmin=0 if cmap else None,
                      vmax=255 if cmap else None)
            ax.axis("off")
            _draw_boxes(ax, box_in_crop)
            if row == 0:
                ax.set_title(title, color=TEXT, fontsize=8.5,
                             pad=4, fontweight="bold")

        # Stats annotation on first column
        orig_mean = orig_rgb[y1:y2, x1:x2].mean()
        proc_mean = proc_rgb[y1:y2, x1:x2].mean()
        delta     = proc_mean - 128.0   # deviation from neutral gray
        axes[row][0].text(
            0.01, 0.99,
            f"Box {row+1}: {x2-x1}×{y2-y1}px\n"
            f"orig mean={orig_mean:.1f}  "
            f"proc mean={proc_mean:.1f}  "
            f"Δ128={delta:+.1f}",
            transform=axes[row][0].transAxes,
            va="top", color=ACCENT, fontsize=7,
            bbox=dict(facecolor="#000000", alpha=0.65,
                      pad=2, edgecolor="none")
        )

    fig.suptitle(
        f"Target crops  —  {Path(image_path).name}  "
        f"(blur={vertical_blur_px}  soften={edge_soften_px}  "
        f"tanh={tanh_scale})",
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
                             "If omitted, looks for <stem>.txt next to each image.")
    parser.add_argument("--blur",    type=int,   default=41,
                        help="vertical_blur_px. Fixed at 41 for ~10px targets. "
                             "Only change if targets are significantly taller.")
    parser.add_argument("--soften",  type=int,   default=5,
                        help="edge_soften_px. Default 5. Set to 1 to disable.")
    parser.add_argument("--tanh",    type=float, default=50.0,
                        help="tanh_scale. Default 50. Lower for strong-RFI datasets.")
    parser.add_argument("--tuning",  action="store_true",
                        help="Produce edge_soften × tanh_scale parameter sweep.")
    parser.add_argument("--targets", action="store_true",
                        help="Produce zoomed target crop figure (requires labels).")
    parser.add_argument("--save",    action="store_true",
                        help="Save all figures to disk.")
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
            label_path = p.with_suffix(".txt")

        boxes = load_labels(label_path, w, h)
        n_lbl = len(boxes)
        print(f"  Labels: {label_path}  →  {n_lbl} box(es)")

        # ── Figure 1: pipeline steps ──────────────────────────────
        steps = collect_steps(image, args.blur, args.soften, args.tanh)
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
                              edge_soften_px=args.soften,
                              tanh_scale=args.tanh,
                              save=args.save, out_dir=args.out_dir)

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()