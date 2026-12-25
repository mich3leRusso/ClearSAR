"""
preprocess_sar_rfi.py
─────────────────────
Preprocessing pipeline for SAR quicklook RGB images for RFI
anomaly detection using YOLO or RF-DETR.

DESIGN RATIONALE
────────────────
Analysis of annotated images revealed that RFI targets are:
  - Consistently ~10px tall, 12–158px wide
  - Extremely low contrast: +2 to +7 DN above local background
    in faint cases, higher in stronger cases
  - Horizontal in orientation
  - Always superimposed on a spatially smooth but large-amplitude
    background (scene backscatter, land/ocean gradients)

The background is the enemy: at 0–255 DN, a +5 DN RFI signal
sitting on a 60 DN background is invisible to any global contrast
operation. The correct approach is to remove the background locally
and then stretch only the residual.

Pipeline (3 steps, applied independently per channel):

    1. Edge softening  (optional horizontal pre-blur)
       A narrow horizontal Gaussian blur softens sharp lateral
       transitions (e.g. land/ocean coastlines) before the vertical
       blur sees them. Without this, a sharp vertical edge creates a
       large spike in the residual that can mask nearby RFI.
       This step does NOT affect horizontal RFI streaks — they are
       much longer than the softening kernel and are unchanged.

    2. Vertical background estimation + residual extraction
       A 1D box filter (41px tall × 1px wide) slides down each column
       and averages the local brightness. This captures slow vertical
       scene variation while being geometrically blind to horizontal
       lines (which average out over the 41px window).
       The background is subtracted, leaving only local anomalies.
       The residual is compressed with tanh() rather than linear
       amplification — tanh is nearly linear near zero (faint RFI is
       boosted proportionally) but saturates for large values (strong
       RFI doesn't clip). This naturally handles both faint and strong
       targets in a mixed dataset without a separate amplify parameter.

    3. Percentile contrast stretch
       Maps the tanh-compressed residual to [0, 255] uint8, anchored
       to the 1st–99th percentile rather than min/max. This gives
       consistent scaling across scenes regardless of content
       (open ocean vs coastal vs land-heavy).

FIXED PARAMETERS (derived from dataset analysis):
    vertical_blur_px = 41   — 4× the ~10px target height
    tanh_scale       = 50   — transition point in DN units;
                              residuals < 50 DN boosted nearly linearly,
                              residuals > 50 DN compressed toward ±1

TUNABLE PARAMETER:
    edge_soften_px   = 5    — horizontal pre-blur kernel width.
                              Increase for scenes with very sharp coastlines.
                              Set to 1 (disabled) for open-ocean-only datasets
                              where there are no lateral edges.

What is intentionally NOT included:
  - Log scaling   : quicklooks are already tone-mapped; a second pass
                    over-compresses and hides tiny DN differences
  - Median filter : blurs thin lines before the model sees them
  - Gabor filter  : kernel larger than target height; fires on land edges
  - Top-hat       : destroys thin horizontal targets entirely
  - CLAHE         : redistributes contrast globally, masking +2–7 DN targets
"""

import cv2
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════
#  Core processing functions
# ══════════════════════════════════════════════════════════════════

def estimate_background(channel_float,
                        vertical_blur_px=41,
                        edge_soften_px=5):
    """
    Estimate the spatially smooth background using a vertical-only blur,
    with optional horizontal edge softening applied first.

    WHY EDGE SOFTENING:
    Sharp lateral transitions (coastlines, image borders) create a
    large spike in the vertical residual because the blur sees a
    sudden step change in column values. Even a 5px horizontal
    Gaussian rounds off this edge enough to suppress the artifact
    without affecting RFI streaks, which are orders of magnitude
    longer than 5px and are unchanged by such a narrow kernel.

    WHY VERTICAL-ONLY BLUR:
    RFI appears as horizontal lines — few rows, many columns.
    A vertical 1D kernel averages each pixel with its vertical
    neighbours, capturing slow background variation (land/ocean
    gradients, vignetting) while being completely blind to horizontal
    lines, which contribute only ~10 of the 41 kernel positions and
    therefore barely affect the background estimate.

    vertical_blur_px : int
        Height of the averaging kernel. Must be > tallest RFI target.
        Fixed at 41px (≈4× the observed ~10px target height).
    edge_soften_px : int (odd number recommended)
        Width of the horizontal Gaussian pre-blur.
        Set to 1 to disable. Increase for sharp coastlines (up to ~15).

    Input:  float32 channel, any range
    Output: float32 background estimate, same shape
    """
    ch = channel_float

    # Optional horizontal edge softening
    if edge_soften_px > 1:
        # Force odd kernel size
        ksize = edge_soften_px if edge_soften_px % 2 == 1 else edge_soften_px + 1
        ch = cv2.GaussianBlur(ch, (ksize, 1), 0)

    # Vertical box filter — background estimate
    kernel = np.ones((vertical_blur_px, 1), dtype=np.float32) / vertical_blur_px
    return cv2.filter2D(ch, -1, kernel)


def extract_residual(channel_float,
                     vertical_blur_px=41,
                     edge_soften_px=5,
                     tanh_scale=50.0):
    """
    Subtract the background and compress the residual with tanh().

    WHY TANH INSTEAD OF LINEAR AMPLIFICATION:
    A fixed linear multiplier (e.g. ×8) works well for a narrow
    contrast range but fails for mixed datasets:
      - Too high → strong RFI saturates and clips to 255, losing
        internal structure that the detector could use
      - Too low  → faint RFI (+2–7 DN) stays near the noise floor
        and is invisible to the detector
    tanh() solves this by being nearly linear near zero and
    asymptotically saturating for large values:
      - Faint residuals (< tanh_scale DN) are amplified proportionally
      - Strong residuals (> tanh_scale DN) are compressed toward ±100
    The output is re-centered at 128 so values above 128 = locally
    brighter than background (RFI), below 128 = locally darker.

    tanh_scale : float
        DN value at which tanh compression begins.
        At this value tanh(1) ≈ 0.76, so contrast is still good.
        50 DN works well for this dataset's dynamic range.
        Decrease (→ 30) to compress strong RFI more aggressively.
        Increase (→ 80) to treat more of the range as "faint".

    Input:  float32 channel, any range
    Output: float32 residual, re-centered at 128, range ≈ [28, 228]
    """
    background    = estimate_background(channel_float, vertical_blur_px, edge_soften_px)
    residual      = channel_float - background
    residual_norm = residual / tanh_scale
    residual_soft = np.tanh(residual_norm)      # maps to (-1, +1)
    return residual_soft * 100.0 + 128.0        # maps to (28, 228)


def percentile_stretch(channel_float, p_low=1, p_high=99):
    """
    Clip to percentile range and stretch to [0, 255] uint8.

    WHY PERCENTILE CLIP INSTEAD OF NORM_MINMAX:
    After tanh compression the distribution is centered near 128 with
    residual noise as the main spread. Pure min/max anchors to the
    extremes of that noise — which vary between scenes — and compresses
    the actual RFI signal inconsistently across the dataset. Clipping
    at the 1st–99th percentile anchors to the bulk of the distribution,
    giving the model a consistent input regardless of scene type.

    Input:  float32 channel, any range
    Output: uint8 channel [0, 255]
    """
    p_lo = np.percentile(channel_float, p_low)
    p_hi = np.percentile(channel_float, p_high)

    # Guard: flat channel = no-data / pure black border
    if p_hi - p_lo < 1e-6:
        return np.zeros_like(channel_float, dtype=np.uint8)

    clipped = np.clip(channel_float, p_lo, p_hi)
    return ((clipped - p_lo) / (p_hi - p_lo) * 255.0).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════
#  Full pipeline
# ══════════════════════════════════════════════════════════════════

def preprocess_sar_rfi(image,
                       vertical_blur_px=41,
                       edge_soften_px=5,
                       tanh_scale=50.0,
                       p_low=1,
                       p_high=99):
    """
    Minimal targeted preprocessing for SAR quicklook RFI detection.

    Pipeline per channel:
        1. estimate_background()  — optional edge soften + vertical blur
        2. extract_residual()     — subtract bg, tanh compress, center at 128
        3. percentile_stretch()   — consistent [0, 255] uint8 output

    Parameters
    ──────────
    vertical_blur_px : int
        Vertical blur window. Fixed at 41px for ~10px tall targets.
        Increase if you encounter taller targets (rule: 4× target height).
    edge_soften_px : int
        Horizontal pre-blur to suppress coastline edge artifacts.
        Default 5. Set to 1 to disable for open-ocean-only images.
        Increase up to ~15 for very sharp high-contrast coastlines.
    tanh_scale : float
        Residual DN value at which tanh compression engages.
        Default 50. Decrease for datasets with only strong RFI.
        Increase for datasets with predominantly faint RFI.
    p_low, p_high : float
        Percentile bounds for final contrast stretch. Default: 1, 99.

    Input:  BGR uint8 image (OpenCV standard)
    Output: BGR uint8 image (YOLO / RF-DETR compatible)
    """
    img_float = image.astype(np.float32)
    channels  = []

    for i in range(3):
        channel  = img_float[:, :, i]
        residual = extract_residual(channel,
                                    vertical_blur_px=vertical_blur_px,
                                    edge_soften_px=edge_soften_px,
                                    tanh_scale=tanh_scale)
        channels.append(percentile_stretch(residual, p_low, p_high))

    return cv2.merge(channels)


# ══════════════════════════════════════════════════════════════════
#  Dataset builder
# ══════════════════════════════════════════════════════════════════

def build_processed_dataset(input_root,
                            output_root,
                            vertical_blur_px=41,
                            edge_soften_px=5,
                            tanh_scale=50.0):
    """
    Mirrors a YOLO-format dataset directory tree, applying
    preprocess_sar_rfi() to every image and copying labels unchanged.

    Labels reference pixel positions in the original image geometry.
    Preprocessing changes only pixel values, not spatial dimensions,
    so all bounding box coordinates remain valid without modification.

    Expected input layout:
        input_root/
            images/train/  images/val/  images/test/
            labels/train/  labels/val/  labels/test/
    """
    input_path  = Path(input_root)
    output_path = Path(output_root)

    #for split in ["train", "val", "test"]:
    for split in ["test"]:
        img_in = input_path  / "images" / split
        lbl_in = input_path  / "labels" / split

        if not img_in.exists():
            continue

        img_out = output_path / "images" / split
        lbl_out = output_path / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        image_files = sorted(img_in.glob("*.*"))
        print(f"\nProcessing [{split}]  —  {len(image_files)} images")

        for f in tqdm(image_files, unit="img"):
            img = cv2.imread(str(f))
            if img is None:
                print(f"  [WARN] Could not read {f.name}, skipping.")
                continue

            processed = preprocess_sar_rfi(
                img,
                vertical_blur_px=vertical_blur_px,
                edge_soften_px=edge_soften_px,
                tanh_scale=tanh_scale,
            )
            cv2.imwrite(str(img_out / f.name), processed)
            continue

            # Labels are geometry-invariant — copy as-is
            label_file = lbl_in / (f.stem + ".txt")
            if label_file.exists():
                shutil.copy2(label_file, lbl_out / label_file.name)

    print("\nDone.")


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    # Recommended workflow:
    #   1. Run inspect_pipeline.py --tuning --targets on a sample of images
    #   2. Verify tanh_scale and edge_soften_px visually
    #   3. Run this script on the full dataset
    build_processed_dataset(
        input_root  = "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset",
        output_root = "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset_preprocessed",   
        vertical_blur_px = 41,    # fixed: 4× observed ~10px target height
        edge_soften_px   = 5,     # tune up for sharp coastlines
        tanh_scale       = 50.0,  # tune down for strong-only RFI datasets
    )