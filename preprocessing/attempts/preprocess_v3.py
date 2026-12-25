"""
preprocess_sar_rfi.py
─────────────────────
Preprocessing pipeline for SAR quicklook RGB images for RFI
anomaly detection using YOLO or RF-DETR.

DESIGN RATIONALE
────────────────
Analysis of annotated images revealed that RFI targets are:
  - Extremely thin: 4–13px tall, 12–158px wide
  - Extremely low contrast: only +2 to +7 DN above local background
    (out of a 0–255 range)
  - Horizontal in orientation

All "feature enhancement" approaches (Gabor filters, morphological
top-hat, CLAHE) are counterproductive for this target type:
  - Gabor kernels (15px) are larger than the target height (4px)
  - Top-hat background removal destroys thin lines entirely
  - CLAHE redistributes global contrast, flattening the localised
    +2–7 DN anomaly that defines the target

The correct approach is to suppress everything EXCEPT the local
row-wise brightness anomaly that the RFI creates. Three steps:

    1. Vertical background estimation
       A heavy vertical-only blur estimates the smooth background
       along each column. It captures scene variation (land/ocean
       gradients, vignetting) while being blind to horizontal lines,
       which average out over the blur window.

    2. Residual extraction + amplification
       Subtracting the background isolates horizontal RFI streaks.
       The residual is amplified and re-centered at 128 so the model
       receives a well-distributed, symmetric input.

    3. Percentile contrast stretch
       Maps the amplified residual to [0, 255] consistently across
       scenes. NORM_MINMAX is avoided because a single outlier pixel
       would compress everything else.

What is intentionally NOT included:
  - Log scaling   : quicklooks are already tone-mapped; a second pass
                    over-compresses and hides tiny contrast differences
  - Median filter : blurs thin lines before the model sees them
  - Gabor filter  : kernel larger than target; fires on land/ocean edges
  - Top-hat       : destroys thin horizontal targets entirely
  - CLAHE         : redistributes contrast globally, masking +2–7 DN
"""

import cv2
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════
#  Core processing functions
# ══════════════════════════════════════════════════════════════════

def estimate_background(channel_float, vertical_blur_px=31):
    """
    Estimate the spatially smooth background using a vertical-only blur.

    WHY VERTICAL-ONLY:
    RFI appears as horizontal lines spanning many columns but only a
    few rows. A vertical blur (tall, narrow kernel) averages each pixel
    with its neighbours above and below, which:
      - Smooths slow vertical scene variation (land/ocean gradients,
        illumination fall-off, polarimetric shading)
      - Is completely blind to horizontal lines — a horizontal feature
        contributes equally to every row in the blur window and
        therefore survives intact through the subtraction step

    A horizontal or isotropic blur would partially average out the
    RFI lines themselves, degrading the residual signal.

    vertical_blur_px: height of the averaging kernel.
        Must be larger than the tallest expected RFI target (~13px).
        Recommended range: 25–51px for 500×400 quicklooks.

    Input:  float32 channel, any range
    Output: float32 background estimate, same shape
    """
    kernel = np.ones((vertical_blur_px, 1), dtype=np.float32) / vertical_blur_px
    return cv2.filter2D(channel_float, -1, kernel)


def extract_residual(channel_float, vertical_blur_px=31, amplify=8.0):
    """
    Subtract vertical background and amplify the residual.

    After subtraction the residual has a typical range of ±30 DN,
    with genuine RFI signals at +2–7 DN above the noise floor.
    Amplification and re-centering at 128 spreads this into a useful
    display range:  bright pixels (>128) = locally brighter than
    background, dark pixels (<128) = locally darker.

    amplify: scale factor applied before re-centering.
        Higher = more sensitive to faint RFI, but also amplifies noise.
        Tune visually using inspect_pipeline.py. Range 6–12 typical.

    Input:  float32 channel, any range
    Output: float32 residual, re-centered at 128
    """
    background = estimate_background(channel_float, vertical_blur_px)
    residual   = channel_float - background
    return residual * amplify + 128.0


def percentile_stretch(channel_float, p_low=1, p_high=99):
    """
    Clip to percentile range and stretch to [0, 255] uint8.

    WHY PERCENTILE CLIP INSTEAD OF NORM_MINMAX:
    After residual extraction the distribution is dominated by noise
    with a few genuine RFI peaks. Pure min/max anchors to the extremes
    of the noise — which vary between images — and compresses the RFI
    signal inconsistently across the dataset.
    Clipping at the 1st–99th percentile anchors to the bulk of the
    noise distribution and gives the model a consistent view of the
    residual regardless of scene type (ocean-only, mixed, coastal).

    Input:  float32 channel, any range
    Output: uint8 channel [0, 255]
    """
    p_lo = np.percentile(channel_float, p_low)
    p_hi = np.percentile(channel_float, p_high)

    # Guard: flat channel = no-data region or uniform black border
    if p_hi - p_lo < 1e-6:
        return np.zeros_like(channel_float, dtype=np.uint8)

    clipped = np.clip(channel_float, p_lo, p_hi)
    return ((clipped - p_lo) / (p_hi - p_lo) * 255.0).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════
#  Full pipeline
# ══════════════════════════════════════════════════════════════════

def preprocess_sar_rfi(image,
                       vertical_blur_px=31,
                       amplify=8.0,
                       p_low=1,
                       p_high=99):
    """
    Minimal targeted preprocessing for SAR quicklook RFI detection.

    Pipeline per channel:
        1. estimate_background()  — vertical blur, scene-blind to H lines
        2. extract_residual()     — subtract bg, amplify, center at 128
        3. percentile_stretch()   — consistent [0, 255] uint8 output

    Parameters
    ──────────
    vertical_blur_px : int
        Vertical blur window. Must exceed tallest RFI target (~13px).
        Increase for images with strong large-scale vertical gradients.
    amplify : float
        Residual amplification. Tune with inspect_pipeline.py.
    p_low, p_high : float
        Percentile bounds for final stretch.

    Input:  BGR uint8 image (OpenCV standard)
    Output: BGR uint8 image (YOLO / RF-DETR compatible)
    """
    img_float = image.astype(np.float32)
    channels  = []

    for i in range(3):
        channel  = img_float[:, :, i]
        residual = extract_residual(channel, vertical_blur_px, amplify)
        channels.append(percentile_stretch(residual, p_low, p_high))

    return cv2.merge(channels)


# ══════════════════════════════════════════════════════════════════
#  Dataset builder
# ══════════════════════════════════════════════════════════════════

def build_processed_dataset(input_root,
                            output_root,
                            vertical_blur_px=31,
                            amplify=8.0):
    """
    Mirrors a YOLO-format dataset directory tree, applying
    preprocess_sar_rfi() to every image and copying labels unchanged.

    Labels reference pixel positions in the original image geometry.
    Preprocessing only changes pixel values, not spatial dimensions,
    so all bounding box coordinates remain valid without modification.

    Expected input layout:
        input_root/
            images/train/  images/val/  images/test/
            labels/train/  labels/val/  labels/test/
    """
    input_path  = Path(input_root)
    output_path = Path(output_root)

    for split in ["train", "val", "test"]:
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
                amplify=amplify,
            )
            cv2.imwrite(str(img_out / f.name), processed)

            label_file = lbl_in / (f.stem + ".txt")
            if label_file.exists():
                shutil.copy2(label_file, lbl_out / label_file.name)

    print("\nDone.")


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    # Tune vertical_blur_px and amplify using inspect_pipeline.py first.
    build_processed_dataset(
        input_root  = "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset",
        output_root = "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset_preprocessed",    
        vertical_blur_px = 31,
        amplify          = 8.0,
    )