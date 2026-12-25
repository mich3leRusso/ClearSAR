import cv2
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════
#  Shared utility functions
# ══════════════════════════════════════════════════════════════════

def robust_normalize(channel, p_low=1, p_high=99):
    """
    Percentile-clipped normalization to uint8.

    WHY THIS INSTEAD OF NORM_MINMAX:
    NORM_MINMAX stretches the full [min, max] range to [0, 255].
    In SAR imagery this is unreliable because:
      - A single very bright pixel (ship, corner reflector, strong RFI)
        can pull max to an extreme value, crushing everything else into
        a narrow low range and making RFI invisible.
      - Scene content varies widely (ocean-only vs mixed vs urban), so
        min/max shift dramatically between images, producing inconsistent
        normalization across the dataset. The model then sees RFI at
        different apparent intensities depending on the scene — exactly
        the kind of spurious covariate shift that degrades detection.
    Clipping to the 1st–99th percentile anchors the stretch to the
    bulk of the distribution, making normalization stable across scenes
    while preserving the relative brightness of RFI outliers.

    Input:  float32 or uint8 channel (any range)
    Output: uint8 channel [0, 255]
    """
    p_lo_val = np.percentile(channel, p_low)
    p_hi_val = np.percentile(channel, p_high)

    # Guard against flat channels (e.g. pure-black borders / no-data regions)
    if p_hi_val - p_lo_val < 1e-6:
        return np.zeros_like(channel, dtype=np.uint8)

    clipped    = np.clip(channel, p_lo_val, p_hi_val)
    normalized = (clipped - p_lo_val) / (p_hi_val - p_lo_val) * 255.0
    return normalized.astype(np.uint8)


def get_adaptive_clahe(channel_uint8):
    """
    Choose CLAHE clipLimit based on whether the channel histogram
    is unimodal or bimodal.

    WHY ADAPTIVE CLIP LIMIT:
    SAR scene content varies significantly across acquisitions:
      - Homogeneous scenes (open ocean, uniform land) produce a
        unimodal histogram. A standard clipLimit (2.5) works well —
        there is a single dominant regime to enhance.
      - Mixed scenes (ocean + land, coastal) produce a bimodal
        histogram with two peaks separated by a valley. With a high
        clipLimit, CLAHE over-enhances the inter-peak valley,
        creating artificial contrast bands that can look like RFI
        to the detector. Lowering clipLimit to 1.5 suppresses this.
    Bimodality is detected by counting significant local maxima in a
    smoothed histogram. If two or more peaks are found above 15% of
    the global maximum, the distribution is treated as bimodal.

    Input:  uint8 channel
    Output: cv2.CLAHE object configured for this channel's distribution
    """
    hist = cv2.calcHist([channel_uint8], [0], None, [256], [0, 256]).flatten()

    # Smooth the histogram before peak detection.
    # Kernel width of 15 bins (~6% of the 0-255 range) merges noisy
    # micro-peaks while preserving true distributional modes.
    hist_smooth = cv2.GaussianBlur(
        hist.reshape(1, -1).astype(np.float32), (1, 15), 0
    ).flatten()

    # A peak must be a local maximum AND above 15% of the global max.
    # The 15% threshold prevents minor shoulders from being counted
    # as distinct modes.
    threshold = hist_smooth.max() * 0.15
    peaks = np.where(
        (hist_smooth[1:-1] > hist_smooth[:-2]) &   # rising from left
        (hist_smooth[1:-1] > hist_smooth[2:])  &   # falling to right
        (hist_smooth[1:-1] > threshold)             # significant height
    )[0]

    is_bimodal = len(peaks) >= 2
    clip_limit = 1.5 if is_bimodal else 2.5

    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))


# ══════════════════════════════════════════════════════════════════
#  Core pipeline steps
# ══════════════════════════════════════════════════════════════════

def apply_directional_enhancement(channel_float):
    """
    Highlights linear RFI features using a fusion of Horizontal
    and Vertical Gabor filters.

    RFI in SAR manifests as narrow, high-intensity streaks in H or V
    directions. Gabor filters are band-pass filters tuned to a specific
    orientation and spatial frequency — they respond strongly to lines
    aligned with their orientation while suppressing background clutter.

    Input:  float32 channel, arbitrary positive range (post-log)
    Output: float32 Gabor response map, same shape
    """
    ksize = 15    # kernel size — should be larger than the streak width
    sigma = 3.0   # Gaussian envelope width — controls spatial extent
    lambd = 8.0   # sinusoid wavelength — tune to match streak width
    gamma = 0.5   # aspect ratio — < 1 makes the filter elongated

    g_horiz = cv2.getGaborKernel((ksize, ksize), sigma, 0,         lambd, gamma, 0, ktype=cv2.CV_32F)
    g_vert  = cv2.getGaborKernel((ksize, ksize), sigma, np.pi / 2, lambd, gamma, 0, ktype=cv2.CV_32F)

    res_h = cv2.filter2D(channel_float, cv2.CV_32F, g_horiz)
    res_v = cv2.filter2D(channel_float, cv2.CV_32F, g_vert)

    # Take the maximum response: a pixel is enhanced if it is anomalous
    # in either the H or V direction.
    return cv2.max(res_h, res_v)


def remove_background_tophat(channel_uint8):
    """
    Multi-orientation morphological top-hat to isolate narrow bright
    RFI streaks (H, V, and their intersections) from the smooth
    SAR background.

    WHY TOP-HAT FOR BACKGROUND REMOVAL:
    Top-hat = image − morphological_opening(image).
    The opening step uses a structurally elongated kernel to estimate
    the "background" (everything wider than the kernel passes through).
    Subtracting it leaves only features narrower than the kernel —
    i.e. the RFI streaks — while suppressing spatially smooth
    variations in scene backscatter (ocean swell, land texture).
    This is more robust than Gaussian subtraction near bright point
    targets (ships) because it relies on local minima, not averages.

    Three kernel orientations are combined:
      - Horizontal (41×1):  captures H-direction streaks
      - Vertical   (1×41):  captures V-direction streaks
      - Cross      (21×21): captures H/V intersection blobs,
                            which neither elongated kernel handles well

    Kernel length (41 px) should be:
      - longer  than the widest expected RFI streak
      - shorter than the spatial scale of background variation
    Tune for your image resolution (default suits ~500×400 quicklooks).

    Input:  uint8 channel  [0, 255]
    Output: uint8 residual [0, 255]  — background suppressed
    """
    k_h     = cv2.getStructuringElement(cv2.MORPH_RECT,  (41,  1))   # horizontal streaks
    k_v     = cv2.getStructuringElement(cv2.MORPH_RECT,  ( 1, 41))   # vertical streaks
    k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (21, 21))   # H/V intersections

    tophat_h = cv2.morphologyEx(channel_uint8, cv2.MORPH_TOPHAT, k_h)
    tophat_v = cv2.morphologyEx(channel_uint8, cv2.MORPH_TOPHAT, k_v)
    tophat_x = cv2.morphologyEx(channel_uint8, cv2.MORPH_TOPHAT, k_cross)

    combined = cv2.max(tophat_h, tophat_v)
    combined = cv2.max(combined, tophat_x)
    return combined


# ══════════════════════════════════════════════════════════════════
#  Full pipeline
# ══════════════════════════════════════════════════════════════════

def preprocess_sar_rfi(image):
    """
    Full per-channel preprocessing pipeline for multi-polarization
    SAR quicklook RGB images, optimised for RFI anomaly detection.

    Pipeline order (per channel):
        1. Log scaling                  — compress SAR dynamic range
        2. Robust normalization         — percentile-clipped → uint8
        3. Background removal (top-hat) — isolate RFI streaks
        4. Directional filter (Gabor)   — enhance H/V linear features
        5. Robust normalization         — re-anchor Gabor response
        6. Adaptive CLAHE               — contrast boost tuned to
                                          histogram shape (uni/bimodal)

    Median filtering is intentionally omitted: it blurs the narrow
    linear streaks that define RFI before the Gabor filter sees them.

    Input:  BGR uint8 image  (OpenCV standard)
    Output: BGR uint8 image  (YOLO / RF-DETR compatible)
    """

    # ── 1. Log scaling ────────────────────────────────────────────
    # SAR backscatter spans many orders of magnitude. Linear display
    # crushes low-return areas (ocean) to black while bright targets
    # clip to white, hiding RFI variation within the bright tail.
    # log10(1 + 9x) maps [0,1] → [0,1] with strong compression of
    # the top end, spreading the bulk of the distribution into the
    # mid-range where subsequent steps are most effective.
    img_float = image.astype(np.float32) / 255.0
    img_log   = np.log1p(img_float * 9) / np.log(10)   # float32, [0, 1]

    processed_channels = []

    for i in range(3):
        channel = img_log[:, :, i]   # float32, roughly [0, 1]

        # ── 2. Robust normalization (pre background removal) ──────
        # Convert log-scaled float to uint8 for morphological ops.
        # Percentile clipping prevents a single bright outlier pixel
        # from compressing the rest of the scene into a narrow range,
        # and ensures consistent scaling across scenes with different
        # backscatter distributions (ocean vs mixed vs urban).
        ch_uint8 = robust_normalize(channel)

        # ── 3. Background removal (top-hat) ───────────────────────
        # Isolate narrow RFI streaks by subtracting the spatially
        # smooth scene background. Gabor and CLAHE then operate on
        # the clean residual signal, dramatically improving their
        # sensitivity compared to running on the full scene.
        bg_removed = remove_background_tophat(ch_uint8)

        # ── 4. Directional filtering (Gabor) ─────────────────────
        # Gabor filters tuned to H and V orientations amplify linear
        # RFI features while suppressing isotropic noise and point
        # targets (ships), which are not directionally coherent.
        # Float32 is used for numerical precision.
        bg_float = bg_removed.astype(np.float32) / 255.0
        dir_feat = apply_directional_enhancement(bg_float)

        # ── 5. Robust normalization (pre CLAHE) ───────────────────
        # Re-anchor the Gabor response to [0, 255].
        # Gabor responses can have extreme positive outliers at strong
        # edges; percentile clipping prevents these from dominating
        # the stretch and hiding the bulk of the RFI signal.
        dir_uint8 = robust_normalize(dir_feat)

        # ── 6. Adaptive CLAHE ─────────────────────────────────────
        # Local contrast enhancement to make RFI stand out.
        # clipLimit is chosen per-channel based on histogram shape:
        #   - Unimodal  → clipLimit 2.5 (full enhancement)
        #   - Bimodal   → clipLimit 1.5 (prevents artificial contrast
        #     bands in the inter-peak valley mimicking RFI)
        clahe    = get_adaptive_clahe(dir_uint8)
        enhanced = clahe.apply(dir_uint8)

        processed_channels.append(enhanced)

    return cv2.merge(processed_channels)


# ══════════════════════════════════════════════════════════════════
#  Dataset builder
# ══════════════════════════════════════════════════════════════════

def build_processed_dataset(input_root, output_root):
    """
    Mirrors a YOLO-format dataset directory tree, applying
    preprocess_sar_rfi() to every image and copying labels unchanged.

    Expected input layout:
        input_root/
            images/train/  images/val/  images/test/
            labels/train/  labels/val/  labels/test/
    """
    input_path  = Path(input_root)
    output_path = Path(output_root)

    splits = ["train", "val", "test"]

    for split in splits:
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

            processed = preprocess_sar_rfi(img)
            cv2.imwrite(str(img_out / f.name), processed)

            # Copy label file as-is (bounding boxes are unchanged)
            label_file = lbl_in / (f.stem + ".txt")
            if label_file.exists():
                shutil.copy2(label_file, lbl_out / label_file.name)

    print("\nDone.")


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    build_processed_dataset(
        input_root  = "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset",
        output_root = "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset_preprocessed",
    )