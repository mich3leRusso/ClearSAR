import cv2
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm


def apply_directional_enhancement(channel_float):
    """
    Highlights linear RFI features using a fusion of Horizontal
    and Vertical Gabor filters.

    Input:  float32 channel, arbitrary positive range (post-log)
    Output: float32 Gabor response map, same shape
    """
    ksize = 15
    sigma = 3.0
    lambd = 8.0
    gamma = 0.5

    g_horiz = cv2.getGaborKernel((ksize, ksize), sigma, 0,          lambd, gamma, 0, ktype=cv2.CV_32F)
    g_vert  = cv2.getGaborKernel((ksize, ksize), sigma, np.pi / 2,  lambd, gamma, 0, ktype=cv2.CV_32F)

    res_h = cv2.filter2D(channel_float, cv2.CV_32F, g_horiz)
    res_v = cv2.filter2D(channel_float, cv2.CV_32F, g_vert)

    return cv2.max(res_h, res_v)


def remove_background_tophat(channel_uint8):
    """
    Multi-orientation morphological top-hat to isolate narrow bright
    RFI streaks (H, V, and their intersections) from the smooth
    SAR background.

    Kernel length (41 px) should be:
      - longer  than the widest expected RFI streak
      - shorter than the spatial scale of background variation
    Tune for your image resolution (default suits ~500x400 quicklooks).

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


def preprocess_sar_rfi(image):
    """
    Full per-channel preprocessing pipeline for multi-polarization
    SAR quicklook RGB images, optimised for RFI anomaly detection.

    Pipeline order (per channel):
        1. Log scaling          — compress SAR dynamic range
        2. Background removal   — isolate RFI streaks via top-hat
        3. Directional filter   — Gabor enhances H/V linear features
        4. CLAHE                — local contrast boost on clean signal

    Median filtering is intentionally omitted: it blurs the narrow
    linear streaks that define RFI before the Gabor filter sees them.

    Input:  BGR uint8 image  (OpenCV standard)
    Output: BGR uint8 image  (YOLO / RF-DETR compatible)
    """

    # ── 1. Log scaling ────────────────────────────────────────────
    # maps [0, 255] → [0, ~1] with log10(1 + 9x) so [0,1]→[0,1]
    img_float = image.astype(np.float32) / 255.0
    img_log   = np.log1p(img_float * 9) / np.log(10)   # shape H×W×3, float32
    
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    processed_channels = []

    for i in range(3):
        channel = img_log[:, :, i]   # float32, roughly [0, 1]

        # ── 2. Background removal ─────────────────────────────────
        # Top-hat needs uint8; use per-image NORM_MINMAX here only
        # because we are converting float log-space → display space.
        ch_uint8   = cv2.normalize(channel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        bg_removed = remove_background_tophat(ch_uint8)   # uint8 residual

        # ── 3. Directional filtering (Gabor) ─────────────────────
        # Operate in float for numerical precision
        bg_float = bg_removed.astype(np.float32) / 255.0
        dir_feat = apply_directional_enhancement(bg_float)

        # ── 4. CLAHE ─────────────────────────────────────────────
        dir_uint8 = cv2.normalize(dir_feat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        enhanced  = clahe.apply(dir_uint8)

        processed_channels.append(enhanced)

    return cv2.merge(processed_channels)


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
            if split != "test": # test does not have labels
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

    
