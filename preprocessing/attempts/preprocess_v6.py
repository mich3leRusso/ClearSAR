import cv2
import numpy as np
from pathlib import Path
from matplotlib import pyplot as plt
from tqdm import tqdm
import shutil

def save_rfi_comparison(original_rgb, processed_uint8, save_path):
    """
    Saves a comparison of the 5 key stages:
    1. Original RGB
    2. Stretched (Ch3)
    3. CLAHE (Local Contrast)
    4. Top-Hat (Structural)
    5. Final 3-Channel Composite
    """
    # Extract the individual channels from our processed result
    # ch_clahe = processed_uint8[:,:,0]
    # ch_tophat = processed_uint8[:,:,1]
    # ch_stretched = processed_uint8[:,:,2]
    
    titles = ['Original RGB', 'Band 3 Stretched', 'Band 3 CLAHE', 'Band 3 Top-Hat', 'Final Composite']
    images = [
        original_rgb, 
        processed_uint8[:,:,2], 
        processed_uint8[:,:,0], 
        processed_uint8[:,:,1], 
        processed_uint8
    ]

    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    
    for i, ax in enumerate(axes):
        # Use gray colormap for single channels, None for RGB
        cmap = 'gray' if i > 0 and i < 4 else None
        ax.imshow(images[i], cmap=cmap)
        ax.set_title(titles[i])
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()

def preprocess_rfi(image_rgb, save_path = None):

    # Convert to float for math
    b0 = image_rgb[:, :, 0].astype(np.float32)
    b1 = image_rgb[:, :, 1].astype(np.float32)
    b2 = image_rgb[:, :, 2].astype(np.float32)

    """
    eps = 1e-6
    rfi_pop = (b1 - b0) / (b1 + b0 + eps) + (b2 - b0) / (b2 + b0 + eps)

    # Normalize [-2, +2] -> [0, 255]
    rfii_norm = (rfi_pop + 2.0) / 4.0          # -> [0, 1]
    rfi_pop_uint8 = np.clip(rfii_norm * 255, 0, 255).astype(np.uint8)
    """

    # numerator = b1 * b2
    # denominator = b1 * b0 + 1
    # rfi_pop = numerator / denominator
    # rfi_pop = 2 * b2 / (b0 + 1)
    # 4. Robust Stretching (2% to 98% percentile)
    # p_low, p_high = np.percentile(rfi_pop, (2, 98))
    # rfi_pop = np.clip((rfi_pop - p_low) / (p_high - p_low + 1e-6) * 255, 0, 255)
    # Cast to uint8 now so we can apply morphological filters
    # rfi_pop_uint8 = rfi_pop.astype(np.uint8)

    
    b0 = image_rgb[:, :, 0].astype(np.float32)  # R — co-pol, RFI-invisible
    b1 = image_rgb[:, :, 1].astype(np.float32)  # G — cross-pol, RFI-visible
    b2 = image_rgb[:, :, 2].astype(np.float32)  # B — ratio band, RFI-visible

    dG = b1 - b0
    dB = b2 - b0

    p=2.0
    eps = 1e-6

    rfii = np.sign(dG) * np.abs(dG)**p + np.sign(dB) * np.abs(dB)**p

    # Normalize to [0, 255] using percentile clipping
    p1, p99 = np.percentile(rfii, 1), np.percentile(rfii, 99)
    rfii_norm = np.clip((rfii - p1) / (p99 - p1 + eps), 0, 1)
    rfi_pop_uint8 = (rfii_norm * 255).astype(np.uint8)

    final_composite = cv2.merge([rfi_pop_uint8, rfi_pop_uint8, rfi_pop_uint8])

    if save_path is not None:
        save_rfi_comparison(image_rgb, final_composite, save_path)
    
    return final_composite


# ══════════════════════════════════════════════════════════════════
#  Dataset builder
# ══════════════════════════════════════════════════════════════════

def build_processed_dataset(input_root, output_root, viz_root):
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
    viz_path = Path(viz_root)
    viz_path.mkdir(parents=True, exist_ok=True)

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
            
            viz_img_path = viz_path/ f.name if split == "train" and f.name in ["10.png", "90.png", "356.png"] else None
            processed = preprocess_rfi(img, viz_img_path)
            cv2.imwrite(str(img_out / f.name), processed)
            
            if split == "test":
                continue
            
            # Labels are geometry-invariant — copy as-is
            label_file = lbl_in / (f.stem + ".txt")
            if label_file.exists():
                shutil.copy2(label_file, lbl_out / label_file.name)

    print("\nDone.")


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    # Recommended workflow:
    build_processed_dataset(
        input_root  = "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset",
        output_root = "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset_preprocessed_v5",
        viz_root= "/home/simone/myprojects/ClearSAR/inspectv6",
    )