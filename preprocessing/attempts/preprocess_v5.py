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
    """
    Final Preprocessing Pipeline for 10px RFI Detection
    Outputs: uint8 RGB-style image (0-255)
    """
    # 1. Extract the 3rd channel
    ch3 = image_rgb[:, :, 1].astype(np.float32) + 7 * image_rgb[:, :, 2].astype(np.float32)
    ch3 /= 8

    # 2. Robust Per-Image Percentile Scaling (2% to 98%)
    low, high = np.percentile(ch3, (2, 98))
    # Add a small epsilon to avoid division by zero
    ch3_stretched = np.clip((ch3 - low) / (high - low + 1e-6) * 255, 0, 255).astype(np.uint8)

    # 3. CLAHE (Local Contrast)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(21, 21))
    ch3_clahe = clahe.apply(ch3_stretched)

    # 4. White Top-Hat Transform
    # Using 11x11 kernel for ~10px RFI objects
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    ch3_tophat = cv2.morphologyEx(ch3_stretched, cv2.MORPH_TOPHAT, kernel)

    # 5. Final Multi-Feature Stacking (Integer output)
    # Channel 1: CLAHE (Local normalized)
    # Channel 2: Top-Hat (Isolated RFI)
    # Channel 3: Stretched (Global normalized)
    final_input = cv2.merge([ch3_clahe, ch3_tophat, ch3_stretched])

    if save_path is not None:
        save_rfi_comparison(image_rgb, final_input, save_path)


    return final_input.astype(np.uint8)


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
        viz_root= "/home/simone/myprojects/ClearSAR/ClearSAR/inspectv5",
    )