import cv2
import numpy as np
from pathlib import Path
from matplotlib import pyplot as plt
from tqdm import tqdm
import shutil
import math

def save_rfi_comparison(original_rgb, processed_uint8, save_path):
    
    titles = ['Original RGB', 'Band 3 Cubed', 'Bcubed RGB']
    images = [
        original_rgb, 
        processed_uint8[:,:,0], 
        processed_uint8
    ]

    fig, axes = plt.subplots(1, 3, figsize=(25, 5))
    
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
    b = image_rgb[:, :, 2].astype(np.float32) / 255.0

    # 1. Enhance signal/noise ratio
    # b_cubed = b ** 3
    b_cubed = np.sqrt(b)

    # 2. Use a "Robust" stretch (Percentile-based)
    # This prevents one bright bit of terrain from ruining the stretch
    vmin = np.percentile(b_cubed, 1) 
    vmax = np.percentile(b_cubed, 99) 
    
    # 3. Scale and Clip
    # This ensures values stay in 0-1 range before multiplying by 255
    img_stretched = np.clip((b_cubed - vmin) / (vmax - vmin + 1e-6), 0, 1)
    
    img_8bit = (img_stretched * 255).astype(np.uint8)

    final_composite = cv2.merge([img_8bit, img_8bit, img_8bit])
    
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
        output_root = "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset_cubeB",
        viz_root= "/home/simone/myprojects/ClearSAR/cubeB",
    )