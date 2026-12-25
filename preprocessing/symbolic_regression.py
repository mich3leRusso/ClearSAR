import numpy as np
from PIL import Image
import glob, os
import pysr
import sympy

def load_dataset(images_dir, labels_dir, n_per_image=100):
    X_list, y_list = [], []

    img_paths = sorted(glob.glob(os.path.join(images_dir, "*.png")))
    print(f"Found {len(img_paths)} images")

    skipped = 0
    for img_path in img_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(labels_dir, stem + ".txt")

        # Skip images with no label file or empty label file
        if not os.path.exists(lbl_path) or os.path.getsize(lbl_path) == 0:
            skipped += 1
            continue

        img = np.array(Image.open(img_path).convert('RGB')).astype(np.float32) / 255.0
        H, W = img.shape[:2]
        pixels = img.reshape(-1, 3)

        # Build RFI mask from all boxes in this image
        mask = np.zeros(H * W, dtype=np.float32)
        with open(lbl_path) as f:
            for line in f:
                _, cx, cy, w, h = map(float, line.split())
                x1 = int((cx - w/2) * W); x2 = int((cx + w/2) * W)
                y1 = int((cy - h/2) * H); y2 = int((cy + h/2) * H)
                # convert 2D box to flat indices
                for row in range(max(0, y1), min(H, y2)):
                    start = row * W + max(0, x1)
                    end   = row * W + min(W, x2)
                    mask[start:end] = 1.0

        rfi_idx = np.where(mask == 1)[0]
        bg_idx  = np.where(mask == 0)[0]

        # Skip if no RFI pixels found (label file may exist but boxes may be empty)
        if len(rfi_idx) == 0:
            skipped += 1
            continue

        # Sample exactly N from each, with replacement if fewer pixels than N
        rfi_sample = np.random.choice(rfi_idx, size=n_per_image, replace=len(rfi_idx) < n_per_image)
        bg_sample  = np.random.choice(bg_idx,  size=n_per_image, replace=len(bg_idx)  < n_per_image)

        X_list.append(pixels[rfi_sample])
        X_list.append(pixels[bg_sample])
        y_list.append(np.ones(n_per_image))
        y_list.append(np.zeros(n_per_image))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    # Shuffle
    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]

    n_images = len(X_list) // 2
    print(f"Loaded {n_images} images (skipped {skipped})")
    print(f"Total samples: {len(X)} — RFI: {(y==1).sum()}, BG: {(y==0).sum()}")
    print(f"Expected: {n_images} images × 2 × {n_per_image} = {n_images * 2 * n_per_image}")
    return X, y


# Load data
X_train, y_train = load_dataset(
    "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset/images/train", 
    "/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset/labels/train",
)
y_train = np.where(y_train == 1, 1.0, -1.0)

# Run symbolic regression
model = pysr.PySRRegressor(
    niterations=200,
    binary_operators=["+", "-", "*", "/", "^"],
    unary_operators=[
        "square", "cube", "sqrt", "abs", "sign",
        "cbrt",        # cube root, complements sqrt for sub-linear scaling
        "log",   # log scaling, robust (avoids log(0))
        "exp",         # exponential amplification of differences
    ],
    extra_sympy_mappings={
        "log1p": lambda x: sympy.log(1 + sympy.Abs(x)),
    },
    # elementwise_loss="myloss(p, t) = (p - t)^2",  # non-weighted MSE,
    elementwise_loss="SmoothedL1HingeLoss(2.0)",  # or SigmoidLoss(), or SmoothedL1HingeLoss(2.0)"
    loss_scale="log", 
    maxsize=20,                     # max formula complexity
    populations=31,
    batching=True,                  # process in batches (memory-friendly)
    batch_size=500,
    parallelism="multithreading",
    constraints={"^": (-1, 3)},  # left arg any complexity, right arg max complexity 3 (keeps exponents simple)
    nested_constraints={
        "^": {"^": 0},            # no nested powers like (x^2)^3
        "exp": {"exp": 0},        # no exp(exp(x))
        "square": {"square": 1, "cube": 0},
        "cube":   {"cube": 0, "square": 0},
        "sqrt":   {"sqrt": 1},
    },
)

model.fit(X_train, y_train, variable_names=["R", "G", "B"])

# Inspect the Pareto front (complexity vs fitness trade-off)
print(model)

# Apply best formula to a new image
img = np.array(Image.open("/home/simone/myprojects/ClearSAR/ClearSAR/yolo_dataset/images/train/90.png").convert('RGB')).astype(np.float32) / 255.0
R, G, B = img[:,:,0], img[:,:,1], img[:,:,2]
rfii = model.predict(img.reshape(-1,3)).reshape(img.shape[:2])
# bring back to 0-255 range
rfii_min, rfii_max = rfii.min(), rfii.max()
rfii_norm = ((rfii - rfii_min) / (rfii_max - rfii_min) * 255).astype(np.uint8)
# Save as grayscale
Image.fromarray(rfii_norm, mode='L').save("rfii_output.png")

# CUBE(B) = 0.24
