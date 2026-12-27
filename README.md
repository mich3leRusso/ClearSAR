# ClearSAR – RFI Detection in Sentinel-1 SAR Imagery

My work on the **[ClearSAR Challenge](https://platform-challenges.philab.esa.int/clear-sar)** (ESA Φ-lab / AI4EO): detecting and localizing **radio-frequency interference (RFI)** in Sentinel-1 SAR quicklook images.

RFI comes from ground-based emitters such as radars and telecom transmitters. It shows up in SAR products as bright stripes and blobs that corrupt downstream analysis. Detecting it automatically is a step towards operational quality control of Sentinel-1 data.

> **Status:** work in progress. Results are added below as experiments complete.

---

## The task

| | |
|---|---|
| **Input** | Sentinel-1 quicklooks (RGB PNG) |
| **Output** | Bounding boxes around RFI artifacts, with confidence scores |
| **Data** | 3,940 images: 3,154 train (COCO-style annotations), 786 test |
| **Metric** | COCO mAP averaged over IoU 0.50:0.05:0.95 |

The hard part: RFI varies a lot in size, shape and intensity, and many images contain no RFI at all.

---

## Approach

**1. Baseline: Faster R-CNN**
The official starter pack (`starter_pack.ipynb`): a `fasterrcnn_mobilenet_v3_large_fpn` from torchvision, fine-tuned on the training set and exported to the submission format.

**2. YOLO detector** (`yolo.py`)
An Ultralytics YOLO pipeline with three modes (`train`, `eval`, `inference`), each driven by a YAML config so that experiments are reproducible and easy to compare.

**3. Keeping negative images** (`main.py`, `RFI_dataset.py`)
The starter pack throws away images with no RFI. Here they stay in the dataset as negatives with empty targets, so the model learns what clean SAR looks like and produces fewer false positives. Boxes are rescaled together with the images.

**4. Frequency-domain analysis** (`utils/convert_fft.py`)
RFI is often periodic, so it should leave a signature in the Fourier domain. This script computes FFT magnitude and phase spectra and overlays the ground-truth boxes on them, to see whether spectral features could help detection, either as an extra input channel or for preprocessing.

**5. Mask-based models (experimental)**
`RFIDataset.boxes_to_masks` turns boxes into binary instance masks, so mask-transformer models such as EoMT can be trained on the same data.

---

## Repository structure

```
├── starter_pack.ipynb     # Official baseline: Faster R-CNN training + submission
├── yolo.py                # YOLO train / eval / inference from YAML configs
├── main.py                # Data loading pipeline (keeps RFI-free images)
├── RFI_dataset.py         # PyTorch Dataset + box→mask conversion
├── open_dataset.py        # Inspect the EOTDL catalog
├── indent_json.py         # Pretty-print COCO annotation files
└── utils/
    ├── convert_fft.py     # FFT magnitude/phase analysis with GT overlays
    └── show_bbx.py        # Plot images with bounding boxes
```

---

## Getting started

### Install

```bash
pip install -r requirements.txt
pip install ultralytics pyyaml opencv-python pandas pyarrow tqdm
```

### Download the dataset

The dataset is distributed through [EOTDL](https://www.eotdl.com/datasets/ClearSAR):

```bash
eotdl datasets get ClearSAR -v 1 --assets -p <path>
```

### Run

```bash
# Baseline
jupyter notebook starter_pack.ipynb

# YOLO
python yolo.py --mode train     --config configs/train.yaml
python yolo.py --mode eval      --config configs/eval.yaml
python yolo.py --mode inference --config configs/inference.yaml

# FFT analysis of training images (saves fft_annotated.png)
python utils/convert_fft.py
```

Example `configs/train.yaml`. Every key except `model` is passed straight to Ultralytics `model.train()`:

```yaml
model: yolov8n.pt
data: configs/clearsar.yaml   # YOLO dataset file (paths + class names)
epochs: 100
imgsz: 640
batch: 16
```

---

## Results

| Model | Notes | mAP@[.50:.95] (val) |
|---|---|---|
| Faster R-CNN MobileNetV3-FPN | Starter-pack baseline | _TBD_ |
| YOLO | + negative images | _TBD_ |

---

## Credits

- Challenge and dataset: ESA Φ-lab, KP Labs, Bias Variance Labs and Telespazio UK, via [AI4EO](https://platform.ai4eo.eu/).
- The dataset is for **non-commercial use only**. See the challenge page for terms.
- The baseline notebook is adapted from the official ClearSAR starter pack.
