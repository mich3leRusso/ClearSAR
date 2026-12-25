from rfdetr import RFDETRMedium
from yolo import read_yaml_config
from pathlib import Path
from PIL import Image
import json
import supervision as sv

def inference(config_file_path: str = "configs/rfdetr_predict.yaml", output_path: str = "rfdetr_sub.json") -> None:
    
    # Read YAML config file and transform it into a dict
    inference_args = read_yaml_config(config_file_path)

    print("PERFORMING INFERENCE WITH THE FOLLOWING ARGUMENTS:")
    print(inference_args, "\n")

    # Load the model
    model_checkpoint = inference_args.pop("model")
    
    # RFDETRMedium accepts a pretrain_weights argument for custom checkpoints
    model = RFDETRMedium(pretrain_weights=model_checkpoint)

    # Collect image paths (source can be a dir or glob pattern)
    source = inference_args.pop("source")
    source_path = Path(source)
    if source_path.is_dir():
        image_paths = sorted(source_path.glob("*.png")) + sorted(source_path.glob("*.jpg"))
    else:
        image_paths = sorted(Path(source_path.parent).glob(source_path.name))

    # ---------------

    # Create local folder for verification
    viz_path = Path(f"pred-rfdetr-{inference_args['threshold']}/")
    viz_path.mkdir(parents=True, exist_ok=True)

    # Initialize Annotators
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    # Convert predictions to COCO detection format
    detections = []
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")

        # RFDETRMedium.predict() returns a Detections object (supervision-style)
        result = model.predict(image, threshold=inference_args["threshold"])

        annotated_image = box_annotator.annotate(
            scene=image.copy(), 
            detections=result
        )

        # Create labels (e.g., "RFI 0.85")
        labels = [f"RFI {conf:.2f}" for conf in result.confidence]
        annotated_image = label_annotator.annotate(
            scene=annotated_image, 
            detections=result, 
            labels=labels
        )

        # Save the visual result
        save_name = viz_path / Path(image_path).name
        annotated_image.save(save_name)

        # Extract image_id from the filename stem (e.g. "1260.png" → 1260)
        image_id = int(Path(image_path).stem)

        # result.xyxy: np.ndarray of shape [N, 4] — [x_min, y_min, x_max, y_max]
        # result.confidence: np.ndarray of shape [N]
        for box, score in zip(result.xyxy, result.confidence):
            x_min, y_min, x_max, y_max = box
            # Convert to COCO [x, y, w, h] format
            coco_box = [x_min, y_min, x_max - x_min, y_max - y_min]
            detections.append({
                "image_id": image_id,
                "category_id": 1,
                "bbox": list(map(float, coco_box)),
                "score": float(score),
            })

    with open(output_path, "w") as f:
        json.dump(detections, f)

    print(f"Saved {len(detections)} detections to {output_path}")

if __name__ == "__main__":
    inference()