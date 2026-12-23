import json
from pathlib import Path


# 1. Define project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

LABEL_PATH = ROOT_DIR / "data" / "labels" / "traffic.json"
METRICS_DIR = ROOT_DIR / "results" / "metrics"


# 2. Define evaluation settings
IOU_THRESHOLD = 0.50
CONF_THRESHOLDS = (0.25, 0.50, 0.75)


# 3. Calculate Intersection over Union
def calculate_iou(box_a: tuple, box_b: tuple) -> float:
    """Calculate IoU between two bounding boxes in xyxy format."""

    # Extract coordinates
    x1_a, y1_a, x2_a, y2_a = box_a
    x1_b, y1_b, x2_b, y2_b = box_b

    # Validate bounding boxes
    if x2_a <= x1_a or y2_a <= y1_a:
        raise ValueError("Invalid bounding box A.")

    if x2_b <= x1_b or y2_b <= y1_b:
        raise ValueError("Invalid bounding box B.")

    # Calculate intersection coordinates
    x_left = max(x1_a, x1_b)
    y_top = max(y1_a, y1_b)

    x_right = min(x2_a, x2_b)
    y_bottom = min(y2_a, y2_b)

    # Calculate intersection dimensions
    intersection_width = max(0, x_right - x_left)
    intersection_height = max(0, y_bottom - y_top)

    # Calculate intersection area
    intersection_area = intersection_width * intersection_height

    # Calculate individual bounding box areas
    area_a = (x2_a - x1_a) * (y2_a - y1_a)
    area_b = (x2_b - x1_b) * (y2_b - y1_b)

    # Calculate union area
    union_area = area_a + area_b - intersection_area

    # Calculate IoU
    iou = intersection_area / union_area

    return iou

# 4. Load YOLOv8n predictions
def load_predictions(prediction_path: Path) -> list:
    """Load and prepare YOLOv8n predictions from a JSON file."""

    # Check file existence
    if not prediction_path.is_file():
        raise FileNotFoundError(
            f"Prediction file not found: {prediction_path}"
        )

    # Load JSON data
    with prediction_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Invalid prediction format.")

    predictions = []

    # Prepare prediction information
    for index, item in enumerate(data, start=1):

        prediction = {
            "id": index,
            "class_name": item["class_name"],
            "confidence": item["confidence"],
            "bbox": (
                item["x1"],
                item["y1"],
                item["x2"],
                item["y2"]
            )
        }

        predictions.append(prediction)

    # Sort predictions by descending confidence
    predictions.sort(
        key=lambda prediction: prediction["confidence"],
        reverse=True
    )

    return predictions

# 5. Prepare Ground Truth annotations
def prepare_ground_truth(
    label_path: Path,
    image_name: str
) -> list:
    """Convert VIA annotations from xywh to xyxy format."""

    # Check file existence
    if not label_path.is_file():
        raise FileNotFoundError(
            f"Ground Truth file not found: {label_path}"
        )

    # Load JSON data
    with label_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Invalid VIA annotation format.")

    # Find matching image
    image_data = None

    for item in data.values():
        if isinstance(item, dict) and item.get("filename") == image_name:
            image_data = item
            break

    if image_data is None:
        raise ValueError(
            f"No annotations found for image: {image_name}"
        )

    regions = image_data.get("regions")

    if not isinstance(regions, list) or not regions:
        raise ValueError("Invalid or empty Ground Truth annotations.")

    ground_truth = []

    # Convert bounding box format
    for index, region in enumerate(regions, start=1):

        shape = region["shape_attributes"]
        attributes = region["region_attributes"]

        x1 = shape["x"]
        y1 = shape["y"]
        x2 = x1 + shape["width"]
        y2 = y1 + shape["height"]

        annotation = {
            "id": index,
            "class_name": attributes["class"],
            "role": attributes["role"],
            "group": attributes["group"],
            "bbox": (x1, y1, x2, y2)
        }

        ground_truth.append(annotation)

    return ground_truth

# 6. Main function
def main() -> None:
    """Load and verify Ground Truth and prediction data."""

    # Load Ground Truth
    ground_truth = prepare_ground_truth(
        LABEL_PATH,
        "traffic.jpg"
    )

    print("\n========== GROUND TRUTH ==========")
    print("Total Ground Truth objects:", len(ground_truth))

    print("\nFirst Ground Truth object:")
    print(json.dumps(ground_truth[0], indent=4))

    # Load predictions at three confidence thresholds
    for threshold in CONF_THRESHOLDS:

        tag = f"{round(threshold * 100):03d}"

        prediction_path = (
            METRICS_DIR / f"predictions_conf_{tag}.json"
        )

        predictions = load_predictions(prediction_path)

        print("\n========== PREDICTIONS ==========")
        print("Confidence threshold:", threshold)
        print("Total predictions:", len(predictions))

        if predictions:

            print("\nFirst prediction:")
            print(json.dumps(predictions[0], indent=4))

            # Calculate IoU for the first pair
            iou = calculate_iou(
                ground_truth[0]["bbox"],
                predictions[0]["bbox"]
            )

            print(f"\nFirst pair IoU: {iou:.4f}")

        else:
            print("No predictions found.")

    print("\nData verification completed!")


if __name__ == "__main__":
    main()