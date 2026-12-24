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

# 6. Match predictions with Ground Truth
def match_predictions(
    predictions,
    ground_truth,
    iou_threshold=IOU_THRESHOLD
):
    """Greedy one-to-one matching by descending confidence."""

    # Validate IoU threshold
    if not 0 < iou_threshold <= 1:
        raise ValueError("Invalid IoU threshold")

    # Store matched Ground Truth IDs
    used = set()

    # Store detailed matching results
    details = []

    # Sort predictions by descending confidence
    for pred in sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True
    ):

        best_id = None
        best_iou = 0.0

        # Find the best matching Ground Truth
        for gt in ground_truth:

            # Skip matched objects and different classes
            if (
                gt["id"] in used
                or gt["class_name"] != pred["class_name"]
            ):
                continue

            # Calculate IoU
            score = calculate_iou(
                pred["bbox"],
                gt["bbox"]
            )

            # Select the highest IoU
            if score > best_iou:
                best_iou = score
                best_id = gt["id"]

        # Determine matching status
        matched = (
            best_id is not None
            and best_iou >= iou_threshold
        )

        if matched:
            used.add(best_id)

        # Store matching information
        details.append({
            "prediction_id": pred["id"],
            "class_name": pred["class_name"],
            "confidence": pred["confidence"],
            "matched_gt_id": best_id if matched else None,
            "best_iou": best_iou,
            "status": "TP" if matched else "FP"
        })

    # Find unmatched Ground Truth objects
    missed = [
        gt for gt in ground_truth
        if gt["id"] not in used
    ]

    # Return evaluation results
    return {
        "tp": len(used),
        "fp": len(predictions) - len(used),
        "fn": len(missed),
        "total_predictions": len(predictions),
        "total_ground_truth": len(ground_truth),
        "matching_results": details,
        "unmatched_gt": missed
    }

# 7. Calculate evaluation metrics
def calculate_metrics(tp: int, fp: int, fn: int) -> dict:
    """Calculate Precision, Recall and F1-score."""

    # Validate input values
    if tp < 0 or fp < 0 or fn < 0:
        raise ValueError("TP, FP and FN must be non-negative.")

    # Calculate Precision
    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = 0.0

    # Calculate Recall
    if tp + fn > 0:
        recall = tp / (tp + fn)
    else:
        recall = 0.0

    # Calculate F1-score
    if 2 * tp + fp + fn > 0:
        f1_score = (2 * tp) / (2 * tp + fp + fn)
    else:
        f1_score = 0.0

    # Return evaluation metrics
    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score
    }

# 8. Main function
def main() -> None:
    """Evaluate YOLOv8n predictions at three confidence thresholds."""

    # Load Ground Truth
    ground_truth = prepare_ground_truth(
        LABEL_PATH,
        "traffic.jpg"
    )

    print("\n========== GROUND TRUTH ==========")
    print("Total Ground Truth objects:", len(ground_truth))
    print("Evaluation IoU threshold:", IOU_THRESHOLD)

    # Store evaluation results
    evaluation_results = []

    # Evaluate each confidence threshold
    for threshold in CONF_THRESHOLDS:

        tag = f"{round(threshold * 100):03d}"

        prediction_path = (
            METRICS_DIR / f"predictions_conf_{tag}.json"
        )

        # Load predictions
        predictions = load_predictions(prediction_path)

        # Perform greedy matching
        result = match_predictions(
            predictions,
            ground_truth,
            IOU_THRESHOLD
        )

        # Calculate evaluation metrics
        metrics = calculate_metrics(
            result["tp"],
            result["fp"],
            result["fn"]
        )

        # Get unmatched Ground Truth IDs
        unmatched_ids = [
            gt["id"] for gt in result["unmatched_gt"]
        ]

        # Store evaluation results
        evaluation_results.append({
            "confidence": threshold,
            "total": len(predictions),
            "tp": result["tp"],
            "fp": result["fp"],
            "fn": result["fn"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "unmatched_ids": unmatched_ids
        })

    # Display evaluation summary
    print("\n================ EVALUATION SUMMARY ================")

    print(
        f"{'Conf':<8}"
        f"{'Total':<8}"
        f"{'TP':<6}"
        f"{'FP':<6}"
        f"{'FN':<6}"
        f"{'Precision':<13}"
        f"{'Recall':<12}"
        f"{'F1-score':<12}"
    )

    for row in evaluation_results:

        print(
            f"{row['confidence']:<8.2f}"
            f"{row['total']:<8}"
            f"{row['tp']:<6}"
            f"{row['fp']:<6}"
            f"{row['fn']:<6}"
            f"{row['precision']:<13.2%}"
            f"{row['recall']:<12.2%}"
            f"{row['f1_score']:<12.2%}"
        )

    # Display missed Ground Truth IDs
    print("\n========== MISSED GROUND TRUTH ==========")

    for row in evaluation_results:

        print(
            f"Confidence {row['confidence']:.2f}: "
            f"{row['unmatched_ids']}"
        )

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()