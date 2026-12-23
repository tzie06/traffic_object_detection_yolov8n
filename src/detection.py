import json
from pathlib import Path

import cv2
from ultralytics import YOLO


# 1. Define project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = ROOT_DIR / "data" / "images" / "traffic.jpg"

OUTPUT_PATH = (
    ROOT_DIR / "results" / "images" / "detection_conf_025.jpg"
)

PREDICTION_PATH = (
    ROOT_DIR / "results" / "metrics" / "predictions_conf_025.json"
)

# 2. Define model configuration
MODEL_NAME = "yolov8n.pt"

CONF_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.70
IMAGE_SIZE = 640
DEVICE = "cpu"

TARGET_CLASSES = [0, 1, 2, 3, 5, 7]

# 3. Load YOLOv8n model
def load_model(model_name: str) -> YOLO:
    """Load a pretrained YOLOv8n model."""

    print("\nLoading YOLOv8n model...")

    model = YOLO(model_name)

    print("Model loaded successfully!")

    return model

# 4. Run object detection
def run_detection(model: YOLO, image, confidence: float):
    """Run YOLOv8n detection with fixed inference settings."""

    # Validate confidence threshold
    if not 0 <= confidence <= 1:
        raise ValueError(
            "Confidence threshold must be between 0 and 1."
        )

    # Validate input image
    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    print("\nRunning YOLOv8n detection...")
    print("Confidence threshold:", confidence)

    # Perform inference
    results = model.predict(
        source=image,
        conf=confidence,
        iou=NMS_IOU_THRESHOLD,
        imgsz=IMAGE_SIZE,
        device=DEVICE,
        classes=TARGET_CLASSES,
        agnostic_nms=False,
        save=False,
        verbose=False
    )

    if not results:
        raise RuntimeError("No inference result returned.")

    print("Detection completed successfully!")

    return results[0]

# Extract prediction information
def extract_predictions(result) -> list:
    """Extract bounding boxes, class names and confidence scores."""

    predictions = []

    for box in result.boxes:

        # Extract class information
        class_id = int(box.cls.item())
        class_name = result.names[class_id]

        # Extract confidence score
        confidence = float(box.conf.item())

        # Extract bounding box coordinates
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # Create prediction dictionary
        prediction = {
            "class_id": class_id,
            "class_name": class_name,
            "confidence": confidence,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2
        }

        predictions.append(prediction)

    return predictions

# Save predictions to JSON
def save_predictions(predictions: list, output_path: Path) -> None:
    """Save prediction results to a JSON file."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            predictions,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nPredictions saved successfully!")
    print("Output path:", output_path)
    print("Total predictions saved:", len(predictions))

def draw_predictions(image, predictions: list):
    """Draw predicted bounding boxes and confidence scores."""

    HUMAN_COLOR = (0, 255, 0)
    VEHICLE_COLOR = (0, 255, 255)
    TEXT_COLOR = (0, 0, 0)

    BOX_THICKNESS = 10
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 1.8
    TEXT_THICKNESS = 5
    PADDING = 10

    annotated_image = image.copy()

    height, width = image.shape[:2]

    drawing_data = []

    # Prepare prediction data
    for prediction in predictions:

        x1 = round(prediction["x1"])
        y1 = round(prediction["y1"])
        x2 = round(prediction["x2"])
        y2 = round(prediction["y2"])

        class_name = prediction["class_name"]
        confidence = prediction["confidence"]

        # Select bounding box color
        if class_name == "person":
            color = HUMAN_COLOR
        else:
            color = VEHICLE_COLOR

        # Create label with confidence score
        label = f"{class_name.capitalize()} {confidence:.2f}"

        drawing_data.append(
            (x1, y1, x2, y2, color, label)
        )

    # Draw bounding boxes
    for x1, y1, x2, y2, color, label in drawing_data:

        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2 - 1, y2 - 1),
            color,
            BOX_THICKNESS
        )

    # Draw labels
    for x1, y1, x2, y2, color, label in drawing_data:

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            FONT,
            FONT_SCALE,
            TEXT_THICKNESS
        )

        label_width = text_width + 2 * PADDING
        label_height = text_height + baseline + 2 * PADDING

        label_x = max(0, min(x1, width - label_width))

        if y1 >= label_height:
            label_y = y1 - label_height
        else:
            label_y = y1

        label_y = max(0, min(label_y, height - label_height))

        # Draw label background
        cv2.rectangle(
            annotated_image,
            (label_x, label_y),
            (label_x + label_width - 1,
             label_y + label_height - 1),
            color,
            -1
        )

        # Draw label text
        cv2.putText(
            annotated_image,
            label,
            (label_x + PADDING,
             label_y + PADDING + text_height),
            FONT,
            FONT_SCALE,
            TEXT_COLOR,
            TEXT_THICKNESS,
            cv2.LINE_AA
        )

    return annotated_image

# 5. Main function
def main() -> None:
    """Check input image and pretrained YOLOv8n model."""

    # Load original image
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(
            f"Cannot load image: {IMAGE_PATH}"
        )

    print("Image loaded successfully!")
    print("Image shape:", image.shape)

    # Load pretrained model
    model = load_model(MODEL_NAME)

    # Display model information
    print("\n========== MODEL INFORMATION ==========")

    print("Model:", MODEL_NAME)
    print("Device configuration:", DEVICE)
    print("Image size:", IMAGE_SIZE)
    print("Confidence threshold:", CONF_THRESHOLD)
    print("NMS IoU threshold:", NMS_IOU_THRESHOLD)
    print("Total model classes:", len(model.names))

    # Display selected classes
    print("\nSelected classes:")

    for class_id in TARGET_CLASSES:
        print(f"{class_id}: {model.names[class_id]}")

    print("\n=======================================")

    # Run object detection
    result = run_detection(
        model,
        image,
        CONF_THRESHOLD
    )

    # Display detection summary
    print("\n========== DETECTION RESULTS ==========")

    print("Confidence threshold:", CONF_THRESHOLD)
    print("Total detections:", len(result.boxes))

    print("\nDetected objects:")

    # Display predicted classes and confidence scores
    for index, box in enumerate(result.boxes, start=1):

        class_id = int(box.cls.item())
        class_name = result.names[class_id]
        confidence = float(box.conf.item())

        print(
            f"Object {index:02d} | "
            f"Class: {class_name:<12} | "
            f"Confidence: {confidence:.4f}"
        )

    print("\n=======================================")

    # Extract predictions
    predictions = extract_predictions(result)

    # Verify prediction count
    if len(predictions) != len(result.boxes):
        raise ValueError("Prediction count mismatch.")

    # Inspect first prediction
    if predictions:
        print("\nFirst prediction information:")
        print(json.dumps(predictions[0], indent=4))

    # Save prediction results
    save_predictions(predictions, PREDICTION_PATH)

    # Draw YOLOv8n predictions
    annotated_image = draw_predictions(image, predictions)

    # Create output directory
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save detection image
    success = cv2.imwrite(
        str(OUTPUT_PATH),
        annotated_image,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    if not success:
        raise IOError(f"Failed to save image: {OUTPUT_PATH}")

    print("\nDetection image saved successfully!")
    print("Output path:", OUTPUT_PATH)

    # Preview detection image
    preview_width = 1200

    height, width = annotated_image.shape[:2]
    preview_height = int(height * preview_width / width)

    resized_image = cv2.resize(
        annotated_image,
        (preview_width, preview_height),
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow(
        "YOLOv8n Detection - Confidence 0.25",
        resized_image
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()