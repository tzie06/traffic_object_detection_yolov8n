import json
from pathlib import Path

import cv2


# 1. Define project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = ROOT_DIR / "data" / "images" / "traffic.jpg"
LABEL_PATH = ROOT_DIR / "data" / "labels" / "traffic.json"
OUTPUT_PATH = ROOT_DIR / "results" / "images" / "ground_truth.jpg"


# 2. Load image
# Load input image
def load_image(image_path: Path):
    """Load an image from the specified file path."""

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot decode image: {image_path}")

    return image

def load_annotations(label_path: Path, image_name: str) -> list:
    """Load VIA annotations for the specified image."""

    if not label_path.is_file():
        raise FileNotFoundError(
            f"Annotation file not found: {label_path}"
        )

    with label_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Invalid VIA annotation format.")

    image_data = next(
        (
            item for item in data.values()
            if isinstance(item, dict)
            and item.get("filename") == image_name
        ),
        None
    )

    if image_data is None:
        raise ValueError(
            f"No annotations found for image: {image_name}"
        )

    regions = image_data.get("regions")

    if not isinstance(regions, list):
        raise ValueError("Invalid regions format.")

    if not regions:
        raise ValueError("No bounding boxes found.")

    return regions

def validate_boxes(regions: list, width: int, height: int) -> None:
    """Validate bounding box coordinates and object attributes."""

    valid_classes = {
        "person",
        "bicycle",
        "motorcycle",
        "car",
        "bus",
        "truck"
    }

    valid_count = 0
    invalid_count = 0
    seen_boxes = set()

    if not regions:
        raise ValueError("No bounding boxes found.")

    print("\n--- Bounding Box Validation ---")

    for index, region in enumerate(regions, start=1):

        shape = region.get("shape_attributes", {})
        attributes = region.get("region_attributes", {})

        x = shape.get("x")
        y = shape.get("y")
        w = shape.get("width")
        h = shape.get("height")

        class_name = attributes.get("class")
        role = attributes.get("role")
        group = attributes.get("group")

        errors = []

        # Check bounding box shape
        if shape.get("name") != "rect":
            errors.append("Invalid shape")

        # Check coordinate data types
        if not all(type(value) is int for value in (x, y, w, h)):
            errors.append("Missing or invalid coordinates")

        else:
            # Check coordinates
            if x < 0 or y < 0:
                errors.append("Negative coordinates")

            if w <= 0 or h <= 0:
                errors.append("Invalid width or height")

            if x + w > width or y + h > height:
                errors.append("Bounding box outside image")

            # Check duplicate bounding boxes
            if isinstance(class_name, str):
                box_key = (x, y, w, h, class_name)

                if box_key in seen_boxes:
                    errors.append("Duplicate bounding box")

                seen_boxes.add(box_key)

        # Check class name
        if not isinstance(class_name, str) or class_name not in valid_classes:
            errors.append("Invalid class")

        # Check human attributes
        elif class_name == "person":
            if group != "human":
                errors.append("Invalid human group")

            if role not in ("pedestrian", "rider"):
                errors.append("Invalid human role")

        # Check vehicle attributes
        else:
            if group != "vehicle":
                errors.append("Invalid vehicle group")

            if role != "none":
                errors.append("Invalid vehicle role")

        # Display validation results
        if errors:
            invalid_count += 1
            print(f"Box {index}: INVALID - {', '.join(errors)}")

        else:
            valid_count += 1
            print(f"Box {index}: VALID - {class_name}")

    # Display validation summary
    print("\n--- Validation Summary ---")
    print("Total objects:", len(regions))
    print("Valid boxes:", valid_count)
    print("Invalid boxes:", invalid_count)

    if invalid_count > 0:
        raise ValueError("Ground Truth validation failed.")

    print("All bounding boxes are valid!")

def count_objects(regions: list) -> dict:
    """Count vehicles, pedestrians and riders from validated annotations."""

    # Initialize vehicle counters
    vehicle_counts = {
        "bicycle": 0,
        "motorcycle": 0,
        "car": 0,
        "bus": 0,
        "truck": 0
    }

    pedestrian_count = 0
    rider_count = 0

    # Count objects
    for region in regions:

        attributes = region["region_attributes"]

        class_name = attributes["class"]
        role = attributes["role"]
        group = attributes["group"]

        if group == "vehicle":
            vehicle_counts[class_name] += 1

        elif group == "human":

            if role == "pedestrian":
                pedestrian_count += 1

            elif role == "rider":
                rider_count += 1

    # Calculate totals
    total_vehicles = sum(vehicle_counts.values())
    total_humans = pedestrian_count + rider_count
    total_objects = total_vehicles + total_humans

    # Verify counting consistency
    if total_objects != len(regions):
        raise ValueError(
            f"Counting mismatch: expected {len(regions)}, "
            f"but counted {total_objects}."
        )

    # Return statistics
    return {
        "vehicle_counts": vehicle_counts,
        "pedestrians": pedestrian_count,
        "riders": rider_count,
        "total_vehicles": total_vehicles,
        "total_humans": total_humans,
        "total_objects": total_objects
    }
def draw_ground_truth(image, regions: list):
    """Draw color-coded bounding boxes and labels on an image."""

    # Define visualization settings
    HUMAN_COLOR = (0, 255, 0)
    VEHICLE_COLOR = (0, 255, 255)
    TEXT_COLOR = (0, 0, 0)

    BOX_THICKNESS = 10
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 1.8
    TEXT_THICKNESS = 5
    PADDING = 10

    # Create a copy of the original image
    annotated_image = image.copy()

    # Get image dimensions
    height, width = image.shape[:2]

    # Prepare bounding boxes and labels
    drawing_data = []

    for region in regions:

        shape = region["shape_attributes"]
        attributes = region["region_attributes"]

        # Extract bounding box coordinates
        x1 = shape["x"]
        y1 = shape["y"]
        x2 = x1 + shape["width"]
        y2 = y1 + shape["height"]

        # Extract object attributes
        class_name = attributes["class"]
        role = attributes["role"]
        group = attributes["group"]

        # Select color and label
        if group == "human":
            color = HUMAN_COLOR
            label = role.capitalize()

        else:
            color = VEHICLE_COLOR
            label = class_name.capitalize()

        drawing_data.append((x1, y1, x2, y2, color, label))

    # Draw bounding boxes
    for x1, y1, x2, y2, color, label in drawing_data:

        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2 - 1, y2 - 1),
            color,
            BOX_THICKNESS
        )

    # Draw object labels
    for x1, y1, x2, y2, color, label in drawing_data:

        # Calculate text size
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            FONT,
            FONT_SCALE,
            TEXT_THICKNESS
        )

        # Calculate label background size
        label_width = text_width + 2 * PADDING
        label_height = text_height + baseline + 2 * PADDING

        # Keep label inside the image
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
            (label_x + label_width - 1, label_y + label_height - 1),
            color,
            -1
        )

        # Draw label text
        cv2.putText(
            annotated_image,
            label,
            (label_x + PADDING, label_y + PADDING + text_height),
            FONT,
            FONT_SCALE,
            TEXT_COLOR,
            TEXT_THICKNESS,
            cv2.LINE_AA
        )

    return annotated_image

def save_image(image, output_path: Path) -> None:
    """Save an annotated image to the specified output path."""

    # Create output directory if it does not exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save image with high JPEG quality
    success = cv2.imwrite(
        str(output_path),
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    # Verify that the image was saved
    if not success:
        raise IOError(f"Failed to save image: {output_path}")

    print("\nImage saved successfully!")
    print("Output path:", output_path)
    print("Output resolution:", image.shape)


def preview_image(image, preview_width: int = 1200) -> None:
    """Display a resized image while preserving its aspect ratio."""

    # Validate preview width
    if preview_width <= 0:
        raise ValueError("Preview width must be positive.")

    # Get original image dimensions
    height, width = image.shape[:2]

    # Calculate preview height
    preview_height = max(1, int(height * preview_width / width))

    # Resize image for preview
    resized_image = cv2.resize(
        image,
        (preview_width, preview_height),
        interpolation=cv2.INTER_AREA
    )

    # Display image
    cv2.imshow(
        "Ground Truth - Traffic Object Detection",
        resized_image
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()

 # Load image
def main() -> None:
    """Run the Ground Truth validation and visualization pipeline."""

    # 1. Load input image
    image = load_image(IMAGE_PATH)

    height, width = image.shape[:2]

    print("Image loaded successfully!")
    print("Image width:", width)
    print("Image height:", height)

    # 2. Load Ground Truth annotations
    regions = load_annotations(LABEL_PATH, IMAGE_PATH.name)

    print("\nJSON loaded successfully!")
    print("Image filename:", IMAGE_PATH.name)
    print("Total objects:", len(regions))

    # 3. Validate bounding boxes
    validate_boxes(regions, width, height)

    # 4. Count objects
    statistics = count_objects(regions)

    # 5. Display Ground Truth statistics
    print("\n========== GROUND TRUTH STATISTICS ==========")

    print("\n[Vehicle Statistics]")

    for vehicle_type, count in statistics["vehicle_counts"].items():
        print(f"{vehicle_type.capitalize():<15}: {count}")

    print(f"{'Total vehicles':<15}: {statistics['total_vehicles']}")

    print("\n[Human Statistics]")

    print(f"{'Pedestrians':<15}: {statistics['pedestrians']}")
    print(f"{'Riders':<15}: {statistics['riders']}")
    print(f"{'Total humans':<15}: {statistics['total_humans']}")

    print("\n[Overall Statistics]")

    print(f"{'Vehicles':<15}: {statistics['total_vehicles']}")
    print(f"{'Pedestrians':<15}: {statistics['pedestrians']}")
    print(f"{'Riders':<15}: {statistics['riders']}")
    print(f"{'Total objects':<15}: {statistics['total_objects']}")

    print("\n=============================================")
    print("Ground Truth statistics verified successfully!")

    # 6. Draw Ground Truth bounding boxes
    annotated_image = draw_ground_truth(image, regions)

    print("\nBounding boxes and labels drawn successfully!")
    print("Total boxes drawn:", len(regions))

    # 7. Save Ground Truth image
    save_image(annotated_image, OUTPUT_PATH)

    # 8. Preview Ground Truth image
    preview_image(annotated_image)


if __name__ == "__main__":
    main()