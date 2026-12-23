import json
from pathlib import Path

import cv2


# 1. Define project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = ROOT_DIR / "data" / "images" / "traffic.jpg"
LABEL_PATH = ROOT_DIR / "data" / "labels" / "traffic.json"
OUTPUT_PATH = ROOT_DIR / "results" / "images" / "ground_truth.jpg"


# 2. Load image
image = cv2.imread(str(IMAGE_PATH)) #Đọc ảnh từ máy tính

if image is None:
    raise FileNotFoundError(f"Cannot load image: {IMAGE_PATH}")

height, width = image.shape[:2] # Lấy kích thước ảnh

print("Image loaded successfully!")
print("Image width:", width)
print("Image height:", height)


# 3. Load Ground Truth annotations
with LABEL_PATH.open("r", encoding="utf-8") as file:
    data = json.load(file)

print("\nJSON loaded successfully!")


# 4. Extract image annotations
image_data = next(
    item for item in data.values()
    if item["filename"] == IMAGE_PATH.name
)

regions = image_data["regions"]

print("Image filename:", image_data["filename"])
print("Total objects:", len(regions))


# 5. Inspect the first object
if regions:
    first_object = regions[0]

    print("\nFirst object information:")
    print(json.dumps(first_object, indent=4))

 # 6. Validate Ground Truth bounding boxes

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

print("\n--- Bounding Box Validation ---")

for index, region in enumerate(regions, start=1):

    # Extract shape and label information
    shape = region["shape_attributes"]
    attributes = region["region_attributes"]

    x = shape.get("x")
    y = shape.get("y")
    w = shape.get("width")
    h = shape.get("height")

    class_name = attributes.get("class")
    role = attributes.get("role")
    group = attributes.get("group")

    # Store validation errors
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
        box_key = (x, y, w, h, class_name)

        if box_key in seen_boxes:
            errors.append("Duplicate bounding box")

        seen_boxes.add(box_key)

    # Check class name
    if class_name not in valid_classes:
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


# 7. Display validation summary
print("\n--- Validation Summary ---")
print("Total objects:", len(regions))
print("Valid boxes:", valid_count)
print("Invalid boxes:", invalid_count)

if not regions:
    raise ValueError("No bounding boxes found.")

if invalid_count > 0:
    raise ValueError("Ground Truth validation failed.")

print("All bounding boxes are valid!")   

# Khởi tạo biến thống kê

# 8. Initialize Ground Truth statistics

vehicle_counts = {
    "bicycle": 0,
    "motorcycle": 0,
    "car": 0,
    "bus": 0,
    "truck": 0
}

pedestrian_count = 0
rider_count = 0

# Duyệt đếm từng đối tượng
# 9. Count vehicles, pedestrians and riders

for region in regions:

    attributes = region["region_attributes"]

    class_name = attributes["class"]
    role = attributes["role"]
    group = attributes["group"]

    # Count vehicles
    if group == "vehicle":
        vehicle_counts[class_name] += 1

    # Count humans
    elif group == "human":

        if role == "pedestrian":
            pedestrian_count += 1

        elif role == "rider":
            rider_count += 1

# Tính tổng số phương tiện và người đi bộ
# 10. Calculate totals

total_vehicles = sum(vehicle_counts.values())

total_humans = pedestrian_count + rider_count

total_objects = total_vehicles + total_humans

# Hiển thị thống kê
# 11. Display Ground Truth statistics

print("\n========== GROUND TRUTH STATISTICS ==========")

print("\n[Vehicle Statistics]")

for vehicle_type, count in vehicle_counts.items():
    print(f"{vehicle_type.capitalize():<15}: {count}")

print(f"{'Total vehicles':<15}: {total_vehicles}")


print("\n[Human Statistics]")

print(f"{'Pedestrians':<15}: {pedestrian_count}")
print(f"{'Riders':<15}: {rider_count}")
print(f"{'Total humans':<15}: {total_humans}")


print("\n[Overall Statistics]")

print(f"{'Vehicles':<15}: {total_vehicles}")
print(f"{'Pedestrians':<15}: {pedestrian_count}")
print(f"{'Riders':<15}: {rider_count}")
print(f"{'Total objects':<15}: {total_objects}")

print("\n=============================================")

# Kiểm tra tính nhất quán của kết quả
# 12. Verify counting consistency

if total_objects != len(regions):
    raise ValueError(
        f"Counting mismatch: expected {len(regions)}, "
        f"but counted {total_objects}."
    )

print("Ground Truth statistics verified successfully!")

# Khai báo màu sắc và thông số hiển thị
# 13. Define visualization settings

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

# Lấy tọa độ và xác định màu sắc
# 14. Prepare bounding boxes and labels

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

# Vẽ bounding box và nhãn
# 15. Draw bounding boxes

for x1, y1, x2, y2, color, label in drawing_data:

    cv2.rectangle(
        annotated_image,
        (x1, y1),
        (x2 - 1, y2 - 1),
        color,
        BOX_THICKNESS
    )

    # Vẽ nền và hiển thị tên đối tượng
    # 16. Draw object labels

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

    # Keep the label inside the image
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

print("\nBounding boxes and labels drawn successfully!")
print("Total boxes drawn:", len(drawing_data))

# 17. Preview annotated image

# 17. Save Ground Truth image

# Create output directory if it does not exist
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Save annotated image
success = cv2.imwrite(
    str(OUTPUT_PATH),
    annotated_image,
    [cv2.IMWRITE_JPEG_QUALITY, 95]
)

# Check whether the image was saved successfully
if not success:
    raise IOError(f"Failed to save image: {OUTPUT_PATH}")

print("\nGround Truth image saved successfully!")
print("Output path:", OUTPUT_PATH)
print("Output resolution:", annotated_image.shape)

preview_width = 1200
preview_height = int(height * preview_width / width)

preview_image = cv2.resize(
    annotated_image,
    (preview_width, preview_height),
    interpolation=cv2.INTER_AREA
)

cv2.imshow("Ground Truth - Traffic Object Detection", preview_image)

cv2.waitKey(0)
cv2.destroyAllWindows()