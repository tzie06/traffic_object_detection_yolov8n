import json
from pathlib import Path


# 1. Define project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

METRICS_DIR = ROOT_DIR / "results" / "metrics"


# 2. Define confidence thresholds
CONF_THRESHOLDS = (0.25, 0.50, 0.75)


# 3. Define target vehicle classes
VEHICLE_CLASSES = {
    "bicycle",
    "motorcycle",
    "car",
    "bus",
    "truck"
}

RIDEABLE_CLASSES = {
    "bicycle",
    "motorcycle"
}

# 4. Determine whether a person is riding a vehicle
def is_rider(person: dict, vehicles: list) -> bool:
    """Classify a person using bounding box geometry."""

    # Calculate bottom-center point of the person
    center_x = (person["x1"] + person["x2"]) / 2
    bottom_y = person["y2"]

    # Check motorcycles and bicycles
    for vehicle in vehicles:

        if vehicle["class_name"] not in RIDEABLE_CLASSES:
            continue

        # Check horizontal position
        inside_x = (
            vehicle["x1"] <= center_x <= vehicle["x2"]
        )

        # Check vertical position
        inside_y = (
            vehicle["y1"] <= bottom_y <= vehicle["y2"]
        )

        # Check relative position
        person_above_vehicle = (
            person["y1"] < vehicle["y1"]
        )

        # Determine rider status
        if inside_x and inside_y and person_above_vehicle:
            return True

    return False

# 5. Count vehicles, pedestrians and riders
def count_predictions(predictions: list) -> dict:
    """Count vehicles and classify detected people."""

    # Filter vehicles
    vehicles = [
        prediction for prediction in predictions
        if prediction["class_name"] in VEHICLE_CLASSES
    ]

    # Filter people
    people = [
        prediction for prediction in predictions
        if prediction["class_name"] == "person"
    ]

    pedestrian_count = 0
    rider_count = 0

    # Classify each detected person
    for person in people:

        if is_rider(person, vehicles):
            rider_count += 1

        else:
            pedestrian_count += 1

    # Verify counting consistency
    total_objects = (
        len(vehicles) + pedestrian_count + rider_count
    )

    if total_objects != len(predictions):
        raise ValueError("Prediction counting mismatch.")

    # Return counting results
    return {
        "vehicles": len(vehicles),
        "people": len(people),
        "pedestrians": pedestrian_count,
        "riders": rider_count,
        "total_objects": total_objects
    }

# 6. Main function
def main() -> None:
    """Count detected objects at three confidence thresholds."""

    print("\n========== COUNTING RESULTS ==========")

    print(
        f"{'Conf':<10}"
        f"{'Vehicles':<12}"
        f"{'People':<10}"
        f"{'Riders':<10}"
        f"{'Pedestrians':<15}"
        f"{'Total':<10}"
    )

    for threshold in CONF_THRESHOLDS:

        tag = f"{round(threshold * 100):03d}"

        prediction_path = (
            METRICS_DIR / f"predictions_conf_{tag}.json"
        )

        # Check input file
        if not prediction_path.is_file():
            raise FileNotFoundError(
                f"Prediction file not found: {prediction_path}"
            )

        # Load predictions
        with prediction_path.open("r", encoding="utf-8") as file:
            predictions = json.load(file)

        # Count objects
        counts = count_predictions(predictions)

        # Display counting results
        print(
            f"{threshold:<10.2f}"
            f"{counts['vehicles']:<12}"
            f"{counts['people']:<10}"
            f"{counts['riders']:<10}"
            f"{counts['pedestrians']:<15}"
            f"{counts['total_objects']:<10}"
        )

    print("\nCounting completed successfully!")


if __name__ == "__main__":
    main()