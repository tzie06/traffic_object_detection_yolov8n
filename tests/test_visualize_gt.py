import unittest

from src.visualize_gt import validate_boxes, count_objects


class TestGroundTruth(unittest.TestCase):
    """Unit tests for Ground Truth validation and object counting."""

    def setUp(self):
        """Create sample annotation data before each test."""

        self.box = {
            "shape_attributes": {
                "name": "rect",
                "x": 10,
                "y": 20,
                "width": 30,
                "height": 40
            },
            "region_attributes": {
                "class": "car",
                "group": "vehicle",
                "role": "none"
            }
        }

    # TC01: Valid bounding box
    def test_valid_box(self):
        """Check whether a valid bounding box is accepted."""

        validate_boxes([self.box], 100, 100)

    # TC02: Bounding box exactly at image boundary
    def test_exact_boundary(self):
        """Check whether a box touching the image boundary is valid."""

        self.box["shape_attributes"]["x"] = 70

        validate_boxes([self.box], 100, 100)

    # TC03: Invalid bounding box coordinates
    def test_invalid_coordinates(self):
        """Check negative coordinates, zero width and out-of-bounds boxes."""

        test_cases = [
            ("x", -1),
            ("width", 0),
            ("x", 71)
        ]

        for field, value in test_cases:

            with self.subTest(field=field, value=value):

                shape = self.box["shape_attributes"].copy()
                shape[field] = value

                box = {
                    **self.box,
                    "shape_attributes": shape
                }

                with self.assertRaises(ValueError):
                    validate_boxes([box], 100, 100)

    # TC04: Duplicate bounding boxes
    def test_duplicate(self):
        """Check whether duplicate bounding boxes are rejected."""

        with self.assertRaises(ValueError):
            validate_boxes([self.box, self.box], 100, 100)

    # TC05: Empty annotation list
    def test_empty(self):
        """Check whether an empty annotation list is rejected."""

        with self.assertRaises(ValueError):
            validate_boxes([], 100, 100)

    # TC06: Invalid vehicle role
    def test_invalid_role(self):
        """Check whether an invalid vehicle role is rejected."""

        self.box["region_attributes"]["role"] = "rider"

        with self.assertRaises(ValueError):
            validate_boxes([self.box], 100, 100)

    # TC07: Count vehicles, pedestrians and riders
    def test_count_objects(self):
        """Check whether object statistics are calculated correctly."""

        # Create a sample pedestrian
        pedestrian = {
            "region_attributes": {
                "class": "person",
                "group": "human",
                "role": "pedestrian"
            }
        }

        # Create a sample rider
        rider = {
            "region_attributes": {
                "class": "person",
                "group": "human",
                "role": "rider"
            }
        }

        # Prepare sample annotations
        regions = [self.box, pedestrian, rider]

        # Calculate object statistics
        stats = count_objects(regions)

        # Verify counting results
        self.assertEqual(stats["vehicle_counts"]["car"], 1)
        self.assertEqual(stats["total_vehicles"], 1)
        self.assertEqual(stats["pedestrians"], 1)
        self.assertEqual(stats["riders"], 1)
        self.assertEqual(stats["total_humans"], 2)
        self.assertEqual(stats["total_objects"], 3)


if __name__ == "__main__":
    unittest.main()