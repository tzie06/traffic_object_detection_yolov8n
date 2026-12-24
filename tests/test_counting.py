"""Unit tests for the raw YOLO prediction counting rules."""
import unittest

from src.counting import count_predictions, is_rider


def box(name, x1=10, y1=40, x2=50, y2=90):
    return dict(class_name=name, x1=x1, y1=y1, x2=x2, y2=y2)


class TestCounting(unittest.TestCase):
    def setUp(self):
        self.person = box("person", 20, 5, 40, 70)
        self.bike = box("motorcycle")

    def test_empty(self):
        counts = count_predictions([])
        for key in ("vehicles", "people", "pedestrians", "riders", "total_objects"):
            self.assertEqual(counts[key], 0)

    def test_all_vehicle_classes(self):
        names = ["bicycle", "motorcycle", "car", "bus", "truck"]
        counts = count_predictions([box(name) for name in names])
        self.assertEqual(counts["vehicles"], 5)
        self.assertEqual(counts["people"], 0)

    def test_person_alone(self):
        self.assertEqual(count_predictions([self.person])["pedestrians"], 1)

    def test_two_wheelers(self):
        for name in ("bicycle", "motorcycle"):
            with self.subTest(name=name):
                self.assertTrue(is_rider(self.person, [box(name)]))

    def test_other_vehicles_do_not_imply_rider(self):
        vehicles = [box(name) for name in ("car", "bus", "truck")]
        self.assertFalse(is_rider(self.person, vehicles))

    def test_center_outside(self):
        person = box("person", 45, 5, 65, 70)
        self.assertFalse(is_rider(person, [self.bike]))

    def test_feet_outside(self):
        for bottom in (39, 91):
            with self.subTest(bottom=bottom):
                person = box("person", 20, 5, 40, bottom)
                self.assertFalse(is_rider(person, [self.bike]))

    def test_top_must_be_above_vehicle(self):
        person = box("person", 20, 40, 40, 70)
        self.assertFalse(is_rider(person, [self.bike]))

    def test_inclusive_boundary(self):
        person = box("person", 0, 5, 20, 90)
        self.assertTrue(is_rider(person, [self.bike]))

    def test_mixed_scene_counts_each_person_once(self):
        walker = box("person", 100, 5, 120, 95)
        counts = count_predictions([self.person, self.bike, walker, box("bicycle")])
        self.assertEqual(counts["vehicles"], 2)
        self.assertEqual(counts["people"], 2)
        self.assertEqual(counts["riders"], 1)
        self.assertEqual(counts["pedestrians"], 1)
        self.assertEqual(counts["total_objects"], 4)

    def test_unknown_class(self):
        with self.assertRaises(ValueError):
            count_predictions([box("dog")])


if __name__ == "__main__":
    unittest.main()
