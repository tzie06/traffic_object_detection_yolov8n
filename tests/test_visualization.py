"""Run from the repo root: python -m unittest discover -s tests -p test_visualization.py -v -b"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg
from src import visualization as vis


class TestVisualization(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.csv = self.root / "summary.csv"
        self.csv.write_text(
            "Ngưỡng;Tổng;Đúng (TP);Nhầm (FP);Bỏ sót (FN);Xe;Người đi bộ\n"
            "0,75;7;7;0;16;4;1\n"
            "0,25;24;16;8;7;15;1\n"
            "0,50;12;11;1;12;8;1\n",
            encoding="utf-8-sig",
        )
        self.image = self.root / "sample.png"
        pixels = np.full((100, 150, 3), (10, 20, 240), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(self.image), pixels))

    def test_csv_sorted_and_decoded(self):
        data = vis.load_evaluation_data(self.csv)
        self.assertEqual(data["confidence"].tolist(), [0.25, 0.50, 0.75])
        self.assertEqual(data["vehicles"].tolist(), [15, 8, 4])
        self.assertEqual(data["pedestrians"].tolist(), [1, 1, 1])

    def test_invalid_csv(self):
        original = self.csv.read_text(encoding="utf-8-sig")
        for old, new in [
            ("Xe", "Other"), ("0,75", "0,25"), (";24;", ";25;"),
            (";16;4;", ";15;4;"), (";15;1", ";-1;1"), (";15;1", ";;1"),
        ]:
            with self.subTest(change=(old, new)):
                self.csv.write_text(original.replace(old, new), encoding="utf-8-sig")
                with self.assertRaises(ValueError):
                    vis.load_evaluation_data(self.csv)

    def test_metrics_and_original_data(self):
        data = vis.load_evaluation_data(self.csv)
        before = data.copy()
        result = vis.add_evaluation_metrics(data)
        pd.testing.assert_frame_equal(data, before)
        np.testing.assert_allclose(
            result[["precision", "recall", "f1_score"]].to_numpy(),
            [[16/24, 16/23, 32/47], [11/12, 11/23, 22/35], [1, 7/23, 14/30]],
        )

    def test_resize_and_rgb(self):
        image = vis.load_comparison_image(self.image, target_width=75)
        self.assertEqual(image.shape, (50, 75, 3))
        self.assertEqual(image[0, 0].tolist(), [240, 20, 10])

    def test_no_upscaling(self):
        image = vis.load_comparison_image(self.image, target_width=300)
        self.assertEqual(image.shape, (100, 150, 3))

    def test_bad_width(self):
        for width in (0, -1):
            with self.assertRaises(ValueError):
                vis.load_comparison_image(self.image, target_width=width)

    def test_missing_image(self):
        with self.assertRaises(FileNotFoundError):
            vis.load_comparison_image(self.root / "missing.jpg")

    def test_corrupt_image(self):
        self.image.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            vis.load_comparison_image(self.image)

    def test_chart_files(self):
        data = vis.add_evaluation_metrics(vis.load_evaluation_data(self.csv))
        with patch.object(vis, "DPI", 60):
            for plot in (vis.plot_detection_comparison, vis.plot_metrics_comparison):
                with self.subTest(chart=plot.__name__):
                    path = self.root / "charts" / (plot.__name__ + ".png")
                    plot(data, path)
                    self.assertIsNotNone(cv2.imread(str(path)))

    def test_comparison_layout(self):
        data = vis.load_evaluation_data(self.csv)
        output = self.root / "comparison.jpg"
        paths = dict.fromkeys((0.25, 0.50, 0.75), self.image)
        # Keep a reference to the figure even after the function closes it.
        original = vis.plt.subplots
        figures = []

        def capture(*args, **kwargs):
            fig, axes = original(*args, **kwargs)
            figures.append(fig)
            return fig, axes

        with patch.multiple(vis, GROUND_TRUTH_PATH=self.image, DETECTION_PATHS=paths,
                            COMPARISON_DPI=80), patch.object(vis.plt, "subplots", capture):
            vis.plot_image_comparison(data, output)

        self.assertIsNotNone(cv2.imread(str(output)))

        fig = figures[0]

        # Create an Agg canvas for layout verification
        canvas = FigureCanvasAgg(fig)
        canvas.draw()

        # Get renderer for bounding box measurements
        renderer = canvas.get_renderer()

        self.assertEqual(len(fig.axes), 4)

        for ax, text in zip(
            fig.axes,
            ["Ground Truth", "0.25", "0.50", "0.75"],
        ):
            self.assertIn(text, ax.get_title())
            self.assertEqual(len(ax.images), 1)

        for upper, lower in zip(
            fig.axes[:2],
            fig.axes[2:],
        ):
            title_top = lower.title.get_window_extent(renderer).y1
            image_bottom = upper.get_window_extent(renderer).y0

            self.assertLess(
                title_top,
                image_bottom,
                "Lower title touches upper image",
            )


if __name__ == "__main__":
    unittest.main()
