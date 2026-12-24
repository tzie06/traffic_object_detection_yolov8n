"""Run from the repository root with python -m src.export_csv."""
import csv
import json
from pathlib import Path

from src.counting import count_predictions
from src.evaluation import load_predictions, match_predictions, prepare_ground_truth

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
OUTPUT = METRICS / "evaluation_summary.csv"
HEADER = ["Ngưỡng", "Tổng", "Đúng (TP)", "Nhầm (FP)", "Bỏ sót (FN)", "Xe", "Người đi bộ"]


def build_row(percent, ground_truth):
    path = METRICS / f"predictions_conf_{percent:03d}.json"
    # Counting uses x1/y1/x2/y2. Evaluation uses the normalized bbox field.
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    counts = count_predictions(raw)
    predictions = load_predictions(path)
    result = match_predictions(predictions, ground_truth, iou_threshold=0.50)
    tp, fp, fn = result["tp"], result["fp"], result["fn"]
    total = len(predictions)
    if total != counts["total_objects"] or tp + fp != total or tp + fn != len(ground_truth):
        raise ValueError(f"Inconsistent counts in {path.name}")
    threshold = f"{percent / 100:.2f}".replace(".", ",")
    return [threshold, total, tp, fp, fn, counts["vehicles"], counts["pedestrians"]]


def main():
    labels = ROOT / "data" / "labels" / "traffic.json"
    ground_truth = prepare_ground_truth(labels, "traffic.jpg")
    rows = [build_row(percent, ground_truth) for percent in (25, 50, 75)]
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(HEADER)
        writer.writerows(rows)
    print("Saved:", OUTPUT)
    for row in rows:
        print(*row, sep=" | ")


if __name__ == "__main__":
    main()
