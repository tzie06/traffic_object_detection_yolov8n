"""Traffic demo. Run python demo.py or python demo.py --refresh."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "results/images"
CHARTS = ROOT / "results/charts"
CSV = ROOT / "results/metrics/evaluation_summary.csv"
WINDOW = "YOLOv8n | Cao Le Tuong Vy"
W, H = 1600, 900


def refresh():
    """Regenerate YOLO results. Keep the manually annotated reference image."""
    for module in ("detection", "evaluation", "counting", "export_csv", "visualization"):
        print(f"Running src.{module} ...", flush=True)
        subprocess.run([sys.executable, "-m", f"src.{module}"], cwd=ROOT, check=True)


def load_rows():
    with CSV.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=";")
        header = next(reader, [])
        if header != ["Ngưỡng", "Tổng", "Đúng (TP)", "Nhầm (FP)", "Bỏ sót (FN)", "Xe", "Người đi bộ"]:
            raise ValueError("Unexpected CSV header. Run python -m src.export_csv")
        rows = {}
        for conf, *values in reader:
            key = float(conf.replace(",", "."))
            total, tp, fp, fn, vehicles, walkers = map(int, values)
            if (key in rows or tp + fp != total or tp + fn != 23
                    or min(total, tp, fp, fn, vehicles, walkers) < 0
                    or vehicles + walkers > total):
                raise ValueError(f"Invalid row for confidence {conf}")
            rows[key] = (total, tp, fp, fn, vehicles, walkers)
    if sorted(rows) != [0.25, 0.50, 0.75]:
        raise ValueError("Expected confidence thresholds 0.25, 0.50 and 0.75")
    return dict(sorted(rows.items()))


def make_slides(rows):
    slides = [
        ("Traffic object detection | YOLOv8n", "Cao Le Tuong Vy   /   COCO pretrained   /   CPU   /   imgsz 640   /   NMS IoU 0.70",
         ROOT / "data/images/traffic.jpg"),
        ("Ground truth | 23 objects", "12 vehicles   /   1 pedestrian   /   10 riders   /   Manually annotated in VIA",
         IMAGES / "ground_truth.jpg"),
    ]
    scores = {}
    for conf, (total, tp, fp, fn, vehicles, walkers) in rows.items():
        scores[conf] = 2 * tp / (2 * tp + fp + fn)
        slides.append((
            f"Confidence {conf:.2f} | {total} detections",
            f"TP {tp}    FP {fp}    FN {fn}     /     Vehicles {vehicles}    Estimated pedestrians {walkers}",
            IMAGES / f"detection_conf_{round(conf * 100):03d}.jpg",
        ))
    best = max(scores, key=scores.get)
    slides.extend([
        ("Ground truth and predictions", "Same input and model   /   Only the confidence threshold changes",
         CHARTS / "image_comparison.jpg"),
        ("Correct, incorrect and missed detections", "One-to-one matching   /   Same class   /   Evaluation IoU >= 0.50",
         CHARTS / "detection_comparison.png"),
        ("Precision, recall and F1-score", f"Highest F1 on this image: {scores[best]:.2%} at confidence {best:.2f}",
         CHARTS / "metrics_comparison.png"),
    ])
    return slides


def label(frame, text, x, y, size, color, thickness=2):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, thickness, cv2.LINE_AA)


def render(slide, index, count):
    title, caption, path = slide
    if not path.is_file():
        raise FileNotFoundError(path)
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    h, w = image.shape[:2]
    scale = min((W - 40) / w, 730 / h)
    width, height = round(w * scale), round(h * scale)
    x, y = (W - width) // 2, 106 + (730 - height) // 2
    frame = np.full((H, W, 3), (41, 26, 15), dtype=np.uint8)
    frame[y:y+height, x:x+width] = cv2.resize(
        image, (width, height), interpolation=cv2.INTER_AREA)
    label(frame, title, 36, 48, 1.1, (255, 255, 255))
    label(frame, caption, 36, 87, 0.73, (202, 228, 242))
    label(frame, f"{index+1:02d} / {count:02d}", 1430, 48, 0.85, (161, 224, 62))
    return frame


def play(frames, seconds, fullscreen):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        if fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(WINDOW, 1152, 648)
        i, paused, elapsed = 0, False, 0.0
        last = time.monotonic()
        while True:
            frame = frames[i].copy()
            if not fullscreen:
                state = "PAUSED" if paused else "AUTO"
                label(frame, state + "    |    SPACE pause / resume     A back     D next     R restart     ESC exit",
                      36, 878, 0.65, (209, 201, 187), 1)
            end = int(W * (i + min(1, elapsed / seconds)) / len(frames))
            frame[-6:, :end] = (161, 224, 62)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(40) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            now = time.monotonic()
            if not paused:
                elapsed += now - last
            last = now
            if key == 32:
                paused = not paused
            elif key in (ord("r"), ord("R")):
                i, elapsed, paused = 0, 0.0, False
            elif key in (ord("a"), ord("A")):
                i, elapsed = max(0, i - 1), 0.0
            elif key in (ord("d"), ord("D")) or (not paused and elapsed >= seconds):
                if i == len(frames) - 1:
                    break
                i, elapsed = i + 1, 0.0
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Regenerate predictions and reports before playback")
    parser.add_argument("--check", action="store_true", help="Validate and render without opening a window")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--seconds", type=int, default=15, help="Seconds per image")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    if args.refresh:
        refresh()
    slides = make_slides(load_rows())
    frames = []
    for i, slide in enumerate(slides):
        frames.append(render(slide, i, len(slides)))
        print(f"[OK] {slide[2].name}")
    print(f"Ready: {len(frames)} images, {len(frames)*args.seconds} seconds")
    if not args.check:
        play(frames, args.seconds, args.fullscreen)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, cv2.error, subprocess.CalledProcessError) as exc:
        sys.exit(f"Demo error: {exc}")
