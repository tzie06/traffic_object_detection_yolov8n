# Traffic Object Detection with YOLOv8n

**Cao Lê Tường Vy** · Deep Learning · 

How does the confidence threshold affect which road users YOLOv8n detects? I tested a pretrained model on one traffic photograph, using 23 manually annotated objects as ground truth. I changed only the confidence threshold across three runs.

**On this image, 0.25 gave the highest F1-score (68.09%).** Raising the threshold to 0.75 eliminated false positives against the annotations, but the model missed 16 of the 23 labeled objects.

[Results](#results) · [Run the experiment](#run-the-experiment) · [Tests](#tests) · [AI usage log](AI_usage.md)

![Ground truth at top left and YOLOv8n predictions at confidence thresholds 0.25, 0.50 and 0.75, in reading order](results/charts/image_comparison.jpg)

Green boxes mark people. Yellow boxes mark vehicles. [Open the full comparison](results/charts/image_comparison.jpg) to inspect small objects.

## Input and ground truth

- **Image** — [traffic.jpg](data/images/traffic.jpg), 6000 × 4000 pixels. [Source photograph from Dân trí](https://cdnphoto.dantri.com.vn/9SQ_YXx8v5JkBe3P8-7r4wznJOA%3D/thumb_w/1020/2022/07/28/img0453-1658980067155.jpg). Use the repository copy to preserve the pixel coordinates used for annotation.
- **Annotations** — [traffic.json](data/labels/traffic.json), created manually before inference with VGG Image Annotator (VIA). Each rectangle has a class, role and group.
- **Reference counts** — 12 vehicles (8 motorcycles, 3 cars and 1 bus), 1 pedestrian and 10 riders. Both riders and pedestrians belong to the `person` class.

For example, the pedestrian rectangle starts at pixel (988, 1205) and measures 1040 × 2168 pixels. The evaluator converts it to corner coordinates `[988, 1205, 2028, 3373]` before calculating overlap.

## Experiment design

| Setting | Value |
|---|---|
| Model | YOLOv8n, pretrained on COCO (`yolov8n.pt`), without fine-tuning |
| Device and input size | CPU, `imgsz=640` |
| Classes | person, bicycle, car, motorcycle, bus, truck |
| Confidence thresholds | 0.25, 0.50, 0.75 |
| Non-maximum suppression (NMS) | Class-aware, IoU 0.70 |
| Evaluation match | Same class, IoU ≥ 0.50, one-to-one |

NMS filters overlapping predictions within each class. Evaluation then compares the remaining predictions with the annotated boxes. Intersection over Union (IoU) is the area shared by two boxes divided by the area of their union.

The evaluator processes predictions in descending confidence order. It pairs each prediction with the unused ground-truth box of the same class that has the highest IoU, provided the IoU is at least 0.50. Each match counts as a true positive (TP). Unmatched predictions count as false positives (FP), and unmatched annotations count as false negatives (FN).

## Results

[Download the seven-column CSV](results/metrics/evaluation_summary.csv) · [View annotated ground truth](results/images/ground_truth.jpg)

| Confidence | Detections | TP | FP | FN | Vehicles | Estimated pedestrians |
|---:|---:|---:|---:|---:|---:|---:|
| [0.25](results/images/detection_conf_025.jpg) | 24 | 16 | 8 | 7 | 15 | 1 |
| [0.50](results/images/detection_conf_050.jpg) | 12 | 11 | 1 | 12 | 8 | 1 |
| [0.75](results/images/detection_conf_075.jpg) | 7 | 7 | 0 | 16 | 4 | 1 |

Detections include all predicted people and vehicles, including unmatched predictions. The vehicle column combines bicycle, motorcycle, car, bus and truck. The pedestrian column excludes estimated riders. At 0.25, the 24 detections comprise 15 vehicles, 8 estimated riders and 1 estimated pedestrian.

The counting rule identifies a likely rider when the bottom center of a person's box lies inside a bicycle or motorcycle box and the person's box starts above the vehicle. This estimate affects the pedestrian count. Matching still uses the original `person` class.

| Confidence | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 0.25 | 66.67% | 69.57% | **68.09%** |
| 0.50 | 91.67% | 47.83% | 62.86% |
| 0.75 | 100.00% | 30.43% | 46.67% |

- **Precision** = TP / (TP + FP). At 0.75, all 7 predictions matched annotations.
- **Recall** = TP / (TP + FN). Those 7 predictions covered only 7 of the 23 annotated objects.
- **F1-score** = 2TP / (2TP + FP + FN). At 0.25, the score was 32 / 47 ≈ 68.09%.

| Detection counts | Performance metrics |
|---|---|
| ![TP decreases from 16 to 7, FP from 8 to 0, and FN increases from 7 to 16](results/charts/detection_comparison.png) | ![Precision increases while recall and F1-score decrease across the three thresholds](results/charts/metrics_comparison.png) |

## Project structure and data flow

| Path | Purpose |
|---|---|
| `data/images/`, `data/labels/` | Input photo and VIA annotations |
| `src/visualize_gt.py` | Validate rectangles, count annotated objects and draw ground truth |
| `src/detection.py` | Run inference and save one image and one prediction JSON per threshold |
| `src/evaluation.py` | Match predictions to annotations and compute detection metrics |
| `src/counting.py` | Count vehicles and estimate pedestrian and rider counts |
| `src/export_csv.py` | Combine evaluation and counts into a seven-column summary |
| `src/visualization.py` | Read the summary and annotated images to generate two charts and a four-panel comparison |
| `results/images/` | Ground truth and three detection images |
| `results/metrics/` | Raw predictions and CSV summary |
| `results/charts/` | Presentation figures |
| `tests/` | Automated checks for annotations, evaluation, counting and visualization |
| `requirements.txt` | Python dependency versions |

## Run the experiment

### 1. Open the repository

The original environment used Windows, PowerShell and Python 3.12.6. Clone the repository using GitHub Desktop and open its root folder in VS Code. If you prefer Git, run the following commands once with an account that has repository access.

```powershell
git clone https://github.com/tzie06/traffic_object_detection_yolov8n.git
Set-Location traffic_object_detection_yolov8n
```

### 2. Prepare Python

Run all commands from the folder containing `requirements.txt`. Skip the first command if this checkout already has a working Python 3.12 virtual environment. Calling its interpreter directly avoids conflicts with other Python installations.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

### 3. Generate the results

The first detection run needs internet access to download `yolov8n.pt` if the weights are missing. Run each command in order. Close any image preview before continuing. Rerunning the scripts can replace generated files in `results/`.

```powershell
.\.venv\Scripts\python.exe -m src.visualize_gt
.\.venv\Scripts\python.exe -m src.detection
.\.venv\Scripts\python.exe -m src.evaluation
.\.venv\Scripts\python.exe -m src.counting
.\.venv\Scripts\python.exe -m src.export_csv
.\.venv\Scripts\python.exe -m src.visualization
```

### 4. Inspect the output

The CSV uses UTF-8 with a BOM, semicolon separators and decimal commas. To inspect the table and open the comparison image in PowerShell, run these commands.

```powershell
Import-Csv .\results\metrics\evaluation_summary.csv -Delimiter ";" | Format-Table -AutoSize
Invoke-Item .\results\charts\image_comparison.jpg
```

For each row, check that TP + FP equals the detection count and TP + FN equals 23. For example, at 0.50 the model returned 12 predictions, of which 11 matched and 1 was unmatched. The remaining 12 ground-truth boxes were missed.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v -b
```
## Automated Demo

The project includes an automated demonstration script that
presents Ground Truth annotations, YOLOv8n predictions and
evaluation results across three confidence thresholds.

### Run the demo

```powershell
python demo.py
```

### Run in fullscreen mode

```powershell
python demo.py --fullscreen --seconds 10
```

### Run inference and regenerate results before presentation

```powershell
python demo.py --refresh --fullscreen --seconds 10
```

### Validate demo input files

```powershell
python demo.py --check
```

### Keyboard Controls

| Key | Function |
|---|---|
| Space | Pause or resume |
| A | Previous screen |
| D | Next screen |
| R | Restart presentation |
| Esc | Exit presentation |

The recorded local run passed **41 of 41 tests** across ground truth (7), evaluation (13), counting (11) and visualization (10).

## Limitations and next steps

- **One photograph.** The best threshold may change with traffic density, lighting or camera angle. Repeat the experiment on more independently annotated scenes before choosing a deployment threshold.
- **Annotation coverage.** A visible but unlabeled object can turn a valid detection into a measured false positive. Review distant, cropped and occluded objects using consistent annotation rules.
- **Rider estimation.** Overlapping boxes can associate a pedestrian with a nearby motorcycle. Evaluate the rider rule separately against manual role labels and inspect errors in crowded areas.
