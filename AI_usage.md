# AI Usage Log

**Student** — Cao Lê Tường Vy  
**Project** — Traffic Object Detection with YOLOv8n

## My responsibilities

I was responsible for the YOLOv8n experiment and demo for our group. I selected a traffic image, annotated it manually before running the model, set up the Python environment, and managed the source code on GitHub. I integrated the code, ran the experiment on my computer, checked the results, and fixed issues as they arose.

| Stage | What I did | Verification and results |
|---|---|---|
| Data preparation | Used VIA to draw bounding boxes and label objects in a 6000 × 4000 pixel image | Labeled 12 vehicles, 1 pedestrian, and 10 riders |
| Experiment | Used the same image and CPU for all runs, with `imgsz=640` and class-aware NMS at an IoU threshold of 0.70. Varied only the confidence threshold | Recorded 24, 12, and 7 detections at confidence thresholds of 0.25, 0.50, and 0.75, respectively |
| Evaluation | Matched predictions to ground-truth boxes of the same class using an IoU threshold of 0.50 | The highest F1-score on the test image was 68.09% at a confidence threshold of 0.25 |
| Presentation of results | Exported the results to CSV, created two charts, and combined four images for comparison | Checked the figures and adjusted the spacing between images |
| Testing | Fixed environment, indentation, and image display issues, then reran the full test suite | All 41 tests passed |

## How I used ChatGPT

I asked ChatGPT for guidance on organizing the project, an explanation of how to calculate IoU, and suggestions for fixing errors. ChatGPT also helped write some Python functions and test files for detection, evaluation, counting, and visualization. I integrated the code into the project, ran it, and checked the results against my annotations.

## Scope and limitations

The experiment used a single image. The pedestrian count depends on each person’s position relative to nearby vehicles, which can lead to misclassification when bounding boxes overlap.
