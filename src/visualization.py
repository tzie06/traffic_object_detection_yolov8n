"""Visualize YOLOv8n detection and evaluation results."""
from pathlib import Path

import matplotlib.pyplot as plt
import cv2
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.evaluation import calculate_metrics

# Project directories
ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"
IMAGES_DIR = RESULTS_DIR / "images"
METRICS_DIR = RESULTS_DIR / "metrics"
CHARTS_DIR = RESULTS_DIR / "charts"
# Output chart paths
DETECTION_CHART_PATH = CHARTS_DIR / "detection_comparison.png"
METRICS_CHART_PATH = CHARTS_DIR / "metrics_comparison.png"
IMAGE_COMPARISON_PATH = CHARTS_DIR / "image_comparison.jpg"

# Input files
CSV_PATH = METRICS_DIR / "evaluation_summary.csv"

GROUND_TRUTH_PATH = IMAGES_DIR / "ground_truth.jpg"

DETECTION_PATHS = {
    0.25: IMAGES_DIR / "detection_conf_025.jpg",
    0.50: IMAGES_DIR / "detection_conf_050.jpg",
    0.75: IMAGES_DIR / "detection_conf_075.jpg",
}


# Visualization configuration
FIGURE_SIZE = (12, 7)
DPI = 300

# Image comparison configuration
COMPARISON_FIGURE_SIZE = (18, 13)
COMPARISON_DPI = 200
PREVIEW_WIDTH = 1800

COLORS = {
    "TP": "#16A34A",
    "FP": "#DC2626",
    "FN": "#F59E0B",
    "Precision": "#2563EB",
    "Recall": "#9333EA",
    "F1-score": "#0D9488",
}


def validate_input_files() -> None:
    """Check whether all required input files exist."""

    required_files = [
        CSV_PATH,
        GROUND_TRUTH_PATH,
        *DETECTION_PATHS.values(),
    ]

    for file_path in required_files:

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

        print(f"[OK] {file_path.name}")

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nAll input files exist.")


def load_evaluation_data(csv_path: Path) -> pd.DataFrame:
    """Load and validate evaluation results from CSV."""

    # Read CSV using Vietnamese number formatting
    data = pd.read_csv(
        csv_path,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
    )

    # Rename columns for easier processing
    data = data.rename(
        columns={
            "Ngưỡng": "confidence",
            "Tổng": "total",
            "Đúng (TP)": "tp",
            "Nhầm (FP)": "fp",
            "Bỏ sót (FN)": "fn",
            "Xe": "vehicles",
            "Người đi bộ": "pedestrians",
        }
    )

    # Required columns
    required_columns = [
        "confidence",
        "total",
        "tp",
        "fp",
        "fn",
        "vehicles",
        "pedestrians",
    ]

    # Check missing columns
    for column in required_columns:

        if column not in data.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # Keep required columns only
    data = data[required_columns].copy()

    # Check empty data
    if data.empty:
        raise ValueError("Evaluation data is empty.")

    # Check missing values
    if data.isnull().any().any():
        raise ValueError("Missing values detected.")

    # Convert columns to numeric values
    for column in required_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise",
        )

    # Check negative values
    if (data < 0).any().any():
        raise ValueError("Negative values detected.")

    # Check confidence thresholds
    expected_thresholds = [0.25, 0.50, 0.75]

    if sorted(data["confidence"].tolist()) != expected_thresholds:
        raise ValueError("Invalid confidence thresholds.")

    # Check prediction consistency
    if not (data["tp"] + data["fp"] == data["total"]).all():
        raise ValueError("TP + FP must equal total predictions.")

    # Check Ground Truth consistency
    gt_counts = data["tp"] + data["fn"]

    if gt_counts.nunique() != 1:
        raise ValueError("Inconsistent Ground Truth counts.")

    # Sort by confidence threshold
    data = data.sort_values(
        by="confidence"
    ).reset_index(drop=True)

    return data

def add_evaluation_metrics(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate precision, recall and F1-score for each experiment."""

    # Preserve the original DataFrame
    result = data.copy()

    metrics_list = []

    # Calculate evaluation metrics
    for row in result.itertuples(index=False):

        metrics = calculate_metrics(
            tp=int(row.tp),
            fp=int(row.fp),
            fn=int(row.fn),
        )

        metrics_list.append(metrics)

    # Convert metrics into a DataFrame
    metrics_df = pd.DataFrame(
        metrics_list,
        index=result.index,
    )

    # Add metric columns
    result["precision"] = metrics_df["precision"]
    result["recall"] = metrics_df["recall"]
    result["f1_score"] = metrics_df["f1_score"]

    # Validate metric values
    metric_columns = [
        "precision",
        "recall",
        "f1_score",
    ]

    for column in metric_columns:

        if not result[column].between(0, 1).all():
            raise ValueError(
                f"Invalid metric values: {column}"
            )

    return result

def plot_detection_comparison(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    """Create a grouped bar chart comparing TP, FP and FN."""

    # Prepare confidence labels
    labels = [
        f"{value:.2f}"
        for value in data["confidence"]
    ]

    # Calculate bar positions
    x = np.arange(len(labels))
    width = 0.24

    # Create figure and axes
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Draw True Positive bars
    tp_bars = ax.bar(
        x - width,
        data["tp"],
        width,
        label="True Positive (TP)",
        color=COLORS["TP"],
    )

    # Draw False Positive bars
    fp_bars = ax.bar(
        x,
        data["fp"],
        width,
        label="False Positive (FP)",
        color=COLORS["FP"],
    )

    # Draw False Negative bars
    fn_bars = ax.bar(
        x + width,
        data["fn"],
        width,
        label="False Negative (FN)",
        color=COLORS["FN"],
    )

    # Display values above each bar
    for bars in (tp_bars, fp_bars, fn_bars):
        ax.bar_label(
            bars,
            fmt="%.0f",
            padding=5,
            fontsize=12,
            fontweight="bold",
        )

    # Set chart title
    ax.set_title(
        "YOLOv8n Detection Results by Confidence Threshold",
        fontsize=17,
        fontweight="bold",
        pad=20,
    )

    # Set axis labels
    ax.set_xlabel(
        "Confidence Threshold",
        fontsize=13,
        fontweight="bold",
        labelpad=12,
    )

    ax.set_ylabel(
        "Number of Objects",
        fontsize=13,
        fontweight="bold",
        labelpad=12,
    )

    # Configure X-axis
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)

    # Configure Y-axis
    max_value = data[["tp", "fp", "fn"]].max().max()

    ax.set_ylim(0, max(1, max_value * 1.30))
    ax.yaxis.set_major_locator(
        MaxNLocator(integer=True)
    )

    ax.tick_params(axis="y", labelsize=11)

    # Add horizontal grid lines
    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    # Remove unnecessary borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add legend
    ax.legend(
        loc="upper center",
        ncol=3,
        fontsize=11,
        frameon=False,
    )

    # Adjust layout
    fig.tight_layout()

    # Create output directory
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save chart
    fig.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    # Release memory
    plt.close(fig)

    print("\nDetection comparison chart saved successfully!")
    print(f"Output path: {output_path}")

def plot_metrics_comparison(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    """Create a grouped bar chart comparing evaluation metrics."""

    # Prepare confidence labels
    labels = [
        f"{value:.2f}"
        for value in data["confidence"]
    ]

    # Calculate bar positions
    x = np.arange(len(labels))
    width = 0.24

    # Create figure and axes
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Draw Precision bars
    precision_bars = ax.bar(
        x - width,
        data["precision"],
        width,
        label="Precision",
        color=COLORS["Precision"],
    )

    # Draw Recall bars
    recall_bars = ax.bar(
        x,
        data["recall"],
        width,
        label="Recall",
        color=COLORS["Recall"],
    )

    # Draw F1-score bars
    f1_bars = ax.bar(
        x + width,
        data["f1_score"],
        width,
        label="F1-score",
        color=COLORS["F1-score"],
    )

    # Display percentage labels above bars
    for bars in (
        precision_bars,
        recall_bars,
        f1_bars,
    ):

        percentage_labels = [
            f"{bar.get_height():.2%}"
            for bar in bars
        ]

        ax.bar_label(
            bars,
            labels=percentage_labels,
            padding=5,
            fontsize=11,
            fontweight="bold",
        )

    # Set chart title
    ax.set_title(
        "YOLOv8n Performance by Confidence Threshold",
        fontsize=17,
        fontweight="bold",
        pad=20,
    )

    # Set axis labels
    ax.set_xlabel(
        "Confidence Threshold",
        fontsize=13,
        fontweight="bold",
        labelpad=12,
    )

    ax.set_ylabel(
        "Metric Score (%)",
        fontsize=13,
        fontweight="bold",
        labelpad=12,
    )

    # Configure X-axis
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)

    # Configure Y-axis
    ax.set_ylim(0, 1.20)

    ax.set_yticks(
        np.arange(0, 1.01, 0.1)
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1.0, decimals=0)
    )

    ax.tick_params(
        axis="y",
        labelsize=11,
    )

    # Add horizontal grid lines
    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    # Remove unnecessary borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add legend
    ax.legend(
        loc="upper center",
        ncol=3,
        fontsize=11,
        frameon=False,
    )

    # Adjust layout
    fig.tight_layout()

    # Create output directory
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save chart
    fig.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    # Release memory
    plt.close(fig)

    print("\nMetrics comparison chart saved successfully!")
    print(f"Output path: {output_path}")

def load_comparison_image(
    image_path: Path,
    target_width: int = PREVIEW_WIDTH,
) -> np.ndarray:
    """Load and resize an image while preserving its aspect ratio."""

    # Validate target width
    if target_width <= 0:
        raise ValueError("Target width must be positive.")

    # Check file existence
    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Read image using OpenCV
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    # Get original dimensions
    height, width = image.shape[:2]

    # Resize image while maintaining aspect ratio
    if width > target_width:

        scale = target_width / width

        target_height = max(
            1,
            round(height * scale),
        )

        image = cv2.resize(
            image,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )

    # Convert BGR to RGB for Matplotlib
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    return image

def plot_image_comparison(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    """Create a 2x2 comparison of Ground Truth and YOLOv8n predictions."""

    # Calculate total Ground Truth objects
    total_ground_truth = int(
        data.iloc[0]["tp"] + data.iloc[0]["fn"]
    )

    # Create a 2x2 figure
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=COMPARISON_FIGURE_SIZE,
    )

    axes = axes.flatten()

    try:

        # Set overall figure title
        fig.suptitle(
            "YOLOv8n - Ground Truth and Detection Comparison",
            fontsize=22,
            fontweight="bold",
            color="#0F172A",
        )

        # Load Ground Truth image
        ground_truth_image = load_comparison_image(
            GROUND_TRUTH_PATH
        )

        # Display Ground Truth
        axes[0].imshow(ground_truth_image)

        axes[0].set_title(
            f"Ground Truth | Objects: {total_ground_truth}",
            fontsize=16,
            fontweight="bold",
            color="#166534",
            pad=12,
        )

        axes[0].axis("off")

        # Display YOLOv8n prediction images
        for index, row in enumerate(
            data.itertuples(index=False),
            start=1,
        ):

            confidence = round(
                float(row.confidence),
                2,
            )

            # Check whether the image path is configured
            if confidence not in DETECTION_PATHS:
                raise ValueError(
                    f"Unknown confidence threshold: {confidence}"
                )

            # Get prediction image path
            image_path = DETECTION_PATHS[confidence]

            # Load prediction image
            prediction_image = load_comparison_image(
                image_path
            )

            # Display prediction image
            axes[index].imshow(prediction_image)

            # Create subplot title
            title = (
                f"Confidence: {confidence:.2f}"
                f" | Total: {int(row.total)}"
                f" | TP: {int(row.tp)}"
                f" | FP: {int(row.fp)}"
                f" | FN: {int(row.fn)}"
            )

            axes[index].set_title(
                title,
                fontsize=15,
                fontweight="bold",
                color="#1E3A8A",
                pad=12,
            )

            # Hide coordinate axes
            axes[index].axis("off")

              
     # Adjust spacing between images
        fig.subplots_adjust(
            top=0.90,
            bottom=0.025,
            left=0.025,
            right=0.975,
            hspace=0.22,
            wspace=0.05,
        )

        # Create output directory
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Save comparison image
        fig.savefig(
            output_path,
            dpi=COMPARISON_DPI,
            bbox_inches="tight",
            facecolor="white",
            pil_kwargs={"quality": 95},
        )

    finally:

        # Release memory even if an error occurs
        plt.close(fig)

    print("\nImage comparison saved successfully!")
    print(f"Output path: {output_path}")

def main() -> None:
    """Verify evaluation data and generate comparison charts."""

    print("\n========== INPUT FILE CHECK ==========")

    # Validate input files
    validate_input_files()

    print("\n========== EVALUATION DATA ==========")

    # Load evaluation data
    data = load_evaluation_data(CSV_PATH)

    # Display original evaluation data
    print(data.to_string(index=False))

    print("\n========== DATA INFORMATION ==========")

    print(f"Total experiments: {len(data)}")

    print(
        f"Ground Truth objects: "
        f"{int(data.iloc[0]['tp'] + data.iloc[0]['fn'])}"
    )

    print(f"CSV file: {CSV_PATH.name}")

    print(f"Output directory: {CHARTS_DIR}")

    print("\nData verification completed successfully!")

    # Calculate evaluation metrics
    data = add_evaluation_metrics(data)

    print("\n========== PERFORMANCE METRICS ==========")

    # Display metric table
    print(
        f"{'Confidence':<14}"
        f"{'Precision':<14}"
        f"{'Recall':<14}"
        f"{'F1-score':<14}"
    )

    for row in data.itertuples(index=False):

        print(
            f"{row.confidence:<14.2f}"
            f"{row.precision:<14.2%}"
            f"{row.recall:<14.2%}"
            f"{row.f1_score:<14.2%}"
        )

    print("\n========== DETECTION COMPARISON ==========")

    # Generate TP, FP and FN comparison chart
    plot_detection_comparison(
        data,
        DETECTION_CHART_PATH,
    )

    print("\n========== METRICS COMPARISON ==========")

    # Generate Precision, Recall and F1-score chart
    plot_metrics_comparison(
        data,
        METRICS_CHART_PATH,
    )

    print("\n========== IMAGE COMPARISON ==========")

    # Generate Ground Truth and prediction comparison
    plot_image_comparison(
        data,
        IMAGE_COMPARISON_PATH,
    )

    print("\nVisualization completed successfully!")


if __name__ == "__main__":
    main()