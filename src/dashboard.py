
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import roc_curve, roc_auc_score
from PIL import Image


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"

FIGURE_FOLDER = OUTPUT_FOLDER / "figures"

ROC_DATA_FILE = OUTPUT_FOLDER / "roc_data.csv"

ATTENTION_IMAGE_FILE = FIGURE_FOLDER / "attention_heatmap.png"

LATENCY_FILE = OUTPUT_FOLDER / "retrieval_latency.csv"

DASHBOARD_FILE = FIGURE_FOLDER / "dashboard.png"


# ==================================================
# LOAD ROC DATA - MODULE 1
# ==================================================

def load_roc_data():

    """Load actual test labels and model prediction scores."""

    if not ROC_DATA_FILE.exists():
        raise FileNotFoundError(
            f"ROC data file not found: {ROC_DATA_FILE}\n"
            "Run risk_model.py first."
        )

    data = pd.read_csv(ROC_DATA_FILE)

    required_columns = {"y_true", "y_score"}

    if not required_columns.issubset(data.columns):
        raise ValueError(
            "roc_data.csv must contain y_true and y_score columns."
        )

    if data.empty or data.isnull().any().any():
        raise ValueError(
            "ROC data is empty or contains missing values."
        )

    if data["y_true"].nunique() != 2:
        raise ValueError(
            "ROC curve requires exactly two classes in y_true."
        )

    if not data["y_score"].between(0, 1).all():
        raise ValueError(
            "All y_score values must be probabilities between 0 and 1."
        )

    return data


# ==================================================
# LOAD ATTENTION HEATMAP - MODULE 2
# ==================================================

def load_attention_heatmap():

    if not ATTENTION_IMAGE_FILE.exists():
        raise FileNotFoundError(
            f"Attention heatmap not found: {ATTENTION_IMAGE_FILE}\n"
            "Run attention.py first."
        )

    return plt.imread(ATTENTION_IMAGE_FILE)


# ==================================================
# LOAD RETRIEVAL LATENCY DATA - MODULE 3
# ==================================================

def load_latency_data():

    if not LATENCY_FILE.exists():
        raise FileNotFoundError(
            f"Latency file not found: {LATENCY_FILE}\n"
            "Run rag_index.py test-query first."
        )

    data = pd.read_csv(LATENCY_FILE)

    if "latency_seconds" not in data.columns:
        raise ValueError(
            "retrieval_latency.csv must contain "
            "a latency_seconds column."
        )

    data["latency_seconds"] = pd.to_numeric(
        data["latency_seconds"],
        errors="coerce"
    )

    data = data.dropna(subset=["latency_seconds"])

    if data.empty:
        raise ValueError(
            "No valid latency measurements were found."
        )

    if not np.isfinite(data["latency_seconds"]).all():
        raise ValueError(
            "Latency data contains invalid values."
        )

    if (data["latency_seconds"] < 0).any():
        raise ValueError(
            "Latency cannot be negative."
        )

    return data


# ==================================================
# FR-5.1, FR-5.2 AND FR-5.3 - CREATE DASHBOARD
# ==================================================

def create_dashboard():

    print("\nLoading dashboard data...")

    # Load actual saved outputs from all three modules
    roc_data = load_roc_data()

    attention_image = load_attention_heatmap()

    latency_data = load_latency_data()


    # ==================================================
    # CALCULATE ROC CURVE USING MODULE 1 DATA
    # ==================================================

    fpr, tpr, _ = roc_curve(
        roc_data["y_true"],
        roc_data["y_score"]
    )

    auc_value = roc_auc_score(
        roc_data["y_true"],
        roc_data["y_score"]
    )


    # ==================================================
    # PREPARE LATENCY DATA FROM MODULE 3
    # ==================================================

    # Display the five most recent measurements
    latency_data = latency_data.tail(5).reset_index(drop=True)

    labels = [
        f"Query {index + 1}"
        for index in range(len(latency_data))
    ]

    latency_values = latency_data["latency_seconds"].tolist()


    # ==================================================
    # CREATE EXACTLY THREE PANELS
    # ==================================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 6)
    )

    fig.suptitle(
        "mRNA-VIP System Dashboard",
        fontsize=17,
        fontweight="bold"
    )


    # ==================================================
    # PANEL 1 - ML ROC CURVE
    # ==================================================

    axes[0].plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"ROC Curve (AUC = {auc_value:.3f})"
    )

    axes[0].plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    axes[0].set_title(
        "ML ROC Curve",
        fontsize=13,
        fontweight="bold"
    )

    axes[0].set_xlabel("False Positive Rate")

    axes[0].set_ylabel("True Positive Rate")

    axes[0].set_xlim(0, 1)

    axes[0].set_ylim(0, 1.05)

    axes[0].legend(loc="lower right")

    axes[0].grid(alpha=0.3)


    # ==================================================
    # PANEL 2 - ATTENTION HEATMAP
    # ==================================================

    axes[1].imshow(
        attention_image,
        aspect="auto"
    )

    axes[1].set_title(
        "Attention Heatmap",
        fontsize=13,
        fontweight="bold"
    )

    axes[1].axis("off")


    # ==================================================
    # PANEL 3 - RETRIEVAL LATENCY BAR CHART
    # ==================================================

    axes[2].bar(
        labels,
        latency_values
    )

    axes[2].set_title(
        "Retrieval Latency Comparison",
        fontsize=13,
        fontweight="bold"
    )

    axes[2].set_xlabel("Retrieval Queries")

    axes[2].set_ylabel("Latency (seconds)")

    axes[2].tick_params(
        axis="x",
        rotation=30
    )

    axes[2].grid(
        axis="y",
        alpha=0.3
    )


    # ==================================================
    # SAVE DASHBOARD - FR-5.1, FR-5.2 AND FR-5.3
    # ==================================================

    plt.tight_layout(
        rect=[0, 0, 1, 0.92]
    )

    FIGURE_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save dashboard at 300 DPI
    fig.savefig(
        DASHBOARD_FILE,
        dpi=300,
        bbox_inches="tight"
    )

    # Close figure after saving
    plt.close(fig)


    # ==================================================
    # FR-5.3 - VERIFY DASHBOARD DPI
    # ==================================================

    with Image.open(DASHBOARD_FILE) as image:

        dpi_values = image.info.get("dpi")

        if dpi_values is None:
            raise ValueError(
                "DPI metadata is missing from dashboard.png."
            )

        horizontal_dpi, vertical_dpi = dpi_values

        print("\n========== FR-5.3 DPI VERIFICATION ==========")

        print("Horizontal DPI:", horizontal_dpi)

        print("Vertical DPI:", vertical_dpi)

        if horizontal_dpi < 150 or vertical_dpi < 150:
            raise ValueError(
                "FR-5.3 FAILED: Dashboard resolution is below 150 DPI."
            )

        print(
            "FR-5.3 PASSED: Dashboard resolution "
            "is at least 150 DPI."
        )


    # ==================================================
    # DISPLAY SUCCESS MESSAGES
    # ==================================================

    print("\nFR-5.1 DASHBOARD CREATED SUCCESSFULLY!")

    print("FR-5.2: All panels use saved module outputs.")

    print("Number of panels: 3")

    print("ROC AUC:", round(auc_value, 3))

    print(
        "Latency measurements displayed:",
        len(latency_values)
    )

    print("\nDashboard saved successfully!")

    print("Location:", DASHBOARD_FILE)


# ==================================================
# RUN PROGRAM
# ==================================================

if __name__ == "__main__":

    create_dashboard()
