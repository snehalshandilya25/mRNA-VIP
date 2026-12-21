
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/patient_records.csv"
CLEAN_DATA_PATH = "data/patient_records_clean.csv"
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42

REQUIRED_COLUMNS = [
    "Patient_ID",
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History",
    "Reaction_Score"
]

NUMERIC_COLUMNS = [
    "Age",
    "Biomarker_Level",
    "Vaccine_Dose_mcg"
]

CATEGORICAL_COLUMNS = [
    "Pre_Existing_Conditions",
    "Prior_Reaction_History"
]


# ============================================================
# FR-1.1 — CUSTOM ERROR AND DATA VALIDATION
# ============================================================

class MissingColumnError(ValueError):
    """Raised when required dataset columns are missing."""
    pass


def load_and_validate_data(path):
    df = pd.read_csv(path)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise MissingColumnError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("The dataset contains no rows.")

    if df["Reaction_Score"].isna().any():
        raise ValueError(
            "Reaction_Score contains missing target values."
        )

    return df


# ============================================================
# FR-1.2 — MISSING VALUE CLEANING
# ============================================================

def clean_missing_values(df):
    df = df.copy()

    # Numeric column: median imputation
    biomarker_median = df["Biomarker_Level"].median()

    if pd.isna(biomarker_median):
        raise ValueError(
            "Biomarker_Level has no valid values to calculate median."
        )

    df["Biomarker_Level"] = (
        df["Biomarker_Level"].fillna(biomarker_median)
    )

    # Categorical column: mode imputation
    reaction_modes = df["Prior_Reaction_History"].mode()

    if reaction_modes.empty:
        raise ValueError(
            "Prior_Reaction_History has no valid values to calculate mode."
        )

    df["Prior_Reaction_History"] = (
        df["Prior_Reaction_History"].fillna(reaction_modes.iloc[0])
    )

    # Verify the required cleaning result
    remaining_missing = df.isnull().sum()

    if remaining_missing.sum() > 0:
        raise ValueError(
            "Missing values remain after cleaning:\n"
            f"{remaining_missing[remaining_missing > 0]}"
        )

    return df


# ============================================================
# FR-1.3 AND FR-1.4 — SPLITTING AND STANDARDIZATION
# ============================================================

def split_and_standardize(df):
    """
    Split data 80/20 with stratification and a fixed random seed.

    Fit the scaler only on training data to prevent leakage.
    """

    X = df.drop(columns=["Reaction_Score"])
    y = df["Reaction_Score"]

    if y.nunique() < 2:
        raise ValueError(
            "At least two target classes are required."
        )

    if y.value_counts().min() < 2:
        raise ValueError(
            "Each target class needs at least two samples "
            "for a stratified train/test split."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Standardization for FR-1.3 verification
    scaler = StandardScaler()

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[NUMERIC_COLUMNS] = scaler.fit_transform(
        X_train[NUMERIC_COLUMNS]
    )

    X_test_scaled[NUMERIC_COLUMNS] = scaler.transform(
        X_test[NUMERIC_COLUMNS]
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_scaled,
        X_test_scaled,
        scaler
    )


# ============================================================
# FR-1.4 — REPRODUCIBILITY TEST
# ============================================================

def test_split_reproducibility(df):
    X = df.drop(columns=["Reaction_Score"])
    y = df["Reaction_Score"]

    first = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    second = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    train_X_match = first[0].index.equals(second[0].index)
    test_X_match = first[1].index.equals(second[1].index)
    train_y_match = first[2].index.equals(second[2].index)
    test_y_match = first[3].index.equals(second[3].index)

    passed = all([
        train_X_match,
        test_X_match,
        train_y_match,
        test_y_match
    ])

    if not passed:
        raise AssertionError(
            "FR-1.4 FAILED: Repeated splits differ."
        )

    print("\nFR-1.4 PASSED: Split is reproducible.")
    return True


# ============================================================
# FR-1.5 — PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                NUMERIC_COLUMNS
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS
            )
        ]
    )


# ============================================================
# FR-1.5 — TRAIN LOGISTIC REGRESSION
# ============================================================

def train_logistic_regression(X_train, y_train):
    model = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    model.fit(X_train, y_train)
    return model


# ============================================================
# FR-1.5 — TRAIN RANDOM FOREST
# ============================================================

def train_random_forest(X_train, y_train):
    model = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    model.fit(X_train, y_train)
    return model


# ============================================================
# FR-1.6 — EVALUATION AND SAVING ARTIFACTS
# ============================================================

def evaluate_model(model, X_test, y_test, model_name):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    y_pred = model.predict(X_test)

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    safe_name = model_name.lower().replace(" ", "_")

    report_path = os.path.join(
        OUTPUT_DIR,
        f"{safe_name}_classification_report.txt"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(f"{model_name} Classification Report\n")
        file.write("=" * 50 + "\n")
        file.write(report)

    print(f"\n{model_name} Classification Report:")
    print(report)

    # Confusion matrix: use a consistent class ordering
    labels = model.classes_

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    cm_path = os.path.join(
        OUTPUT_DIR,
        f"{safe_name}_confusion_matrix.png"
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    display.plot()
    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Weighted F1 is used for model selection in FR-1.7
    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print(f"Weighted test F1: {weighted_f1:.4f}")
    print(f"Report saved: {report_path}")
    print(f"Confusion matrix saved: {cm_path}")

    return {
        "report": report,
        "confusion_matrix": cm,
        "weighted_f1": weighted_f1,
        "predictions": y_pred
    }


# ============================================================
# FR-1.7 — SELECT, SAVE, RELOAD, AND VERIFY
# ============================================================

def select_and_save_best_model(
    logistic_model,
    random_forest_model,
    logistic_results,
    forest_results,
    X_test
):
    logistic_f1 = logistic_results["weighted_f1"]
    forest_f1 = forest_results["weighted_f1"]

    print("\n========== FR-1.7 MODEL COMPARISON ==========")
    print(f"Logistic Regression F1: {logistic_f1:.4f}")
    print(f"Random Forest F1:       {forest_f1:.4f}")

    # Select using the held-out test-set F1 scores
    # Logistic Regression wins ties.
    if logistic_f1 >= forest_f1:
        best_model = logistic_model
        best_name = "Logistic Regression"
        original_predictions = logistic_results["predictions"]
        best_f1 = logistic_f1
    else:
        best_model = random_forest_model
        best_name = "Random Forest"
        original_predictions = forest_results["predictions"]
        best_f1 = forest_f1

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model_path = os.path.join(
        OUTPUT_DIR,
        "risk_model.joblib"
    )

    joblib.dump(best_model, model_path)

    # Reload the serialized pipeline
    reloaded_model = joblib.load(model_path)

    # Verify that predictions match the original model
    reloaded_predictions = reloaded_model.predict(X_test)

    predictions_match = (
        original_predictions == reloaded_predictions
    ).all()

    if not predictions_match:
        raise AssertionError(
            "FR-1.7 FAILED: Reloaded predictions differ."
        )

    print(f"\nSelected model: {best_name}")
    print(f"Selected weighted F1: {best_f1:.4f}")
    print(f"Saved model: {model_path}")
    print("Reload verification: PASSED")
    print("Predictions match exactly.")
    print("\nFR-1.7 PASSED")

    return best_model, best_name, best_f1


# ============================================================
# MAIN PROGRAM — FR-1.1 THROUGH FR-1.7
# ============================================================

if __name__ == "__main__":

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # FR-1.1: Load and validate
    print("\n========== FR-1.1 DATA VALIDATION ==========")

    df = load_and_validate_data(DATA_PATH)

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # FR-1.2: Clean missing values
    print("\n========== FR-1.2 DATA CLEANING ==========")

    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    df_clean = clean_missing_values(df)

    print("\nMissing values after cleaning:")
    print(df_clean.isnull().sum())

    df_clean.to_csv(CLEAN_DATA_PATH, index=False)
    print(f"Cleaned dataset saved to: {CLEAN_DATA_PATH}")

    # FR-1.3 and FR-1.4: Split and standardize
    print("\n========== FR-1.3 / FR-1.4 ==========")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_scaled,
        X_test_scaled,
        scaler
    ) = split_and_standardize(df_clean)

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    print("\nScaled training means:")
    print(X_train_scaled[NUMERIC_COLUMNS].mean())

    # StandardScaler uses population standard deviation (ddof=0).
    print("\nScaled training standard deviations:")
    print(X_train_scaled[NUMERIC_COLUMNS].std(ddof=0))

    test_split_reproducibility(df_clean)

    print("\nFR-1.3 / FR-1.4 PASSED")

    # FR-1.5: Train both models on identical training rows
    print("\n========== FR-1.5 MODEL TRAINING ==========")

    logistic_model = train_logistic_regression(
        X_train,
        y_train
    )

    random_forest_model = train_random_forest(
        X_train,
        y_train
    )

    print("Logistic Regression trained successfully.")
    print("Random Forest trained successfully.")
    print("FR-1.5 PASSED")

    # FR-1.6: Evaluate both models on held-out test data
    print("\n========== FR-1.6 MODEL EVALUATION ==========")

    logistic_results = evaluate_model(
        logistic_model,
        X_test,
        y_test,
        "Logistic Regression"
    )

    forest_results = evaluate_model(
        random_forest_model,
        X_test,
        y_test,
        "Random Forest"
    )

    print("\nFR-1.6 PASSED: Reports and confusion matrices saved.")

    # FR-1.7: Select and serialize the higher-F1 model
    print("\n========== FR-1.7 BEST MODEL ==========")

    best_model, best_model_name, best_f1 = (
        select_and_save_best_model(
            logistic_model,
            random_forest_model,
            logistic_results,
            forest_results,
            X_test
        )
    )

   
    # ============================================================
    # FR-5.1 — SAVE ROC CURVE DATA
    # ============================================================

    print("\n========== SAVING ROC DATA ==========")

    # Check how many classes are present
    classes = best_model.classes_

    if len(classes) != 2:
        raise ValueError(
            f"ROC dashboard currently expects 2 classes, "
            f"but Reaction_Score contains {len(classes)} classes: "
            f"{classes}. Multiclass ROC support is needed."
        )

    # Get probability of the positive class
    y_score = best_model.predict_proba(X_test)[:, 1]

    # Convert actual labels into 0 and 1
    y_true_binary = (y_test == classes[1]).astype(int)

    # Create the ROC data table
    roc_data = pd.DataFrame({
        "y_true": y_true_binary,
        "y_score": y_score
    })

    # Save the data
    roc_path = os.path.join(OUTPUT_DIR, "roc_data.csv")

    roc_data.to_csv(roc_path, index=False)

    print("ROC data saved successfully:", roc_path)
    print(roc_data.head())
