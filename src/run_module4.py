
import json
import joblib
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer

from schemas import (
    construct_llm_prompt,
    generate_validated_response,
    apply_dose_safety_rule,
    save_report
)

from llm_client import generate_llm_response

from rag_index import (
    MODEL_NAME,
    query_guidelines
)


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_FOLDER / "outputs" / "risk_model.joblib"

CLEAN_DATA_PATH = (
    PROJECT_FOLDER / "data" / "patient_records_clean.csv"
)


# ==================================================
# MODULE 1: LOAD MODEL AND MAKE DEMONSTRATION PREDICTION
# ==================================================

def get_module1_output():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Risk model not found. Run python src/risk_model.py first."
        )

    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. Run python src/risk_model.py first."
        )

    # Load the cleaned dataset to obtain aggregate demonstration values.
    df = pd.read_csv(CLEAN_DATA_PATH)

    if df.empty:
        raise ValueError("Cleaned dataset is empty.")

    # Load the saved Module 1 classifier.
    risk_model = joblib.load(MODEL_PATH)

    # Create a synthetic demonstration profile using column medians
    # and modes, rather than using an actual patient's record.
    synthetic_profile = {
        "Patient_ID": "SYNTHETIC-DEMO-001",
        "Age": float(df["Age"].median()),
        "Biomarker_Level": float(df["Biomarker_Level"].median()),
        "Pre_Existing_Conditions": (
            df["Pre_Existing_Conditions"].mode().iloc[0]
        ),
        "Vaccine_Dose_mcg": float(df["Vaccine_Dose_mcg"].median()),
        "Prior_Reaction_History": (
            df["Prior_Reaction_History"].mode().iloc[0]
        )
    }

    input_df = pd.DataFrame([synthetic_profile])

    # Generate prediction.
    prediction = risk_model.predict(input_df)[0]

    # Obtain prediction confidence if supported.
    probability = None

    if hasattr(risk_model, "predict_proba"):
        probabilities = risk_model.predict_proba(input_df)[0]
        probability = float(max(probabilities))

    if hasattr(prediction, "item"):
        prediction = prediction.item()

    module1_output = {
        "predicted_class": str(prediction),
        "model_name": "Saved Module 1 classifier",
        "prediction_confidence": probability,
        "note": (
            "Synthetic demonstration profile only. "
            "Not a real patient prediction or clinical assessment."
        )
    }

    print("\nMODULE 1 OUTPUT")
    print(json.dumps(module1_output, indent=4))

    return module1_output


# ==================================================
# MODULE 3: RETRIEVE GUIDELINE CHUNKS
# ==================================================

def get_module3_output():

    print("\nLoading sentence-embedding model...")

    embedding_model = SentenceTransformer(MODEL_NAME)

    question = (
        "What safety, documentation, and patient information "
        "should be considered in this educational demonstration?"
    )

    print("\nRetrieving guideline chunks...")

    retrieved_chunks = query_guidelines(
        question=question,
        project_folder=PROJECT_FOLDER,
        model=embedding_model,
        k=3
    )

    print("\nMODULE 3 RETRIEVED CHUNKS")

    for index, chunk in enumerate(retrieved_chunks, start=1):
        print(f"\nChunk {index}:")
        print(chunk[:500])

    return retrieved_chunks


# ==================================================
# MODULE 4: COMPLETE INTEGRATION
# ==================================================

def main():

    print("\n======================================")
    print("mRNA-VIP - END-TO-END INTEGRATION")
    print("======================================")

    # Step 1: Get Module 1 prediction.
    module1_risk_output = get_module1_output()

    # Step 2: Get Module 3 retrieved chunks.
    module3_retrieved_chunks = get_module3_output()

    # Step 3: Construct prompt using actual module outputs.
    prompt = construct_llm_prompt(
        module1_risk_output,
        module3_retrieved_chunks
    )

    # Prevent the LLM from generating a clinical dose recommendation.
    prompt += """

ADDITIONAL EDUCATIONAL SAFETY RULE:

Set Recommended_Dose_mg to 0.0.
This is a placeholder, not a recommended or safe dose.
Do not calculate, infer, or recommend any real-world dose.
"""

    print("\nPrompt constructed successfully.")

    # Step 4: Generate and validate the response using Ollama.
    print("\nConnecting to local Ollama model...")

    response = generate_validated_response(
        prompt,
        generate_llm_response
    )

    print("\nVALIDATED MODULE 4 RESPONSE")
    print(response.model_dump_json(indent=4))

    # Step 5: Apply the existing guideline safety check.
    updated_response = apply_dose_safety_rule(
        response,
        module3_retrieved_chunks,
        "demonstration profile"
    )

    # Step 6: Save JSON and Markdown reports.
    save_report(
        updated_response,
        "integrated_demo_report"
    )

    print("\n======================================")
    print("END-TO-END INTEGRATION COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()
