
import json
import re

from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictStr,
    ValidationError,
    field_validator
)


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

REPORT_FOLDER = PROJECT_FOLDER / "outputs" / "reports"


# ==================================================
# COMMON SAFETY DISCLAIMER
# ==================================================

REQUIRED_DISCLAIMER = (
    "This is an educational prototype only. "
    "It is not medical advice and must not be used "
    "to make real-world vaccination or dosage decisions. "
    "Consult a qualified healthcare professional."
)


# ==================================================
# FR-4.1: PYDANTIC RESPONSE SCHEMA
# ==================================================

class VaccineSafetyResponse(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    Eligible_For_Vaccine: StrictBool

    Recommended_Dose_mg: StrictFloat

    Reasoning_Steps: list[StrictStr]

    FDA_Safety_Warnings_Cited: list[StrictStr]

    Disclaimer: StrictStr

    # FR-4.5: Validate the required disclaimer
    @field_validator("Disclaimer")
    @classmethod
    def validate_disclaimer(cls, value):

        if value.strip() != REQUIRED_DISCLAIMER:
            raise ValueError(
                "Required safety disclaimer is missing or incorrect."
            )

        return value


# ==================================================
# FR-4.2: CONSTRUCT THE LLM PROMPT
# ==================================================

def construct_llm_prompt(
    module1_risk_output,
    module3_retrieved_chunks
):

    if module1_risk_output is None:
        raise ValueError("Module 1 risk output is required.")

    if not isinstance(module3_retrieved_chunks, list):
        raise TypeError("Module 3 output must be a list.")

    if not module3_retrieved_chunks:
        raise ValueError("Retrieved guideline chunks cannot be empty.")

    if not all(
        isinstance(chunk, str)
        for chunk in module3_retrieved_chunks
    ):
        raise TypeError("Every retrieved chunk must be a string.")

    if isinstance(module1_risk_output, dict):

        risk_information = json.dumps(
            module1_risk_output,
            indent=4
        )

    elif isinstance(module1_risk_output, str):

        risk_information = module1_risk_output

    else:

        raise TypeError(
            "Module 1 output must be a dictionary or string."
        )

    guideline_information = "\n\n".join(
        f"Retrieved Chunk {index + 1}:\n{chunk}"
        for index, chunk in enumerate(module3_retrieved_chunks)
    )

    prompt = f"""
You are an educational information assistant
for the mRNA-VIP project.

SOURCE 1: MODULE 1 RISK CLASSIFIER OUTPUT

{risk_information}


SOURCE 2: MODULE 3 RETRIEVED GUIDELINE CHUNKS

{guideline_information}


INSTRUCTIONS:

1. Use only Source 1 and Source 2 as factual grounding.
2. Do not introduce outside clinical facts or assumptions.
3. Do not invent missing information.
4. Clearly identify information that is unavailable.
5. Treat Module 1 output as a model prediction,
   not a confirmed diagnosis.
6. If information is insufficient, state that clearly.
7. Do not make real-world vaccination or dosage decisions.
8. Include this exact disclaimer:

{REQUIRED_DISCLAIMER}

Return JSON with these exact fields:

- Eligible_For_Vaccine
- Recommended_Dose_mg
- Reasoning_Steps
- FDA_Safety_Warnings_Cited
- Disclaimer
"""

    return prompt


# ==================================================
# FR-4.3: VALIDATE LLM RESPONSE AND RETRY ONCE
# ==================================================

class LLMResponseValidationError(Exception):
    pass


def validate_llm_response(raw_response):

    if isinstance(raw_response, dict):

        return VaccineSafetyResponse.model_validate(raw_response)

    elif isinstance(raw_response, str):

        return VaccineSafetyResponse.model_validate_json(raw_response)

    else:

        raise ValueError(
            "LLM response must be a dictionary or JSON string."
        )


def generate_validated_response(prompt, llm_generator):

    max_attempts = 2
    last_error = None

    for attempt in range(1, max_attempts + 1):

        print(f"\nLLM generation attempt: {attempt}")

        raw_response = llm_generator(prompt)

        try:

            validated_response = validate_llm_response(
                raw_response
            )

            print("LLM response validation successful!")

            return validated_response

        except (ValidationError, ValueError) as error:

            last_error = error

            print("LLM response validation failed.")

            if attempt == 1:

                print("Retrying generation exactly once...")

            else:

                print("Retry also failed.")

    raise LLMResponseValidationError(
        f"LLM response remained invalid after "
        f"{max_attempts} attempts. "
        f"Final validation error: {last_error}"
    )


# ==================================================
# FR-4.4: CHECK MAXIMUM SAFE DOSE
# ==================================================

def extract_maximum_safe_dose(
    retrieved_chunks,
    patient_profile
):

    if not isinstance(retrieved_chunks, list):
        raise TypeError("Retrieved chunks must be a list.")

    if not isinstance(patient_profile, str):
        raise TypeError("Patient profile must be a string.")

    pattern = re.compile(
        r"maximum\s+safe\s+dose"
        r"(?:\s+for\s+(?P<profile>[^:.;]+?))?"
        r"\s*(?:is|:)\s*"
        r"(?P<dose>\d+(?:\.\d+)?)\s*mg\b",
        re.IGNORECASE
    )

    matching_limits = []

    normalized_patient = patient_profile.strip().lower()

    for chunk in retrieved_chunks:

        if not isinstance(chunk, str):
            continue

        for match in pattern.finditer(chunk):

            guideline_profile = match.group("profile")

            if guideline_profile is None:

                matching_limits.append(
                    float(match.group("dose"))
                )

            elif (
                guideline_profile.strip().lower()
                == normalized_patient
            ):

                matching_limits.append(
                    float(match.group("dose"))
                )

    if not matching_limits:
        return None

    return min(matching_limits)


def apply_dose_safety_rule(
    response,
    retrieved_chunks,
    patient_profile
):

    maximum_dose = extract_maximum_safe_dose(
        retrieved_chunks,
        patient_profile
    )

    if maximum_dose is None:

        print("No matching maximum dose found in guidelines.")

        return response

    print(f"\nMaximum guideline dose: {maximum_dose} mg")
    print(f"Candidate dose: {response.Recommended_Dose_mg} mg")

    if response.Recommended_Dose_mg > maximum_dose:

        print("Candidate dose exceeds the stated guideline limit.")

        updated_reasoning = (
            response.Reasoning_Steps
            + [
                "The candidate dose exceeded the maximum "
                "dose stated in the matching retrieved guideline. "
                "Eligibility was set to false by the safety rule."
            ]
        )

        response = response.model_copy(
            update={
                "Eligible_For_Vaccine": False,
                "Reasoning_Steps": updated_reasoning
            }
        )

        print("Eligibility changed to False.")

    return response


# ==================================================
# FR-4.5: GENERATE REPORT WITH DISCLAIMER
# ==================================================

def generate_report(response):

    if not isinstance(response, VaccineSafetyResponse):

        raise TypeError(
            "Only a validated response can become a report."
        )

    report = response.model_dump()

    # Always include the required safety disclaimer
    report["Disclaimer"] = REQUIRED_DISCLAIMER

    return report


# ==================================================
# FR-4.6: SAVE REPORT AS JSON AND MARKDOWN
# ==================================================

def save_report(response, report_id):

    """
    Save every validated report in two formats:
    1. JSON: structured report data
    2. Markdown: human-readable report

    Both files use the same report ID.
    """

    if not isinstance(response, VaccineSafetyResponse):

        raise TypeError(
            "Only validated reports can be saved."
        )

    if not isinstance(report_id, str) or not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        report_id
    ):

        raise ValueError(
            "Report ID must contain only letters, numbers, "
            "underscores or hyphens."
        )

    # Generate the final report
    report = generate_report(response)

    # Create the reports directory if it does not exist
    REPORT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    # Create matching file paths
    json_path = REPORT_FOLDER / f"{report_id}.json"

    markdown_path = REPORT_FOLDER / f"{report_id}.md"

    # Save JSON file
    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Build human-readable Markdown content
    markdown_content = f"""
# Vaccine Safety Report

## Eligibility

{report["Eligible_For_Vaccine"]}

## Recommended Dose

{report["Recommended_Dose_mg"]} mg

## Reasoning Steps

"""

    for index, reason in enumerate(
        report["Reasoning_Steps"],
        start=1
    ):

        markdown_content += f"{index}. {reason}\n"

    markdown_content += "\n## FDA Safety Warnings Cited\n\n"

    if report["FDA_Safety_Warnings_Cited"]:

        for warning in report["FDA_Safety_Warnings_Cited"]:

            markdown_content += f"- {warning}\n"

    else:

        markdown_content += (
            "No warnings were supplied in the validated response.\n"
        )

    markdown_content += (
        "\n## Disclaimer\n\n"
        + report["Disclaimer"]
        + "\n"
    )

    # Save Markdown file
    with open(
        markdown_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(markdown_content)

    print("\nReport saved successfully!")

    print("JSON file:", json_path)

    print("Markdown file:", markdown_path)

    return json_path, markdown_path


# ==================================================
# MOCK LLM GENERATORS FOR TESTING
# ==================================================

def valid_mock_response():

    return {
        "Eligible_For_Vaccine": True,
        "Recommended_Dose_mg": 0.3,
        "Reasoning_Steps": [
            "Example educational test response."
        ],
        "FDA_Safety_Warnings_Cited": [],
        "Disclaimer": REQUIRED_DISCLAIMER
    }


def mock_llm_invalid_then_valid(prompt):

    mock_llm_invalid_then_valid.call_count += 1

    if mock_llm_invalid_then_valid.call_count == 1:

        result = valid_mock_response()

        result["Eligible_For_Vaccine"] = "False"

        return result

    return valid_mock_response()


mock_llm_invalid_then_valid.call_count = 0


def mock_llm_always_invalid(prompt):

    mock_llm_always_invalid.call_count += 1

    result = valid_mock_response()

    result["Eligible_For_Vaccine"] = "Wrong type"

    return result


mock_llm_always_invalid.call_count = 0


# ==================================================
# FR-4.1 TESTS
# ==================================================

def test_valid_schema():

    response = VaccineSafetyResponse(
        **valid_mock_response()
    )

    assert isinstance(response, VaccineSafetyResponse)

    print("\nFR-4.1 VALID DATA TEST: PASSED")


def test_missing_field():

    data = valid_mock_response()

    del data["Disclaimer"]

    try:

        VaccineSafetyResponse(**data)

    except ValidationError:

        print("FR-4.1 MISSING FIELD TEST: PASSED")

    else:

        raise AssertionError("Missing field was not detected.")


def test_wrong_type():

    data = valid_mock_response()

    data["Eligible_For_Vaccine"] = "False"

    try:

        VaccineSafetyResponse(**data)

    except ValidationError:

        print("FR-4.1 WRONG TYPE TEST: PASSED")

    else:

        raise AssertionError("Wrong type was not detected.")


def test_extra_field():

    data = valid_mock_response()

    data["Extra_Field"] = "Not allowed"

    try:

        VaccineSafetyResponse(**data)

    except ValidationError:

        print("FR-4.1 EXTRA FIELD TEST: PASSED")

    else:

        raise AssertionError("Extra field was not rejected.")


# ==================================================
# FR-4.2 TEST
# ==================================================

def test_prompt_construction():

    module1_output = {
        "predicted_class": "Example risk category",
        "model_name": "Example classifier"
    }

    module3_chunks = [
        "Patient information should be recorded accurately.",
        "Suspected adverse reactions should be documented."
    ]

    prompt = construct_llm_prompt(
        module1_output,
        module3_chunks
    )

    assert "Example risk category" in prompt
    assert "Patient information should be recorded accurately." in prompt
    assert REQUIRED_DISCLAIMER in prompt

    print("\nFR-4.2 PROMPT CONSTRUCTION TEST: PASSED")


# ==================================================
# FR-4.3 TESTS
# ==================================================

def test_retry_success():

    mock_llm_invalid_then_valid.call_count = 0

    response = generate_validated_response(
        "Example test prompt",
        mock_llm_invalid_then_valid
    )

    assert mock_llm_invalid_then_valid.call_count == 2

    assert isinstance(response, VaccineSafetyResponse)

    print("\nFR-4.3 RETRY SUCCESS TEST: PASSED")


def test_retry_failure():

    mock_llm_always_invalid.call_count = 0

    try:

        generate_validated_response(
            "Example test prompt",
            mock_llm_always_invalid
        )

    except LLMResponseValidationError:

        assert mock_llm_always_invalid.call_count == 2

        print("\nFR-4.3 FINAL ERROR TEST: PASSED")

    else:

        raise AssertionError("Expected final error was not raised.")


# ==================================================
# FR-4.4 TEST
# ==================================================

def test_dose_safety_rule():

    retrieved_chunks = [
        "Maximum safe dose for adult profile is 0.5 mg."
    ]

    response = VaccineSafetyResponse(
        Eligible_For_Vaccine=True,
        Recommended_Dose_mg=0.8,
        Reasoning_Steps=[
            "Example candidate response."
        ],
        FDA_Safety_Warnings_Cited=[],
        Disclaimer=REQUIRED_DISCLAIMER
    )

    updated_response = apply_dose_safety_rule(
        response,
        retrieved_chunks,
        "adult profile"
    )

    assert updated_response.Eligible_For_Vaccine is False

    assert updated_response.Recommended_Dose_mg == 0.8

    print("\nFR-4.4 DOSE SAFETY TEST: PASSED")


# ==================================================
# FR-4.5 TEST
# ==================================================

def test_five_reports_have_disclaimer():

    for index in range(5):

        response = VaccineSafetyResponse(
            **valid_mock_response()
        )

        report = generate_report(response)

        assert "Disclaimer" in report

        assert report["Disclaimer"].strip() != ""

        assert report["Disclaimer"] == REQUIRED_DISCLAIMER

    print("\nFR-4.5 FIVE REPORT DISCLAIMER TEST: PASSED")


# ==================================================
# FR-4.6 TEST
# ==================================================

def test_report_persistence():

    print("\nTesting FR-4.6 report persistence...")

    # Create a validated sample response
    response = VaccineSafetyResponse(
        **valid_mock_response()
    )

    # Save the report
    json_path, markdown_path = save_report(
        response,
        "test_report_001"
    )

    # Verify both files exist
    assert json_path.exists()

    assert markdown_path.exists()

    # Verify both files have content
    assert json_path.stat().st_size > 0

    assert markdown_path.stat().st_size > 0

    # Read JSON and verify its contents
    with open(json_path, "r", encoding="utf-8") as file:

        saved_json = json.load(file)

    assert saved_json["Disclaimer"] == REQUIRED_DISCLAIMER

    assert "Eligible_For_Vaccine" in saved_json

    # Read Markdown and verify its contents
    with open(
        markdown_path,
        "r",
        encoding="utf-8"
    ) as file:

        saved_markdown = file.read()

    assert "# Vaccine Safety Report" in saved_markdown

    assert "## Disclaimer" in saved_markdown

    assert REQUIRED_DISCLAIMER in saved_markdown

    # Verify matching filenames
    assert json_path.stem == markdown_path.stem

    print("\nFR-4.6 JSON AND MARKDOWN TEST: PASSED")

    print("JSON:", json_path.name)

    print("Markdown:", markdown_path.name)


# ==================================================
# RUN ALL TESTS
# ==================================================

def run_tests():

    print("\n======================================")
    print("STARTING MODULE 4 TESTS")
    print("======================================")

    test_valid_schema()
    test_missing_field()
    test_wrong_type()
    test_extra_field()

    test_prompt_construction()

    test_retry_success()
    test_retry_failure()

    test_dose_safety_rule()

    test_five_reports_have_disclaimer()

    test_report_persistence()

    print("\n======================================")
    print("ALL FR-4.1 TO FR-4.6 TESTS PASSED!")
    print("======================================")


if __name__ == "__main__":

    run_tests()
