
import json
import urllib.request
import urllib.error


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:1b"


# Tell Ollama the exact structure and data types required.
RESPONSE_FORMAT = {
    "type": "object",
    "properties": {
        "Eligible_For_Vaccine": {
            "type": "boolean"
        },
        "Recommended_Dose_mg": {
            "type": "number"
        },
        "Reasoning_Steps": {
            "type": "array",
            "items": {"type": "string"}
        },
        "FDA_Safety_Warnings_Cited": {
            "type": "array",
            "items": {"type": "string"}
        },
        "Disclaimer": {
            "type": "string"
        }
    },
    "required": [
        "Eligible_For_Vaccine",
        "Recommended_Dose_mg",
        "Reasoning_Steps",
        "FDA_Safety_Warnings_Cited",
        "Disclaimer"
    ],
    "additionalProperties": False
}


def generate_llm_response(prompt):

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    complete_prompt = prompt + """

IMPORTANT OUTPUT RULES:

Return exactly one valid JSON object.

Use these exact field names and types:

1. Eligible_For_Vaccine: boolean (true or false)
2. Recommended_Dose_mg: number (example: 0.0)
3. Reasoning_Steps: array of strings
4. FDA_Safety_Warnings_Cited: array of strings
5. Disclaimer: string

NEVER use true or false for an array field.

If there are no cited warnings, return an empty array:
"FDA_Safety_Warnings_Cited": []

Example structure only:

{
    "Eligible_For_Vaccine": false,
    "Recommended_Dose_mg": 0.0,
    "Reasoning_Steps": ["Educational demonstration"],
    "FDA_Safety_Warnings_Cited": [],
    "Disclaimer": "This is an educational prototype only. It is not medical advice and must not be used to make real-world vaccination or dosage decisions. Consult a qualified healthcare professional."
}

The example is for structure only. Do not invent clinical facts.
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": complete_prompt,
        "format": RESPONSE_FORMAT,
        "stream": False
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        generated_text = result.get("response")

        if not generated_text:
            raise ValueError("Ollama returned an empty response.")

        return generated_text

    except urllib.error.URLError as error:
        raise ConnectionError(
            "Could not connect to Ollama. "
            "Make sure Ollama is running."
        ) from error


if __name__ == "__main__":

    test_prompt = """
    Return an educational demonstration JSON response
    using all five required fields.
    """

    try:
        result = generate_llm_response(test_prompt)

        print("\nOllama Response:")
        print(result)

        # Check whether the response is valid JSON.
        parsed_result = json.loads(result)

        print("\nJSON parsing successful!")
        print("Returned fields:", list(parsed_result.keys()))

    except Exception as error:
        print("\nOllama connection or response failed:")
        print(error)
