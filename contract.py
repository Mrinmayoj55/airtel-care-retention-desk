import pandas
import json

contract = {
    "reasoning": {
        "type": "string",
        "description": "One sentence"
    },
    "customer_name": {
        "type": ["string", "null"]
    },
    "product": {
        "type": ["string", "null"]
    },
    "issue_type": {
        "type": "string",
        "allowed_values": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed_values": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": ["number", "null"]
    }
}
def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())

def build_prompt(text, feedback=""):
    instruction = "Write only valid JSON following this contract"
    contract_text = json.dumps(contract)

    prompt = instruction + "\n" + contract_text
    if feedback:
        prompt = prompt + "\n" + feedback

    prompt = prompt + "\nMESSAGE: " + clean_for_prompt(text)
    return prompt

def parse(raw):
    try:
        result = json.loads(raw)

    except json.JSONDecodeError:
        raise ValueError("Invalid JSON response")

    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON onject")

    return result

def check(result):
    problems = []

    for key in contract:
        if key not in result:
            problems.append(f"Missing key: {key}")
            continue

        value = result[key]
        rule = contract[key]
        expected_type = rule["type"]

        if expected_type == "string":
            if not isinstance(value, str):
                problems.append(f"{key} must be a string")

        elif expected_type == "boolean":
            if not isinstance(value, bool):
                problems.append(f"{key} must be a boolean")

        elif expected_type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{key} must be a number")

        elif expected_type == ["string", "null"]:
            if value is not None and not isinstance(value, str):
                problems.append(f"{key} must be a string or null")

        elif expected_type == ["number", "null"]:
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                problems.append(f"{key} must be a number or null")

        if "allowed_values" in rule:
            if value not in rule["allowed_values"]:
                problems.append(
                    f"{key} must be one of {rule['allowed_values']}"
                )

    return problems