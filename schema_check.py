
import pandas as pd
from pathlib import Path
from collections import Counter


# --------------------------------------------------
# 1. SCHEMA DEFINITION
# --------------------------------------------------

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04",
                    "P05", "P06", "P07", "P08"]
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"]
    },
    "tenure_months": {
        "type": "int", "required": True, "min": 1, "max": 72
    },
    "monthly_charges_inr": {
        "type": "float", "required": True, "min": 1, "max": 3000
    },
    "support_calls_30d": {
        "type": "int", "required": True, "min": 0, "max": 20
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    }
}


# --------------------------------------------------
# 2. SAFE CONVERSION FUNCTIONS
# --------------------------------------------------

def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


# --------------------------------------------------
# 3. VALIDATE ONE SUBSCRIBER RECORD
# --------------------------------------------------

def validate_record(record, schema):

    violations = []

    for field, rules in schema.items():

        value = record.get(field)

        # Check required field
        if rules.get("required"):
            if value is None or str(value).strip() in [
                "", "NA", "null", "None"
            ]:
                violations.append((field, "required"))
                continue

        # Check data type
        expected_type = rules.get("type")

        if expected_type == "int":
            converted_value = safe_int(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

            value = converted_value

        elif expected_type == "float":
            converted_value = safe_float(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

            value = converted_value

        elif expected_type == "str":
            if not isinstance(value, str):
                violations.append((field, "type"))
                continue

        # Check minimum
        if "min" in rules:
            if value < rules["min"]:
                violations.append((field, "min"))

        # Check maximum
        if "max" in rules:
            if value > rules["max"]:
                violations.append((field, "max"))

        # Check allowed values
        if "allowed" in rules:
            if value not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations


# --------------------------------------------------
# 4. VALIDATE ALL RECORDS IN A DATASET
# --------------------------------------------------

def validate_dataset(df, stage, schema):

    violation_counts = Counter()
    rows_with_any_violation = 0

    records = df.to_dict(orient="records")

    for record in records:

        violations = validate_record(record, schema)

        if violations:
            rows_with_any_violation += 1

        for field, rule in violations:
            violation_counts[(field, rule)] += 1

    report_rows = []

    for (field, rule), count in violation_counts.items():

        report_rows.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": count
        })

    return report_rows, rows_with_any_violation



# --------------------------------------------------
# 5. READ RAW SUBSCRIBER DATA
# --------------------------------------------------

raw_df = pd.read_csv(
    Path("data") / "raw_subscribers.csv",
    dtype=str,
    keep_default_na=False
)


# --------------------------------------------------
# 6. VALIDATE RAW RECORDS
# --------------------------------------------------

raw_report, raw_rows_with_violations = validate_dataset(
    raw_df, "raw", SCHEMA
)

report_rows = raw_report.copy()

report_rows.append({
    "stage": "raw",
    "field": "ALL",
    "rule": "rows_with_any_violation",
    "violations": raw_rows_with_violations
})


# --------------------------------------------------
# 7. CHECK WHETHER CLEANED DATA EXISTS
# --------------------------------------------------

clean_path = Path("data") / "clean" / "subscribers.csv"

if clean_path.exists():

    clean_df = pd.read_csv(
        clean_path,
        dtype=str,
        keep_default_na=False
    )

    clean_report, clean_rows_with_violations = validate_dataset(
        clean_df, "clean", SCHEMA
    )

    report_rows.extend(clean_report)

    report_rows.append({
        "stage": "clean",
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": clean_rows_with_violations
    })

    print("Clean subscriber records:", len(clean_df))
    print("Clean rows with violations:", clean_rows_with_violations)

else:
    print("Clean subscriber file not found.")
    print("Raw validation completed. Run again after completing A5.")


# --------------------------------------------------
# 8. SAVE VALIDATION REPORT
# --------------------------------------------------

report_df = pd.DataFrame(
    report_rows,
    columns=["stage", "field", "rule", "violations"]
)

Path("outputs").mkdir(parents=True, exist_ok=True)

report_df.to_csv(
    Path("outputs") / "validation_report.csv",
    index=False
)


# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\nRaw subscriber records:", len(raw_df))
print("Raw rows with violations:", raw_rows_with_violations)

print("\nValidation report:")
print(report_df)

print("\nReport saved to outputs/validation_report.csv")
