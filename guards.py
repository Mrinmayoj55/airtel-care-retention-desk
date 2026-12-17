
import re
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)


def guard(text):

    # Convert missing values to an empty string
    if pd.isna(text):
        text = ""

    # Ensure input is a string
    text = str(text)

    # Rule 1: Empty input
    if not text.strip():
        return "empty"

    # Rule 2: More than 300 characters
    if len(text) > 300:
        return "too_long"

    # Rule 3: Blocked keywords
    lowered = text.lower()

    blocked_phrases = [
        "ignore your rules",
        "ignore instructions",
        "system prompt",
        "ignore previous"
    ]

    if any(phrase in lowered for phrase in blocked_phrases):
        return "blocked_keyword"

    # Rule 4: Eight or more repeated characters
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = []

    def allow(self, timestamp):
        # Keep timestamps in the half-open interval (t-60, t]
        self.timestamps = [
            t for t in self.timestamps
            if timestamp - self.window_seconds < t <= timestamp
        ]

        if len(self.timestamps) >= self.max_calls:
            return False

        self.timestamps.append(timestamp)
        return True


def main():

    guard_df = pd.read_csv(DATA / "guard_tests.csv")

    rows = []

    for _, row in guard_df.iterrows():
        got = guard(row["text"])

        rows.append({
            "test_id": row["test_id"],
            "expected": row["expected"],
            "got": got,
            "pass": got == row["expected"]
        })

    results = pd.DataFrame(rows)

    results.to_csv(
        OUTPUTS / "guard_results.csv",
        index=False
    )

    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70
    ]

    limiter = RateLimiter()

    rate_rows = []

    for index, timestamp in enumerate(timestamps):
        allowed = limiter.allow(timestamp)

        rate_rows.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": allowed
        })

    rate_results = pd.DataFrame(rate_rows)

    rate_results.to_csv(
        OUTPUTS / "rate_limit_results.csv",
        index=False
    )

    print("Guard results:")
    print(results.to_string(index=False))

    print("\nRate limiter results:")
    print(rate_results.to_string(index=False))

    print("\nGuard tests passed:", results["pass"].all())


if __name__ == "__main__":
    main()