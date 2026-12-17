
import pandas as pd
import json

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)


URGENCY_ORDER = {
    "urgent": 0,
    "normal": 1,
    "low": 2
}

RISK_ORDER = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}


def find_feature_table():
    feature_path = OUTPUTS / "subscriber_features.csv"

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Feature table not found: {feature_path}"
        )

    return feature_path


def subscriber_churn_rate(queue_df):

    distinct = queue_df.drop_duplicates(
        subset="subscriber_id"
    )

    return float(distinct["churned"].mean())


def main():

    # Read source data
    extractions = pd.read_csv(
        OUTPUTS / "extraction_results.csv"
    )

    tickets = pd.read_csv(
        DATA / "clean" / "tickets.csv"
    )

    churn_scores = pd.read_csv(
        OUTPUTS / "churn_scores.csv"
    )

    feature_path = find_feature_table()

    features = pd.read_csv(feature_path)

    # Keep only accepted extractions
    accepted = extractions[
        extractions["status"] == "accepted"
    ].copy()

    # Attach ticket details
    merged = accepted.merge(
        tickets[
            ["ticket_id", "subscriber_id", "created_at"]
        ],
        on="ticket_id",
        how="inner"
    )

    # Attach subscriber risk and churn probability
    merged = merged.merge(
        churn_scores[
            ["subscriber_id", "risk_band", "churn_probability"]
        ],
        on="subscriber_id",
        how="left"
    )

    # Attach actual churn outcome
    merged = merged.merge(
        features[
            ["subscriber_id", "churned"]
        ],
        on="subscriber_id",
        how="left"
    )

    # Validate required values
    if merged["churned"].isna().any():
        raise ValueError(
            "Some subscribers have no churned value in the feature table."
        )

    if merged["risk_band"].isna().any():
        raise ValueError(
            "Some subscribers have no risk_band."
        )

    # Create urgency sorting key
    merged["urgency_order"] = (
        merged["urgency"].str.lower().map(URGENCY_ORDER)
    )

    merged["risk_order"] = (
        merged["risk_band"].map(RISK_ORDER)
    )

    if merged["urgency_order"].isna().any():
        raise ValueError("Unknown urgency value found.")

    if merged["risk_order"].isna().any():
        raise ValueError("Unknown risk_band value found.")

    # Queue 1: urgency only
    urgency_queue = merged.sort_values(
        by=[
            "urgency_order",
            "created_at",
            "ticket_id"
        ],
        ascending=True
    ).head(25).copy()

    # Queue 2: urgency plus risk
    risk_queue = merged.sort_values(
        by=[
            "urgency_order",
            "risk_order",
            "created_at",
            "ticket_id"
        ],
        ascending=True
    ).head(25).copy()

    # Save risk-aware queue
    priority_output = risk_queue[
        [
            "ticket_id",
            "subscriber_id",
            "urgency",
            "issue_type",
            "risk_band",
            "churn_probability"
        ]
    ]

    priority_output.to_csv(
        OUTPUTS / "priority_queue.csv",
        index=False
    )

    # Base churn rate
    base_churn_rate = float(features["churned"].mean())

    # Queue churn rates
    urgency_churn_rate = subscriber_churn_rate(
        urgency_queue
    )

    risk_churn_rate = subscriber_churn_rate(
        risk_queue
    )

    # Count low-risk tickets in urgency-only queue
    urgency_low_band = int(
        (urgency_queue["risk_band"] == "Low").sum()
    )

    # Lift
    risk_lift = (
        risk_churn_rate / base_churn_rate
        if base_churn_rate > 0
        else None
    )

    evaluation = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": int(
            urgency_queue["subscriber_id"].nunique()
        ),
        "urgency_only_churn_rate": urgency_churn_rate,
        "risk_aware_distinct_subscribers": int(
            risk_queue["subscriber_id"].nunique()
        ),
        "risk_aware_churn_rate": risk_churn_rate,
        "risk_aware_lift": risk_lift,
        "urgency_only_low_band_tickets": urgency_low_band
    }

    with open(
        OUTPUTS / "queue_evaluation.json",
        "w"
    ) as f:
        json.dump(evaluation, f, indent=4)

    print("Feature table:", feature_path)

    print("\nRisk-aware priority queue:")
    print(priority_output.to_string(index=False))

    print("\nQueue evaluation:")
    print(json.dumps(evaluation, indent=4))


if __name__ == "__main__":
    main()