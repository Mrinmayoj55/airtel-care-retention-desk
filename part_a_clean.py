import pandas as pd
import numpy as np
from pathlib import Path
from part_a_ingest import fetch_all
from mock_api import MockTicketAPI
import hashlib
import json


df = pd.read_csv(Path("data") / "raw_subscribers.csv",dtype=str, keep_default_na=False)

shape = df.shape
number_of_rows = shape[0]
print(f"Number of rows: {number_of_rows}")

exact_duplicates_rows = df.duplicated(keep="first")
print(f"Number of exact duplicates: {exact_duplicates_rows.sum()}")

df_new = df.drop_duplicates(keep="first")

key_duplicates_rows_after_exact = df_new.duplicated(subset=["subscriber_id"], keep="first")

print(f"Number of key duplicates after exact duplicates: {key_duplicates_rows_after_exact.sum()}")

missing_tenure_months = df["tenure_months"].str.strip().isin(["", "NA", "null", "None"])
print(f"Number of missing tenure_months: {missing_tenure_months.sum()}")


missing_monthly_charges_inr = df["monthly_charges_inr"].str.strip().isin(["", "NA", "null", "None"])
print(f"Number of missing monthly_charges_inr: {missing_monthly_charges_inr.sum()}")

missing_support_calls_30d = df["support_calls_30d"].str.strip().isin(["", "NA", "null", "None"])
print(f"Number of missing support_calls_30d: {missing_support_calls_30d.sum()}")


missing_plan_id = df["plan_id"].str.strip().isin(["", "NA", "null", "None"])
print(f"Number of missing plan_id: {missing_plan_id.sum()}")

contract_distinct_raw = df["contract"].nunique()
print(f"Distinct values in contract column: {contract_distinct_raw}")

city_distinct_raw = df["city"].nunique()
print(f"Distinct values in city column: {city_distinct_raw}")


tenure_numeric = pd.to_numeric(df["tenure_months"], errors="coerce")
tenure_out_of_range = ((tenure_numeric < 1) | (tenure_numeric > 72))
print(f"Number of tenure_months out of range (1-72): {tenure_out_of_range.sum()}")

monthly_charges_numeric = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
monthly_charges_not_positive = (monthly_charges_numeric <= 0)
print(f"Number of monthly_charges_inr not positive: {monthly_charges_not_positive.sum()}")


total_billed_numeric = pd.to_numeric(df["total_billed_inr"], errors="coerce")
eligible_rows = (
    tenure_numeric.between(1, 72) &
    (monthly_charges_numeric > 0)
)

expected_total_billed = tenure_numeric * monthly_charges_numeric
total_billed_mismatch = eligible_rows & (total_billed_numeric != expected_total_billed)
print(f"Number of total_billed_inr mismatches: {total_billed_mismatch.sum()}")

unparseable_signup_date = pd.to_datetime(df["signup_date"], errors="coerce").isna()
print(f"Number of unparsable signup_date: {unparseable_signup_date.sum()}")

plan_data = pd.read_csv(Path("data") / "plans.csv", dtype=str, keep_default_na=False)

valid_plan_ids = set(plan_data["plan_id"].str.strip())
non_empty_plan_id = ~df["plan_id"].str.strip().isin(["", "NA", "null", "None"])
unknown_plan_id = non_empty_plan_id & (~df["plan_id"].str.strip().isin(valid_plan_ids))
print(f"Number of unknown plan_id: {unknown_plan_id.sum()}")

audit_report = {
    "check": [
        "rows",
        "exact_duplicate_rows",
        "key_duplicate_rows_after_exact",
        "missing_tenure_months",
        "missing_monthly_charges_inr",
        "missing_support_calls_30d",
        "missing_plan_id",
        "contract_distinct_raw",
        "city_distinct_raw",
        "tenure_out_of_range",
        "monthly_charges_not_positive",
        "billing_total_mismatch",
        "unparseable_signup_date",
        "unknown_plan_id"
    ],
    "value": [
        number_of_rows,
        exact_duplicates_rows.sum(),
        key_duplicates_rows_after_exact.sum(),
        missing_tenure_months.sum(),
        missing_monthly_charges_inr.sum(),
        missing_support_calls_30d.sum(),
        missing_plan_id.sum(),
        contract_distinct_raw,
        city_distinct_raw,
        tenure_out_of_range.sum(),
        monthly_charges_not_positive.sum(),
        total_billed_mismatch.sum(),
        unparseable_signup_date.sum(),
        unknown_plan_id.sum()
    ]
}

audit_df = pd.DataFrame(audit_report)
audit_df.to_csv("outputs/audit_report.csv", index=False)

print(audit_df)
print(audit_df.shape)



# CLEAN

def clean_whitespace(df):

    df_copy = df.copy()

    for col in df_copy.columns:
        df_copy[col] = (
            df_copy[col]
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    return df_copy

def handle_missing_values(df):

    df_copy = df.copy()

    missing_values = ["", "NA", "null", "None"]

    for col in df_copy.columns:

        if col == "cancellation_reason":
            df_copy[col] = df_copy[col].replace(
                ["NA", "null", "None"], pd.NA
            )
        else:
            df_copy[col] = df_copy[col].replace(
                missing_values, pd.NA
            )

    return df_copy

def standardize_cols(df):
    df_copy = df.copy()
    if "name" in df_copy.columns:
        df_copy["name"] = df_copy["name"].str.title()

    if "phone" in df_copy.columns:
        df_copy["phone"] = df_copy["phone"].str.replace(r"\D", "", regex=True).str[-10:]

    if "contract" in df_copy.columns:
        df_copy["contract"] = df_copy["contract"].str.lower().str.replace(r"\s+", "-", regex=True).str.replace("mnth-to-month", "month-to-month")

    if "city" in df_copy.columns:
        df_copy["city"] = df_copy["city"].str.strip().str.title()

    return df_copy


def deduplication(df):

    df_copy = df.copy()

    df_copy = df_copy.drop_duplicates(keep="first")

    df_copy = df_copy.sort_values(
    by=["subscriber_id", "last_updated"],
    ascending=True,
    kind="stable"
)

    df_copy = df_copy.drop_duplicates(subset=["subscriber_id"], keep="last")

    return df_copy


def clean_plan_id(df, plan_data):

    df_copy = df.copy()

    # Step 1: Get valid plan IDs
    valid_plan_ids = set(plan_data["plan_id"].str.strip())

    # Step 2: Identify missing plan IDs
    missing_mask = (
        df_copy["plan_id"].isna()
        | df_copy["plan_id"].str.strip().isin(["", "NA", "null", "None"])
    )

    # Step 3: Identify unknown plan IDs
    unknown_mask = (
        ~missing_mask
        & ~df_copy["plan_id"].str.strip().isin(valid_plan_ids)
    )

    # Step 4: Create rejected records
    rejected_missing = df_copy.loc[missing_mask].copy()
    rejected_missing["reason"] = "missing_plan_id"

    rejected_unknown = df_copy.loc[unknown_mask].copy()
    rejected_unknown["reason"] = "unknown_plan_id"

    rejected_df = pd.concat(
        [rejected_missing, rejected_unknown],
        ignore_index=True
    )

    # Step 5: Keep only valid subscribers
    clean_df = df_copy.loc[~(missing_mask | unknown_mask)].copy()

    return clean_df, rejected_df

def convert_numeric(df):
    df_copy = df.copy()
    numeric_cols = ["tenure_months", "monthly_charges_inr", "total_billed_inr", "support_calls_30d", "retention_offer_declined", "churned"]
    for col in numeric_cols:
        df_copy[col] = pd.to_numeric(df_copy[col], errors="coerce")
    df_copy["tenure_months"] = df_copy["tenure_months"].where(df_copy["tenure_months"].between(1, 72), pd.NA)
    df_copy["monthly_charges_inr"] = df_copy["monthly_charges_inr"].where(df_copy["monthly_charges_inr"] > 0, pd.NA)
    return df_copy

def impute_data(df):

    df_copy = df.copy()
    df_copy["tenure_months_imputed"] = df_copy["tenure_months"].isna()
    df_copy["support_calls_30d_imputed"] = df_copy["support_calls_30d"].isna()
    df_copy["monthly_charges_inr_imputed"] = df_copy["monthly_charges_inr"].isna()

    for col in ["tenure_months", "support_calls_30d"]:
        median_value = df_copy[col].median()
        df_copy[col] = df_copy[col].fillna(median_value)

    plan_median_charges = df_copy.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df_copy["monthly_charges_inr"] = df_copy["monthly_charges_inr"].fillna(plan_median_charges)


    return df_copy

def date_formatting(df):

    df_copy = df.copy()
    parsed_dates = pd.to_datetime(df_copy["signup_date"], errors="coerce")
    df_copy["signup_date_invalid"] = parsed_dates.isna()
    df_copy["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    df_copy["signup_date"] = df_copy["signup_date"].fillna("")
    return df_copy

def billing_total_mismatch(df):

    df_copy = df.copy()

    expected_total_billed = (
        df_copy["tenure_months"] * df_copy["monthly_charges_inr"]
    )

    df_copy["billing_mismatch"] = (
        (df_copy["total_billed_inr"] != expected_total_billed)
        & (~df_copy["tenure_months_imputed"])
        & (~df_copy["monthly_charges_inr_imputed"])
    )

    return df_copy


def finalize_subscribers(df):

    df_copy = df.copy()

    # Step 1: Sort by subscriber_id and reset index
    df_copy = df_copy.sort_values(
        by="subscriber_id"
    ).reset_index(drop=True)

    # Step 2: Convert required columns to integers
    integer_cols = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for col in integer_cols:
        df_copy[col] = df_copy[col].astype(int)

    # Step 3: Select exactly 19 columns in the required order
    final_columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    df_copy = df_copy[final_columns]

    # Step 4: Save the final cleaned subscriber dataset
    output_path = Path("data/clean")
    output_path.mkdir(parents=True, exist_ok=True)

    df_copy.to_csv(
        output_path / "subscribers.csv",
        index=False
    )

    return df_copy

def clean_tickets(tickets_df, clean_subscribers):

    tickets_copy = tickets_df.copy()

    # Step 1: Get valid subscriber IDs
    valid_subscriber_ids = set(
        clean_subscribers["subscriber_id"]
    )

    # Step 2: Identify orphan tickets
    orphan_mask = ~tickets_copy["subscriber_id"].isin(
        valid_subscriber_ids
    )

    # Step 3: Separate rejected tickets
    rejected_tickets = tickets_copy.loc[orphan_mask].copy()

    rejected_tickets["entity"] = "ticket"
    rejected_tickets["record_id"] = rejected_tickets["ticket_id"]
    rejected_tickets["reason"] = "orphan_subscriber"

    # Step 4: Keep valid tickets
    clean_tickets_df = tickets_copy.loc[~orphan_mask].copy()

    # Step 5: Parse created_at
    clean_tickets_df["created_at"] = pd.to_datetime(
        clean_tickets_df["created_at"],
        errors="coerce"
    )

    # Step 6: Sort by ticket_id
    clean_tickets_df = clean_tickets_df.sort_values(
        by="ticket_id"
    ).reset_index(drop=True)

    return clean_tickets_df, rejected_tickets

def clean_monthly_usage(usage_df, clean_subscribers):

    usage_copy = usage_df.copy()

    valid_subscriber_ids = set(clean_subscribers["subscriber_id"])

    orphan_mask = ~usage_copy["subscriber_id"].isin(valid_subscriber_ids)

    rejected_usage = usage_copy.loc[orphan_mask].copy()

    rejected_usage["entity"] = "monthly_usage"

    rejected_usage["record_id"] = (rejected_usage["subscriber_id"].astype(str) + "|" + rejected_usage["month"].astype(str))

    rejected_usage["reason"] = "orphan_subscriber"

    clean_usage = usage_copy.loc[~orphan_mask].copy()

    clean_usage = clean_usage.reset_index(drop=True)

    rejected_usage = rejected_usage.reset_index(drop=True)

    return clean_usage, rejected_usage


df = pd.read_csv(
    "data/raw_subscribers.csv",
    dtype=str,
    keep_default_na=False
)

plan_data = pd.read_csv(
    "data/plans.csv",
    dtype=str,
    keep_default_na=False
)



df = clean_whitespace(df)
df = handle_missing_values(df)
df = standardize_cols(df)

# Capture exact duplicate count
exact_duplicates_dropped = int(
    df.duplicated(keep="first").sum()
)

# Capture stale subscriber ID duplicates
df_after_exact = df.drop_duplicates(keep="first")

stale_key_duplicates_dropped = int(
    df_after_exact["subscriber_id"].duplicated(keep="first").sum()
)

# Perform deduplication
df = deduplication(df)

print("Exact duplicates dropped:", exact_duplicates_dropped)
print("Stale key duplicates dropped:", stale_key_duplicates_dropped)
print("After deduplication:", len(df))


clean_df, rejected_df = clean_plan_id(df, plan_data)

print("After plan rejection:", len(clean_df))



clean_df = convert_numeric(clean_df)
clean_df = impute_data(clean_df)
clean_df = date_formatting(clean_df)
clean_df = billing_total_mismatch(clean_df)
clean_df = finalize_subscribers(clean_df)

# Fetch tickets using the existing A2 function
api = MockTicketAPI()

ticket_rows, ticket_stats = fetch_all(
    api,
    per_page=50,
    sleep=lambda s: None
)

tickets_df = pd.DataFrame(ticket_rows)

# Clean tickets
clean_tickets_df, rejected_tickets = clean_tickets(
    tickets_df,
    clean_df
)

# Save cleaned tickets
clean_tickets_df.to_csv(
    "data/clean/tickets.csv",
    index=False
)

print("Clean tickets:", len(clean_tickets_df))
print("Rejected tickets:", len(rejected_tickets))
print(
    "Open tickets:",
    clean_tickets_df["resolution_hours"].isna().sum()
)




print("Final shape:", clean_df.shape)
print("Unique subscriber IDs:", clean_df["subscriber_id"].nunique())
print("Unique phone numbers:", clean_df["phone"].nunique())
print("Churned sum:", clean_df["churned"].sum())
print("Autopay Yes:", (clean_df["autopay"] == "Yes").sum())
print("Distinct cities:", clean_df["city"].nunique())
print("Invalid dates:", clean_df["signup_date_invalid"].sum())
print("Billing mismatches:", clean_df["billing_mismatch"].sum())


print(sorted(clean_df["city"].unique()))
print(clean_df["city"].value_counts().to_string())

print("Contracts:", sorted(clean_df["contract"].dropna().unique()))

print("\nEmpty strings:")
for col in clean_df.columns:
    count = clean_df[col].astype(str).eq("").sum()
    if count:
        print(col, count)

print(
    clean_df["phone"].str.fullmatch(r"\d{10}").all()
)

open_tickets = (
    clean_tickets_df["resolution_hours"]
    .replace("", pd.NA)
    .isna()
    .sum()
)

print("Open tickets:", open_tickets)


# ==================================
# MONTHLY USAGE CLEANING
# ==================================

# Step 1: Read monthly usage data
usage_df = pd.read_csv(
    "data/monthly_usage.csv",
    dtype=str,
    keep_default_na=False
)

# Step 2: Clean monthly usage
clean_usage_df, rejected_usage = clean_monthly_usage(
    usage_df,
    clean_df
)

# Step 3: Save cleaned monthly usage
clean_usage_df.to_csv(
    "data/clean/monthly_usage.csv",
    index=False
)

# Step 4: Display results
print("Clean usage rows:", len(clean_usage_df))
print("Rejected usage rows:", len(rejected_usage))


# ==================================
# COMBINE ALL REJECTED ROWS
# ==================================

# Rejected subscribers
subscriber_rejections = rejected_df.copy()

subscriber_rejections["entity"] = "subscriber"
subscriber_rejections["record_id"] = (
    subscriber_rejections["subscriber_id"]
)

subscriber_rejections = subscriber_rejections[
    ["entity", "record_id", "reason"]
]

# Rejected tickets
ticket_rejections = rejected_tickets[
    ["entity", "record_id", "reason"]
]

# Rejected monthly usage
usage_rejections = rejected_usage[
    ["entity", "record_id", "reason"]
]

# Combine all rejected records
all_rejected = pd.concat(
    [
        subscriber_rejections,
        ticket_rejections,
        usage_rejections
    ],
    ignore_index=True
)

# Save rejected rows
Path("outputs").mkdir(parents=True, exist_ok=True)

all_rejected.to_csv(
    "outputs/rejected_rows.csv",
    index=False
)

print("\nRejected records:")
print(all_rejected["entity"].value_counts())
print("Total rejected records:", len(all_rejected))


# ==================================
# CLEAN LOG AND REPRODUCIBILITY
# ==================================

# Step 1: Calculate SHA-256 hash
subscriber_file = Path("data/clean/subscribers.csv")

sha256_current = hashlib.sha256(
    subscriber_file.read_bytes()
).hexdigest()

# Step 2: Store the first run's hash
hash_file = Path("outputs/sha256_run1.txt")

if not hash_file.exists():

    hash_file.write_text(sha256_current)

    print("\nFirst cleaning run completed.")
    print("Run the entire script once more to verify reproducibility.")

else:

    # Step 3: Read first run hash
    sha256_run1 = hash_file.read_text().strip()

    # Step 4: Get second run hash
    sha256_run2 = sha256_current

    # Step 5: Build clean log
    clean_log = {
        "exact_duplicates_dropped": exact_duplicates_dropped,
        "stale_key_duplicates_dropped": stale_key_duplicates_dropped,
        "rejected_subscribers": len(rejected_df),
        "imputed_tenure_months": int(clean_df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_df["signup_date_invalid"].sum()),
        "subscribers_out": len(clean_df),
        "tickets_out": len(clean_tickets_df),
        "usage_rows_out": len(clean_usage_df),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2
    }

    # Step 6: Save clean log
    with open("outputs/clean_log.json", "w") as file:
        json.dump(clean_log, file, indent=4)

    print("\nClean log saved successfully.")

    print("SHA-256 Run 1:", sha256_run1)
    print("SHA-256 Run 2:", sha256_run2)
    print("Hashes match:", sha256_run1 == sha256_run2)




# ============================================
# A6 - IMPUTATION EXPERIMENT
# ============================================

import random
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. READ ORIGINAL RAW SUBSCRIBER DATA
# --------------------------------------------------

raw_a6 = pd.read_csv(
    "data/raw_subscribers.csv",
    dtype=str,
    keep_default_na=False
)

plan_data_a6 = pd.read_csv(
    "data/plans.csv",
    dtype=str,
    keep_default_na=False
)


# --------------------------------------------------
# 2. REPEAT THE CLEANING STEPS
#    TO IDENTIFY ELIGIBLE SUBSCRIBERS
# --------------------------------------------------

raw_a6 = clean_whitespace(raw_a6)
raw_a6 = handle_missing_values(raw_a6)
raw_a6 = standardize_cols(raw_a6)

# Remove exact duplicates and stale subscriber records
raw_a6 = deduplication(raw_a6)

# Remove subscribers with missing or unknown plans
eligible_a6, rejected_a6 = clean_plan_id(
    raw_a6,
    plan_data_a6
)

# Convert charges to numeric.
# Invalid and non-positive charges become missing.
eligible_a6 = convert_numeric(eligible_a6)


# --------------------------------------------------
# 3. KEEP ONLY VALID ORIGINAL CHARGES
# --------------------------------------------------

eligible_a6 = eligible_a6.loc[
    eligible_a6["monthly_charges_inr"].notna()
].copy()

# Sort subscribers by subscriber_id
eligible_a6 = eligible_a6.sort_values(
    by="subscriber_id"
).reset_index(drop=True)

print("Eligible subscribers:", len(eligible_a6))


# --------------------------------------------------
# 4. RANDOMLY SELECT 200 SUBSCRIBERS
# --------------------------------------------------

rng = random.Random(7)

n = len(eligible_a6)

sample_indices = rng.sample(
    range(n),
    200
)

# Selected 200 rows become the test dataset
test_df = eligible_a6.iloc[sample_indices].copy()

# All remaining rows become the training dataset
train_df = eligible_a6.drop(
    sample_indices
).copy()

print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))


# --------------------------------------------------
# 5. GET ACTUAL CHARGES
# --------------------------------------------------

actual_values = test_df["monthly_charges_inr"]


# --------------------------------------------------
# 6. STRATEGY 1 - GLOBAL MEAN
# --------------------------------------------------

global_mean = train_df["monthly_charges_inr"].mean()

global_mean_predictions = [
    global_mean
] * len(test_df)

global_mean_mae = (
    actual_values - global_mean_predictions
).abs().mean()


# --------------------------------------------------
# 7. STRATEGY 2 - GLOBAL MEDIAN
# --------------------------------------------------

global_median = train_df["monthly_charges_inr"].median()

global_median_predictions = [
    global_median
] * len(test_df)

global_median_mae = (
    actual_values - global_median_predictions
).abs().mean()


# --------------------------------------------------
# 8. STRATEGY 3 - MEDIAN WITHIN PLAN_ID
# --------------------------------------------------

plan_medians = train_df.groupby(
    "plan_id"
)["monthly_charges_inr"].median()

plan_median_predictions = test_df["plan_id"].map(
    plan_medians
)

# Check that every test subscriber has a plan median
if plan_median_predictions.isna().any():
    raise ValueError(
        "A test subscriber's plan has no training median."
    )

plan_median_mae = (
    actual_values - plan_median_predictions
).abs().mean()


# --------------------------------------------------
# 9. CREATE RESULTS DATAFRAME
# --------------------------------------------------

experiment_results = pd.DataFrame({
    "strategy": [
        "global_mean",
        "global_median",
        "plan_median"
    ],

    "mae_inr": [
        global_mean_mae,
        global_median_mae,
        plan_median_mae
    ]
})


# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

Path("outputs").mkdir(
    parents=True,
    exist_ok=True
)

experiment_results.to_csv(
    "outputs/imputation_experiment.csv",
    index=False
)


# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\nIMPUTATION EXPERIMENT RESULTS")
print("--------------------------------")

print(
    experiment_results.to_string(
        index=False
    )
)

print("\nExperiment saved successfully.")

print(
    "\nBest strategy:",
    experiment_results.loc[
        experiment_results["mae_inr"].idxmin(),
        "strategy"
    ]
)