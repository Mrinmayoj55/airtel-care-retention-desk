import sqlite3
import pandas as pd
from pathlib import Path

# Define project paths
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "care.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"

# Create database connection
conn = sqlite3.connect(DB_PATH)

# Enable foreign key enforcement
conn.execute("PRAGMA foreign_keys = ON")

print("Database connected successfully!")

# Read the SQL schema file
with open(SCHEMA_PATH, "r") as file:
    schema = file.read()

# Execute all CREATE TABLE statements
conn.executescript(schema)

# Save database changes
conn.commit()

print("All five tables created successfully!")


# Verify tables in the database
cursor = conn.cursor()

cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    AND name NOT LIKE 'sqlite_%'
    ORDER BY name
""")

tables = cursor.fetchall()

print("Tables created:")
for table in tables:
    print(table[0])




plans_df = pd.read_csv(BASE_DIR/ "data"/"plans.csv")
plans_df.to_sql(name = "plans",con = conn, if_exists="append", index=False )
print("Plans loaded :", len(plans_df))

agents_df = pd.read_csv(BASE_DIR/"data"/"agents.csv")
agents_df.to_sql(name="agents", con= conn, if_exists="append", index=False)
print("Agents loaded:", len(agents_df))

subscribers_df = pd.read_csv(
    BASE_DIR / "data" / "clean" / "subscribers.csv"
)
subscribers_df["autopay"] = subscribers_df["autopay"].map({"Yes": 1, "No": 0})
subscriber_columns = [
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
    "billing_mismatch",
    "signup_date_invalid"
]

subscribers_df = subscribers_df[subscriber_columns]

subscribers_df.to_sql(name="subscribers", con=conn, if_exists="append", index=False)
print("Subscribers loaded:", len(subscribers_df))

tickets_df = pd.read_csv(BASE_DIR/"data"/ "clean"/ "tickets.csv")
tickets_df.to_sql(name= "tickets", con=conn, if_exists="append", index=False)
print("Tickets loaded:", len(tickets_df))

usage_df = pd.read_csv(BASE_DIR/"data"/"clean"/ "monthly_usage.csv")
usage_df.to_sql(name="monthly_usage",con=conn,if_exists="append",index=False)
print("Monthly Usage loaded:", len(usage_df))


# ==========================================
# DATABASE CONSTRAINT TESTING
# ==========================================

test_results = []

# Get an existing valid plan ID
valid_plan = conn.execute(
    "SELECT plan_id FROM plans LIMIT 1"
).fetchone()[0]

# Get an existing phone number
existing_phone = conn.execute(
    "SELECT phone FROM subscribers LIMIT 1"
).fetchone()[0]

# Get an existing agent ID
valid_agent = conn.execute(
    "SELECT agent_id FROM agents LIMIT 1"
).fetchone()[0]

# Generate a phone number not already in use
def get_unused_phone():
    phone = 9999999999

    while conn.execute(
        "SELECT 1 FROM subscribers WHERE phone = ?",
        (str(phone),)
    ).fetchone():
        phone -= 1

    return str(phone)


# Common subscriber INSERT statement
subscriber_sql = """
INSERT INTO subscribers (
    subscriber_id,
    name,
    phone,
    city,
    plan_id,
    contract,
    tenure_months,
    monthly_charges_inr,
    autopay,
    signup_date,
    cancellation_reason,
    retention_offer_declined,
    churned,
    billing_mismatch,
    signup_date_invalid
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


# Helper function for the five expected failures
def run_failed_test(test_name, sql, values):

    try:
        conn.execute(sql, values)

        test_results.append({
            "test": test_name,
            "raised": False,
            "message": "No IntegrityError raised"
        })

    except sqlite3.IntegrityError as e:

        test_results.append({
            "test": test_name,
            "raised": True,
            "message": str(e)
        })

    finally:
        conn.rollback()


# ------------------------------------------
# TEST 1: Unknown plan ID P99
# ------------------------------------------

run_failed_test(
    "fk_unknown_plan",
    subscriber_sql,
    (
        "TEST_FK_PLAN",
        "Test User",
        get_unused_phone(),
        "Delhi",
        "P99",
        "month-to-month",
        1,
        299.0,
        1,
        None,
        None,
        0,
        0,
        0,
        0
    )
)


# ------------------------------------------
# TEST 2: Duplicate subscriber ID S0001
# ------------------------------------------

run_failed_test(
    "pk_duplicate",
    subscriber_sql,
    (
        "S0001",
        "Duplicate User",
        get_unused_phone(),
        "Delhi",
        valid_plan,
        "month-to-month",
        1,
        299.0,
        1,
        None,
        None,
        0,
        0,
        0,
        0
    )
)


# ------------------------------------------
# TEST 3: Reuse an existing phone number
# ------------------------------------------

run_failed_test(
    "unique_phone",
    subscriber_sql,
    (
        "TEST_UNIQUE_PHONE",
        "Duplicate Phone User",
        existing_phone,
        "Delhi",
        valid_plan,
        "month-to-month",
        1,
        299.0,
        1,
        None,
        None,
        0,
        0,
        0,
        0
    )
)


# ------------------------------------------
# TEST 4: NULL subscriber name
# ------------------------------------------

run_failed_test(
    "not_null_name",
    subscriber_sql,
    (
        "TEST_NULL_NAME",
        None,
        get_unused_phone(),
        "Delhi",
        valid_plan,
        "month-to-month",
        1,
        299.0,
        1,
        None,
        None,
        0,
        0,
        0,
        0
    )
)


# ------------------------------------------
# TEST 5: Ticket for unknown subscriber S9999
# ------------------------------------------

ticket_sql = """
INSERT INTO tickets (
    ticket_id,
    subscriber_id,
    created_at,
    category,
    channel,
    priority,
    city,
    agent_id,
    resolution_hours,
    text
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

run_failed_test(
    "fk_unknown_subscriber",
    ticket_sql,
    (
        "TEST_TICKET_FK",
        "S9999",
        "2026-01-01 10:00:00",
        "billing",
        "app",
        "low",
        "Delhi",
        valid_agent,
        None,
        "Test ticket"
    )
)


# ------------------------------------------
# TEST 6: Check default values
# ------------------------------------------

try:

    conn.execute(
        subscriber_sql,
        (
            "TEST_DEFAULTS",
            "Default Test User",
            get_unused_phone(),
            "Delhi",
            valid_plan,
            "month-to-month",
            1,
            299.0,
            1,
            None,
            None,
            0,
            0,
            0,
            0
        )
    )

    defaults = conn.execute(
        """
        SELECT country, support_calls_30d
        FROM subscribers
        WHERE subscriber_id = ?
        """,
        ("TEST_DEFAULTS",)
    ).fetchone()

    message = (
        f"country={defaults[0]};"
        f"support_calls_30d={defaults[1]}"
    )

    test_results.append({
        "test": "defaults",
        "raised": False,
        "message": message
    })

except sqlite3.IntegrityError as e:

    test_results.append({
        "test": "defaults",
        "raised": True,
        "message": str(e)
    })

finally:
    conn.rollback()


# ------------------------------------------
# SAVE TEST RESULTS
# ------------------------------------------

constraint_df = pd.DataFrame(
    test_results,
    columns=["test", "raised", "message"]
)

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

constraint_df.to_csv(
    OUTPUT_DIR / "constraint_tests.csv",
    index=False
)

print("\nConstraint test results:")
print(constraint_df)

print("\nconstraint_tests.csv created successfully!")


conn.close()