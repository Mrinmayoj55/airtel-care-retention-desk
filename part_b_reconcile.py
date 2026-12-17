
# SQLite ROUND uses half-away-from-zero rounding, whereas
# pandas uses half-to-even rounding. Therefore, some q08
# values can differ by exactly 0.01 between the engines.
# Numeric comparisons use a tolerance of 0.01 + 1e-9.

import pandas as pd
import sqlite3
import duckdb
import numpy as np
import re
import os
import time

conn = sqlite3.connect("data/care.db")

sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")

subscribers = pd.read_sql_query("SELECT * FROM subscribers", conn)
plans = pd.read_sql_query("SELECT * FROM plans", conn)


grouped = subscribers.groupby("plan_id")
subscriber_count = grouped.size()
avg_charges = grouped["monthly_charges_inr"].mean()
churn_rate_pct = grouped["churned"].mean()*100

pandas_q02 = pd.DataFrame({
    "subscribers" : subscriber_count,
     "avg_charges_inr" : avg_charges,
     "churn_rate_pct" : churn_rate_pct
    })

pandas_q02 = pandas_q02.reset_index()


q02_row_count_match = len(sql_q02)== len(pandas_q02)
q02_plan_match = sql_q02["plan_id"].equals(pandas_q02["plan_id"])
q02_subscribers_match = sql_q02["subscribers"].equals(pandas_q02["subscribers"])

avg_match = np.isclose(
    sql_q02["avg_charges_inr"],
    pandas_q02["avg_charges_inr"],
    atol=0.01 + 1e-9,
    rtol=0
).all()

print(avg_match)

churn_match = np.isclose(
    sql_q02["churn_rate_pct"],
    pandas_q02["churn_rate_pct"],
    atol = 0.01 + 1e-9,
    rtol = 0
).all()

print(churn_match)
q02_match = q02_row_count_match and q02_plan_match and q02_subscribers_match and avg_match and churn_match

merged_q03 = pd.merge(plans,subscribers, on="plan_id", how ="left")
pandas_q03 = merged_q03.groupby(["plan_id","plan_name"])["subscriber_id"].count()
pandas_q03 = pandas_q03.reset_index(name="subscribers")

number_of_plans_match = len(sql_q03) == len(pandas_q03)
plan_id_name_match = sql_q03[["plan_id", "plan_name"]].equals(
    pandas_q03[["plan_id", "plan_name"]]
)

subscribers_count_match = sql_q03["subscribers"].equals(pandas_q03["subscribers"])
q03_match = number_of_plans_match and plan_id_name_match and subscribers_count_match

print(number_of_plans_match)
print(plan_id_name_match)
print(subscribers_count_match)

tickets = pd.read_sql_query("SELECT * FROM tickets", conn)

billing_ids = tickets.loc[tickets["category"] == "billing", "subscriber_id"]
router_ids = tickets.loc[tickets["category"]=="router", "subscriber_id"]

print(billing_ids)
print(router_ids)

billing_set = set(billing_ids)
router_set = set(router_ids)

print(len(billing_set))
print(len(router_set))


n_union_all = len(billing_set) + len(router_set)
n_union = len(billing_set.union(router_set))
n_intersect = len(billing_set.intersection(router_set))
n_billing_only = len(billing_set.difference(router_set))

print(n_union_all)
print(n_union)
print(n_intersect)
print(n_billing_only)

pandas_q05 = pd.DataFrame({
    "n_union_all" : n_union_all,
    "n_union" : n_union,
    "n_intersect" : n_intersect,
    "n_billing_only" : n_billing_only
},index=[0])

q05_row_count_match = len(sql_q05) == len(pandas_q05)

q05_values_match = sql_q05.equals(pandas_q05)

q05_match = q05_row_count_match and q05_values_match

print(sql_q05)
print(pandas_q05)
print(q05_row_count_match)
print(q05_values_match)
print(q05_match)


print(sql_q07.head(10))
print(sql_q07.columns.tolist())

pandas_q07 = subscribers[["city","subscriber_id","monthly_charges_inr"]]
pandas_q07 = pandas_q07.sort_values(by=["city","monthly_charges_inr","subscriber_id"],ascending=[True,False,True])
print(pandas_q07.head())
print(pandas_q07.shape)



pandas_q07["row_num"] = pandas_q07.groupby("city").cumcount() + 1


pandas_q07["rnk"] = (
    pandas_q07.groupby("city")["monthly_charges_inr"]
    .rank(method="min", ascending=False)
    .astype(int)
)


pandas_q07["dense_rnk"] = (
    pandas_q07.groupby("city")["monthly_charges_inr"]
    .rank(method="dense", ascending=False)
    .astype(int)
)


pandas_q07["city_avg_charges_inr"] = (
    pandas_q07.groupby("city")["monthly_charges_inr"]
    .transform("mean")
)


pandas_q07 = pandas_q07[pandas_q07["row_num"] <= 3]


pandas_q07 = pandas_q07[
    [
        "city",
        "subscriber_id",
        "monthly_charges_inr",
        "row_num",
        "rnk",
        "dense_rnk",
        "city_avg_charges_inr"
    ]
].reset_index(drop=True)


print(pandas_q07)
print(pandas_q07.shape)



q07_row_count_match = len(sql_q07) == len(pandas_q07)


q07_category_match = sql_q07[
    ["city", "subscriber_id"]
].equals(
    pandas_q07[["city", "subscriber_id"]]
)

q07_rank_match = sql_q07[
    ["row_num", "rnk", "dense_rnk"]
].equals(
    pandas_q07[["row_num", "rnk", "dense_rnk"]]
)

q07_numeric_match = (
    np.isclose(
        sql_q07["monthly_charges_inr"],
        pandas_q07["monthly_charges_inr"],
        atol=0.01 + 1e-9,
        rtol=0
    ).all()
    and
    np.isclose(
        sql_q07["city_avg_charges_inr"],
        pandas_q07["city_avg_charges_inr"],
        atol=0.01 + 1e-9,
        rtol=0
    ).all()
)


q07_match = (
    q07_row_count_match
    and q07_category_match
    and q07_rank_match
    and q07_numeric_match
)

print("Row count:", q07_row_count_match)
print("Categories:", q07_category_match)
print("Rankings:", q07_rank_match)
print("Numeric values:", q07_numeric_match)
print("Final q07 match:", q07_match)



monthly_usage = pd.read_sql_query(
    "SELECT * FROM monthly_usage", conn
)

print(monthly_usage.columns.tolist())
print(monthly_usage.head())




monthly_usage = monthly_usage.sort_values(
    ["subscriber_id", "month"]
).copy()


monthly_usage["usage_sep_gb"] = (
    monthly_usage.groupby("subscriber_id")["data_gb"].shift(1)
)


monthly_usage["usage_3m_avg_gb"] = (
    monthly_usage.groupby("subscriber_id")["data_gb"]
    .transform(lambda s: s.rolling(3, min_periods=1).mean())
)


pandas_q08 = monthly_usage[
    monthly_usage["month"] == "2026-10"
][["subscriber_id", "data_gb", "usage_sep_gb", "usage_3m_avg_gb"]].copy()

pandas_q08 = pandas_q08.rename(
    columns={"data_gb": "usage_oct_gb"}
)


pandas_q08["usage_change_pct"] = (
    (pandas_q08["usage_oct_gb"] - pandas_q08["usage_sep_gb"])
    / pandas_q08["usage_sep_gb"] * 100
).round(2)

pandas_q08["usage_3m_avg_gb"] = pandas_q08[
    "usage_3m_avg_gb"
].round(2)

pandas_q08 = pandas_q08[
    [
        "subscriber_id",
        "usage_oct_gb",
        "usage_sep_gb",
        "usage_change_pct",
        "usage_3m_avg_gb"
    ]
].sort_values("subscriber_id").reset_index(drop=True)
print(monthly_usage.columns.tolist())
print(monthly_usage.head())
print(pandas_q08.head())
print(pandas_q08.shape)

# q08 reconciliation

q08_row_count_match = len(sql_q08) == len(pandas_q08)

q08_category_match = (
    sql_q08["subscriber_id"].equals(pandas_q08["subscriber_id"])
)

q08_numeric_match = (
    np.isclose(
        sql_q08["usage_oct_gb"],
        pandas_q08["usage_oct_gb"],
        atol=0.01 + 1e-9,
        rtol=0
    ).all()
    and
    np.isclose(
        sql_q08["usage_change_pct"],
        pandas_q08["usage_change_pct"],
        atol=0.01 + 1e-9,
        rtol=0
    ).all()
    and
    np.isclose(
        sql_q08["usage_3m_avg_gb"],
        pandas_q08["usage_3m_avg_gb"],
        atol=0.01 + 1e-9,
        rtol=0
    ).all()
)

q08_match = (
    q08_row_count_match
    and q08_category_match
    and q08_numeric_match
)

print("q08 row count:", q08_row_count_match)
print("q08 subscriber IDs:", q08_category_match)
print("q08 numeric values:", q08_numeric_match)
print("q08 final match:", q08_match)


# q07 DuckDB calculation

duckdb_q07 = duckdb.sql("""
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr
    FROM subscribers
    QUALIFY row_num <= 3
    ORDER BY city, row_num
""").df()

duckdb_row_count_match = len(sql_q07) == len(duckdb_q07)

duckdb_category_match = (
    sql_q07[["city", "subscriber_id"]].equals(
        duckdb_q07[["city", "subscriber_id"]]
    )
)

duckdb_rank_match = (
    sql_q07[["row_num", "rnk", "dense_rnk"]].equals(
        duckdb_q07[["row_num", "rnk", "dense_rnk"]]
    )
)

duckdb_numeric_match = np.isclose(
    sql_q07["monthly_charges_inr"],
    duckdb_q07["monthly_charges_inr"],
    atol=0.01 + 1e-9,
    rtol=0
).all() and np.isclose(
    sql_q07["city_avg_charges_inr"],
    duckdb_q07["city_avg_charges_inr"],
    atol=0.01 + 1e-9,
    rtol=0
).all()

duckdb_q07_match = (
    duckdb_row_count_match
    and duckdb_category_match
    and duckdb_rank_match
    and duckdb_numeric_match
)

print("DuckDB q07 row count:", duckdb_row_count_match)
print("DuckDB q07 categories:", duckdb_category_match)
print("DuckDB q07 ranks:", duckdb_rank_match)
print("DuckDB q07 numeric:", duckdb_numeric_match)
print("DuckDB q07 final match:", duckdb_q07_match)

# Final SQL vs Pandas/DuckDB reconciliation

reconciliation = pd.DataFrame([
    {
        "query": "q02",
        "engine": "pandas",
        "rows_sql": len(sql_q02),
        "rows_other": len(pandas_q02),
        "match": q02_match
    },
    {
        "query": "q03",
        "engine": "pandas",
        "rows_sql": len(sql_q03),
        "rows_other": len(pandas_q03),
        "match": q03_match
    },
    {
        "query": "q05",
        "engine": "pandas",
        "rows_sql": len(sql_q05),
        "rows_other": len(pandas_q05),
        "match": q05_match
    },
    {
        "query": "q07",
        "engine": "pandas",
        "rows_sql": len(sql_q07),
        "rows_other": len(pandas_q07),
        "match": q07_match
    },
    {
        "query": "q08",
        "engine": "pandas",
        "rows_sql": len(sql_q08),
        "rows_other": len(pandas_q08),
        "match": q08_match
    },
    {
        "query": "q07",
        "engine": "duckdb",
        "rows_sql": len(sql_q07),
        "rows_other": len(duckdb_q07),
        "match": duckdb_q07_match
    }
])

reconciliation.to_csv(
    "outputs/sql_pandas_reconciliation.csv",
    index=False
)

print(reconciliation)
print("All reconciliation checks passed:", reconciliation["match"].all())





subscriber_features = pd.read_csv(
    "outputs/sql_q09_features.csv"
)

subscriber_features = subscriber_features.sort_values(
    "subscriber_id"
).reset_index(drop=True)

subscriber_features.to_csv(
    "outputs/subscriber_features.csv",
    index=False
)

print("Subscriber features shape:", subscriber_features.shape)
print("Subscriber features columns:")
print(subscriber_features.columns.tolist())


# q01 unpaged filter

q01_unpaged = pd.read_sql_query("""
    SELECT
        subscriber_id,
        name,
        city,
        monthly_charges_inr
    FROM subscribers
    WHERE city IN ('Delhi', 'Pune')
      AND monthly_charges_inr BETWEEN 600 AND 900
      AND name LIKE 'A%'
    ORDER BY monthly_charges_inr DESC, subscriber_id
""", conn)

with open("outputs/q01_unpaged_rows.txt", "w") as f:
    f.write(str(len(q01_unpaged)))

print("q01 unpaged rows:", len(q01_unpaged))

# ==========================================
# ENGINE PERFORMANCE COMPARISON
# ==========================================

# Read named SQL queries from queries.sql

with open("queries.sql", "r", encoding="utf-8") as f:
    query_text = f.read()

query_parts = re.split(
    r"^-- name: (\w+)\s*$",
    query_text,
    flags=re.M
)

sql_queries = dict(
    zip(query_parts[1::2], query_parts[2::2])
)

q07_sql = sql_queries["q07_top_per_city"].strip().rstrip(";")
q08_sql = sql_queries["q08_usage_trend"].strip().rstrip(";")


# Timing function

def measure_time(function):
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


# SQLite

sqlite_q07_time = measure_time(
    lambda: pd.read_sql_query(q07_sql, conn)
)

sqlite_q08_time = measure_time(
    lambda: pd.read_sql_query(q08_sql, conn)
)


# Pandas q07

def run_pandas_q07():
    result = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    result = result.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    result["row_num"] = (
        result.groupby("city").cumcount() + 1
    )

    result["rnk"] = (
        result.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
    )

    result["dense_rnk"] = (
        result.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
    )

    result["city_avg_charges_inr"] = (
        result.groupby("city")["monthly_charges_inr"]
        .transform("mean")
    )

    return result[result["row_num"] <= 3]


pandas_q07_time = measure_time(run_pandas_q07)


# Pandas q08

def run_pandas_q08():
    result = monthly_usage.sort_values(
        ["subscriber_id", "month"]
    ).copy()

    result["usage_sep_gb"] = (
        result.groupby("subscriber_id")["data_gb"].shift(1)
    )

    result["usage_3m_avg_gb"] = (
        result.groupby("subscriber_id")["data_gb"]
        .transform(
            lambda x: x.rolling(3, min_periods=1).mean()
        )
    )

    october = result[
        result["month"] == "2026-10"
    ].copy()

    october["usage_change_pct"] = (
        (
            october["data_gb"] - october["usage_sep_gb"]
        )
        / october["usage_sep_gb"]
        * 100
    ).round(2)

    return october


pandas_q08_time = measure_time(run_pandas_q08)


# DuckDB q07

def run_duckdb_q07():
    return duckdb.sql("""
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id
            ) AS row_num,
            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ) AS city_avg_charges_inr
        FROM subscribers
        QUALIFY row_num <= 3
        ORDER BY city, row_num
    """).df()


duckdb_q07_time = measure_time(run_duckdb_q07)


# DuckDB q08

def run_duckdb_q08():
    return duckdb.sql("""
        WITH usage_window AS (
            SELECT
                subscriber_id,
                month,
                data_gb,
                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS usage_sep_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS usage_3m_avg_gb
            FROM monthly_usage
        )
        SELECT
            subscriber_id,
            data_gb AS usage_oct_gb,
            usage_sep_gb,
            ROUND(
                (data_gb - usage_sep_gb) * 100.0
                / NULLIF(usage_sep_gb, 0), 2
            ) AS usage_change_pct,
            ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
        FROM usage_window
        WHERE month = '2026-10'
        ORDER BY subscriber_id
    """).df()


duckdb_q08_time = measure_time(run_duckdb_q08)


# Build engine comparison DataFrame

engine_comparison = pd.DataFrame([
    ["SQLite", "q07", sqlite_q07_time],
    ["SQLite", "q08", sqlite_q08_time],
    ["Pandas", "q07", pandas_q07_time],
    ["Pandas", "q08", pandas_q08_time],
    ["DuckDB", "q07", duckdb_q07_time],
    ["DuckDB", "q08", duckdb_q08_time]
], columns=["engine", "query", "seconds"])


engine_comparison.to_csv(
    "outputs/engine_comparison.csv",
    index=False
)

print("\nENGINE COMPARISON")
print(engine_comparison)

# ==========================================
# FINAL OUTPUT VERIFICATION
# ==========================================

import os

required_files = [
    "outputs/sql_pandas_reconciliation.csv",
    "outputs/q01_unpaged_rows.txt",
    "outputs/engine_comparison.csv",
    "outputs/subscriber_features.csv"
]

print("\nFINAL PART B FILE CHECK")

for file in required_files:
    print(file, ":", os.path.exists(file))

print(
    "\nSubscriber features shape:",
    pd.read_csv("outputs/subscriber_features.csv").shape
)

print(
    "\nReconciliation matches:",
    pd.read_csv(
        "outputs/sql_pandas_reconciliation.csv"
    )["match"].tolist()
)

print(
    "\nUnpaged q01 rows:",
    open("outputs/q01_unpaged_rows.txt").read()
)

print(
    "\nEngine comparison rows:",
    len(pd.read_csv("outputs/engine_comparison.csv"))
)

conn.close()