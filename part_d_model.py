
import json
import time
import sklearn

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split,cross_val_predict
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, precision_score,f1_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline


# Load subscriber features
df = pd.read_csv("outputs/subscriber_features.csv")

# Define candidate features
numeric_features = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

categorical_features = [
    "line",
    "contract"
]

candidates = numeric_features + categorical_features

# Fill missing ticket counts with zero
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

# Encode categorical features
X = pd.get_dummies(
    df[candidates],
    columns=["line", "contract"],
    drop_first=True
).astype(float)

# Target
y = df["churned"]

print(X.shape)


X_train,X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# Lazy model predicts zero for every subscriber
baseline_predictions = np.zeros(len(y_test), dtype=int)

lazy_accuracy = accuracy_score(y_test, baseline_predictions)
lazy_recall = recall_score(y_test, baseline_predictions)

# Store baseline results
baseline = {
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": float(lazy_accuracy),
    "lazy_recall": float(lazy_recall)
}

print(baseline)

with open("outputs/split_and_baseline.json", "w") as f:
    json.dump(baseline, f, indent=4)


#2. Hunt for leakage

tenure_auc = roc_auc_score(df["churned"], df["tenure_months"], )
tenure_direction_free_auc = max(tenure_auc,1 - tenure_auc)

monthly_charges_auc = roc_auc_score(df["churned"], df["monthly_charges_inr"])
monthly_charges_direction_free_auc = max(monthly_charges_auc,1 - monthly_charges_auc)

support_calls_auc = roc_auc_score(df["churned"], df["support_calls_30d"])
support_calls_direction_free_auc = max(support_calls_auc,1 - support_calls_auc)

autopay_auc = roc_auc_score(df["churned"], df["autopay"])
autopay_direction_free_auc = max(autopay_auc,1 - autopay_auc)

tickets_auc = roc_auc_score(df["churned"], df["tickets_90d"])
tickets_direction_free_auc = max(tickets_auc,1 - tickets_auc)

resolution_hours_for_scan = df["avg_resolution_hours"].fillna(
    df["avg_resolution_hours"].median()
)
resolution_hours_auc = roc_auc_score(df["churned"], resolution_hours_for_scan)
resolution_hours_direction_free_auc = max(resolution_hours_auc,1 - resolution_hours_auc)

high_priority_tickets_auc = roc_auc_score(df["churned"], df["high_priority_tickets"])
high_priority_tickets_direction_free_auc = max(high_priority_tickets_auc,1 - high_priority_tickets_auc)

usage_change_auc = roc_auc_score(df["churned"], df["usage_change_pct"])
usage_change_direction_free_auc = max(usage_change_auc,1 - usage_change_auc)

usage_3m_avg_auc = roc_auc_score(df["churned"], df["usage_3m_avg_gb"])
usage_3m_avg_direction_free_auc = max(usage_3m_avg_auc,1 - usage_3m_avg_auc)

retention_offer_auc = roc_auc_score(
    df["churned"],
    df["retention_offer_declined"]
)

retention_offer_direction_free_auc = max(
    retention_offer_auc,
    1 - retention_offer_auc
)

df["cancellation_indicator"] = (
    df["cancellation_reason"]
    .fillna("")
    .str.strip()
    .ne("")
    .astype(int)
)

cancellation_reason_auc = roc_auc_score(df["churned"], df["cancellation_indicator"])
cancellation_reason_direction_free_auc = max(cancellation_reason_auc,1 - cancellation_reason_auc)

print(tenure_direction_free_auc)
print(monthly_charges_direction_free_auc)
print(support_calls_direction_free_auc)
print(autopay_direction_free_auc)
print(tickets_direction_free_auc)
print(resolution_hours_direction_free_auc)
print(high_priority_tickets_direction_free_auc)
print(usage_change_direction_free_auc)
print(usage_3m_avg_direction_free_auc)
print(retention_offer_direction_free_auc)
print(cancellation_reason_direction_free_auc)

feature_auc_results = {
    "tenure_months": tenure_direction_free_auc,
    "monthly_charges_inr": monthly_charges_direction_free_auc,
    "support_calls_30d": support_calls_direction_free_auc,
    "autopay": autopay_direction_free_auc,
    "tickets_90d": tickets_direction_free_auc,
    "avg_resolution_hours": resolution_hours_direction_free_auc,
    "high_priority_tickets": high_priority_tickets_direction_free_auc,
    "usage_change_pct": usage_change_direction_free_auc,
    "usage_3m_avg_gb": usage_3m_avg_direction_free_auc,
    "retention_offer_declined": retention_offer_direction_free_auc,
    "cancellation_reason": cancellation_reason_direction_free_auc
}

leakage_scan_results = []

for feature, auc in feature_auc_results.items():

    leakage_scan_results.append({
        "feature": feature,
        "single_feature_auc": auc,
        "flagged": auc >= 0.90
    })


print(leakage_scan_results)


leakage_scan_df = pd.DataFrame(leakage_scan_results)

leakage_scan_df.to_csv(
    "outputs/leakage_scan.csv",
    index=False
)


clean_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter = 1000, random_state=42)
)

clean_pipeline.fit(X_train,y_train)

clean_test_probabilities = clean_pipeline.predict_proba(X_test)[:,1]
print(clean_test_probabilities)

clean_test_auc = roc_auc_score(y_test,clean_test_probabilities)
print(clean_test_auc)


X_with_leaks = pd.concat(
    [
        X,
        df[["retention_offer_declined", "cancellation_indicator"]]
    ],
    axis=1
)

X_with_leaks_train = X_with_leaks.loc[X_train.index]
X_with_leaks_test = X_with_leaks.loc[X_test.index]

print("Clean feature shape:", X.shape)
print("Feature shape with leaks:", X_with_leaks.shape)



leak_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

leak_pipeline.fit(X_with_leaks_train, y_train)



leak_test_probabilities = leak_pipeline.predict_proba(
    X_with_leaks_test
)[:, 1]



leak_test_auc = roc_auc_score(
    y_test,
    leak_test_probabilities
)



clean_coefficients = clean_pipeline.named_steps[
    "logisticregression"
].coef_[0]

clean_absolute_coefficients = np.abs(clean_coefficients)

clean_largest_abs_coefficient = clean_absolute_coefficients.max()

clean_median_abs_other_coefficients = np.median(
    np.delete(
        clean_absolute_coefficients,
        np.argmax(clean_absolute_coefficients)
    )
)



leak_coefficients = leak_pipeline.named_steps[
    "logisticregression"
].coef_[0]

leak_absolute_coefficients = np.abs(leak_coefficients)

leak_largest_abs_coefficient = leak_absolute_coefficients.max()

leak_median_abs_other_coefficients = np.median(
    np.delete(
        leak_absolute_coefficients,
        np.argmax(leak_absolute_coefficients)
    )
)


leakage_model_results = [
    {
        "variant": "clean",
        "test_auc": clean_test_auc,
        "largest_abs_coefficient": clean_largest_abs_coefficient,
        "median_abs_other_coefficients": clean_median_abs_other_coefficients
    },
    {
        "variant": "with_leaks",
        "test_auc": leak_test_auc,
        "largest_abs_coefficient": leak_largest_abs_coefficient,
        "median_abs_other_coefficients": leak_median_abs_other_coefficients
    }
]


leakage_model_comparison = pd.DataFrame(
    leakage_model_results
)


leakage_model_comparison.to_csv(
    "outputs/leakage_model_comparison.csv",
    index=False
)


print("\nLeakage Model Comparison:")
print(leakage_model_comparison.to_string(index=False))


# 3.Compare model families with cross-validation -->

models = {
    "lr": LogisticRegression(max_iter=1000, random_state=42),

    "knn_k3": KNeighborsClassifier(n_neighbors=3),
    "knn_k5": KNeighborsClassifier(n_neighbors=5),
    "knn_k7": KNeighborsClassifier(n_neighbors=7),
    "knn_k9": KNeighborsClassifier(n_neighbors=9),
    "knn_k11": KNeighborsClassifier(n_neighbors=11),
    "knn_k7_manhattan": KNeighborsClassifier(
        n_neighbors=7,
        p=1
    ),

    "dt_entropy": DecisionTreeClassifier(
        criterion="entropy",
        random_state=42
    ),
    "dt_gini": DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ),
    "dt_entropy_d4": DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        random_state=42
    ),

    "rf_10": RandomForestClassifier(
        n_estimators=10,
        random_state=42
    ),
    "rf_20": RandomForestClassifier(
        n_estimators=20,
        random_state=42
    ),
    "rf_50": RandomForestClassifier(
        n_estimators=50,
        random_state=42
    ),
    "rf_100": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "gb_lr0.1": GradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=3,
        n_estimators=100,
        random_state=42
    ),
    "gb_lr0.5": GradientBoostingClassifier(
        learning_rate=0.5,
        max_depth=3,
        n_estimators=100,
        random_state=42
    )
}

print("Total models:", len(models))
print(models.keys())

cv = StratifiedKFold(n_splits=5, shuffle=True,random_state=42)
scoring = {
    'f1_score': 'f1',
    'roc_auc': 'roc_auc',
    'accuracy': 'accuracy'
}

model_results = []
for model_name, model in models.items():
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model
    )
    cv_results = cross_validate(pipeline, X_train,y_train,cv=cv,scoring=scoring,return_train_score=True)
    f1_mean = cv_results["test_f1_score"].mean()
    f1_std = cv_results["test_f1_score"].std(ddof=1)
    auc_mean = cv_results["test_roc_auc"].mean()
    auc_std = cv_results["test_roc_auc"].std(ddof=1)
    cv_auc_low = auc_mean - (2*auc_std)
    cv_auc_high = auc_mean + (2*auc_std)
    accuracy_mean = cv_results["test_accuracy"].mean()
    train_accuracy_mean = cv_results["train_accuracy"].mean()
    fit_seconds_mean = cv_results["fit_time"].mean()
    model_results.append({
    "model": model_name,
    "cv_f1_mean": f1_mean,
    "cv_f1_std": f1_std,
    "cv_auc_mean": auc_mean,
    "cv_auc_std": auc_std,
    "cv_auc_low": cv_auc_low,
    "cv_auc_high": cv_auc_high,
    "cv_accuracy_mean": accuracy_mean,
    "train_accuracy_mean": train_accuracy_mean,
    "fit_seconds_mean": fit_seconds_mean
})

model_comparison = pd.DataFrame(model_results)

model_comparison.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print(model_comparison.shape)
print(model_comparison)
print(model_comparison.to_string(index=False))

# 4. Handle the imbalance three ways -->

model_none = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model_balanced = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

model_smote = LogisticRegression(
    max_iter=1000,
    random_state=42
)

pipeline_none = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", model_none)
])

pipeline_balanced = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", model_balanced)
])

pipeline_smote = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("model", model_smote)
])


pipeline_none.fit(X_train, y_train)

pipeline_balanced.fit(X_train, y_train)

pipeline_smote.fit(X_train, y_train)

pipelines = {
    "none": pipeline_none,
    "class_weight_balanced": pipeline_balanced,
    "smote": pipeline_smote
}

results = []

for strategy, pipeline in pipelines.items():

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    results.append({
        "strategy": strategy,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc
    })

imbalance_comparison = pd.DataFrame(results)

imbalance_comparison = imbalance_comparison[
    ["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]
]

imbalance_comparison.to_csv(
    "outputs/imbalance_comparison.csv",
    index=False
)

print(imbalance_comparison)

smote_added = int(
    pipeline_smote.named_steps["smote"].sampling_strategy_[1]
)

smote_train_rows = len(y_train) + smote_added

smote_train_churners = int(
    (y_train == 1).sum() + smote_added
)

json_path = "outputs/split_and_baseline.json"

with open(json_path, "r") as f:
    baseline_data = json.load(f)

baseline_data["smote_train_rows"] = smote_train_rows
baseline_data["smote_train_churners"] = smote_train_churners

with open(json_path, "w") as f:
    json.dump(baseline_data, f, indent=4)

print("SMOTE training rows:", smote_train_rows)
print("SMOTE training churners:", smote_train_churners)
print("D4 outputs saved successfully.")



# 5. Choose the threshold by money

y_prob = pipeline_none.predict_proba(X_test)[:, 1]

thresholds = np.round(np.arange(0.10, 0.71, 0.05), 2)

results = []

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_test == 1) & (y_pred == 1)).sum())
    fp = int(((y_test == 0) & (y_pred == 1)).sum())
    fn = int(((y_test == 1) & (y_pred == 0)).sum())

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    net_value = tp * 0.35 * 4800 - (tp + fp) * 500

    results.append({
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "net_value_inr": net_value
    })



threshold_table = pd.DataFrame(results)

threshold_table.to_csv(
    "outputs/threshold_table.csv",
    index=False
)

print(threshold_table.to_string(index=False))

net_optimal_index = threshold_table["net_value_inr"].idxmax()

net_optimal_row = threshold_table.loc[net_optimal_index]

f1_max = threshold_table["f1"].max()

f1_optimal_row = (
    threshold_table[threshold_table["f1"] == f1_max]
    .sort_values("threshold")
    .iloc[0]
)

net_value_at_f1 = f1_optimal_row["net_value_inr"]

chosen_threshold = {
    "threshold": float(net_optimal_row["threshold"]),
    "net_value_inr": float(net_optimal_row["net_value_inr"]),
    "f1_optimal_threshold": float(f1_optimal_row["threshold"]),
    "net_value_at_f1_optimal_inr": float(net_value_at_f1)
}

with open("outputs/chosen_threshold.json", "w") as f:
    json.dump(chosen_threshold, f, indent=4)

threshold_table["net_value_cost_1000"] = (
    threshold_table["tp"] * 0.35 * 4800
    - (threshold_table["tp"] + threshold_table["fp"]) * 1000
)

doubled_cost_best = threshold_table.loc[
    threshold_table["net_value_cost_1000"].idxmax()
]

print("\nChosen threshold:")
print(chosen_threshold)

print("\nBest threshold when contact cost is ₹1,000:")
print(doubled_cost_best[["threshold", "net_value_cost_1000"]])

print("\nD5 outputs saved successfully.")


# 6. Read the model and score everyone-->

lr_model = pipeline_none.named_steps["model"]
feature_names = X.columns.to_list()
coefficients = pipeline_none.named_steps["model"].coef_.flatten()

lr_coefficients = pd.DataFrame({
    'feature': feature_names,
    'coefficient': coefficients
})

lr_coefficients.to_csv(
    "outputs/lr_coefficients.csv",
    index=False
)
print(lr_coefficients)


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_probabilities = cross_val_predict(
    pipeline_none, X,y, cv=cv, method="predict_proba"
).round(4)

churn_probabilities = oof_probabilities[:,1]
oof_roc_auc = roc_auc_score(y,churn_probabilities)

print(oof_probabilities)
print(churn_probabilities)
print(oof_roc_auc)


risk_band = np.where(
    churn_probabilities >= 0.30,
    "High",
    np.where(
        churn_probabilities >= 0.15,
        "Medium",
        "Low"
    )
)

print("Risk bands directly from probabilities:")
print(pd.Series(risk_band).value_counts())

# Recreate DataFrame
churn_scores = pd.DataFrame({
    "subscriber_id": df["subscriber_id"].to_numpy(),
    "churn_probability": churn_probabilities,
    "risk_band": risk_band
})


print("\nRisk bands in churn_scores:")
print(churn_scores["risk_band"].value_counts())

churn_scores.to_csv(
    "outputs/churn_scores.csv",
    index=False
)


rows_per_band = (
    churn_scores["risk_band"]
    .value_counts()
    .reindex(["High", "Medium", "Low"], fill_value=0)
    .to_dict()
)


churn_rate_per_band = {}

for band in ["High", "Medium", "Low"]:
    band_mask = churn_scores["risk_band"].to_numpy() == band
    actual_churn_rate = y.to_numpy()[band_mask].mean()

    churn_rate_per_band[band] = round(float(actual_churn_rate), 4)


churn_scores_summary = {
    "oof_roc_auc": round(float(oof_roc_auc), 4),
    "threshold": 0.30,
    "rows_per_band": rows_per_band,
    "churn_rate_per_band": churn_rate_per_band
}


with open("outputs/churn_scores_summary.json", "w") as f:
    json.dump(churn_scores_summary, f, indent=4)


print(json.dumps(churn_scores_summary, indent=4))