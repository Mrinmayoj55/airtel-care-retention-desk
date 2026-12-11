import pandas as pd
import numpy as np
import math
import scipy.stats as scipy_stats


tickets = pd.read_csv("data/clean/tickets.csv")

closed_tickets = tickets[tickets["resolution_hours"].notna()]

print(closed_tickets.shape)

stats = closed_tickets.describe()
skewness = closed_tickets["resolution_hours"].skew()
standard_pop = closed_tickets["resolution_hours"].std(ddof=0)


descriptives = {
    "n" : stats.iloc[0,0],
    "mean" : stats.iloc[1,0],
    "median" : stats.iloc[5,0],
    "std_sample" : stats.iloc[2,0],
    "std_population" : standard_pop,
    "skew" : skewness,
    "q1" : stats.iloc[4,0],
    "q3" : stats.iloc[6,0]
}

print(descriptives)

Q1 = stats.iloc[4,0]
Q3 = stats.iloc[6,0]

IQR = Q3 - Q1

outliers_records = []
for k in [1,1.5,3]:
    upper = Q3 + (k * IQR)
    outlier_count = (closed_tickets["resolution_hours"] > upper).sum()
    outlier_list = ["IQR",k,outlier_count]
    outliers_records.append(outlier_list)
    print(k, outlier_count)

Z_scores = (closed_tickets["resolution_hours"]-stats.iloc[1,0])/ standard_pop
Z_score_outliers = (Z_scores.abs() > 3).sum()
Z_list = ["z-score",3,Z_score_outliers]
outliers_records.append(Z_list)

print(Z_score_outliers)

descriptives_df = pd.DataFrame(descriptives.items(), columns=["metric", "value"])

descriptives_df.to_csv(
    "outputs/descriptives.csv",
    index=False
)

print(descriptives_df)


outliers_df = pd.DataFrame(outliers_records, columns=["method", "parameter", "count"])

outliers_df.to_csv(
    "outputs/outliers.csv",
    index=False
)

print(outliers_df)


#-- Task 2 - Sample and see the central limit theorem->

population_mean = closed_tickets["resolution_hours"].mean()
print(population_mean)

srs_sample = closed_tickets.sample(400,random_state=7)
print(srs_sample.shape)

srs_mean_error = (srs_sample["resolution_hours"].mean() - population_mean)
srs_mean_error = np.abs(srs_mean_error)
print(srs_mean_error)

srs_city_tvd = 0.5 * ((srs_sample["city"].value_counts(normalize=True) - closed_tickets["city"].value_counts(normalize=True)).abs().sum())
print(srs_city_tvd)


stratified_sample = closed_tickets.groupby("city", group_keys=False).sample(frac=400/len(closed_tickets),random_state=7)
print(stratified_sample.shape)

stratified_mean_error = stratified_sample["resolution_hours"].mean() - population_mean
stratified_mean_error = np.abs(stratified_mean_error)
print(stratified_mean_error)

stratified_city_tvd = 0.5 * ((stratified_sample["city"].value_counts(normalize=True)- closed_tickets["city"].value_counts(normalize=True)).abs().sum())
print(stratified_city_tvd)


convenience_sample = closed_tickets.sort_values(by=["city","ticket_id"], ascending=[True, True]).iloc[:400]
print(convenience_sample.shape)

convenience_mean_error = convenience_sample["resolution_hours"].mean() - population_mean
convenience_mean_error = np.abs(convenience_mean_error)
print(convenience_mean_error)

population_city_shares = closed_tickets["city"].value_counts(normalize=True)

convenience_city_shares = convenience_sample["city"].value_counts(normalize=True)

convenience_city_tvd = 0.5 * (
    convenience_city_shares.reindex(population_city_shares.index, fill_value=0)
    .sub(population_city_shares)
    .abs()
    .sum()
)

print(convenience_city_tvd)

sampling_results = [
    {
        "method": "srs",
        "n": len(srs_sample),
        "mean_error": srs_mean_error,
        "city_tvd": srs_city_tvd
    },
    {
        "method": "stratified",
        "n": len(stratified_sample),
        "mean_error": stratified_mean_error,
        "city_tvd": stratified_city_tvd
    },
    {
        "method": "convenience",
        "n": len(convenience_sample),
        "mean_error": convenience_mean_error,
        "city_tvd": convenience_city_tvd
    }
]

sampling_df = pd.DataFrame(sampling_results)

sampling_df.to_csv("outputs/sampling.csv", index=False)

print(sampling_df)

rng = np.random.default_rng(42)
values = closed_tickets["resolution_hours"].to_numpy()

print(values.shape)

sample_means = []

for i in range(500):
    sample = rng.choice(values, size=50, replace=True)
    sample_means.append(sample.mean())

sample_means = np.array(sample_means)

print(sample_means.shape)

empirical_sd_of_means = sample_means.std(ddof=0)
print(empirical_sd_of_means)

theoretical_se = values.std(ddof=0)/ np.sqrt(50)
print(theoretical_se)


ratio = empirical_sd_of_means/theoretical_se
print(ratio)

skew_of_means = pd.Series(sample_means).skew()
print(skew_of_means)

skew_of_population = pd.Series(values).skew()
print(skew_of_population)

clt_results = {
    "empirical_sd_of_means": empirical_sd_of_means,
    "theoretical_se": theoretical_se,
    "ratio": ratio,
    "skew_of_means": skew_of_means,
    "skew_of_population": skew_of_population
}

print(clt_results)


import json

with open("outputs/clt.json", "w") as f:
    json.dump(clt_results, f, indent=4)


with open("outputs/clt.json", "r") as f:
    print(json.load(f))


# 3. Run five hypothesis tests-->

sample_std = closed_tickets["resolution_hours"].std(ddof=1)
sample_mean = closed_tickets["resolution_hours"].mean()
sample_size = len(closed_tickets)
t1_statistic = (sample_mean-24)/(sample_std/np.sqrt(sample_size))

print(t1_statistic)

t1_p_value = scipy_stats.t.sf(abs(t1_statistic), sample_size-1) * 2
print(t1_p_value)

if t1_p_value < 0.05:
    t1_decision = "reject_H0"
else:
    t1_decision = "fail_to_reject_H0"

print(t1_decision)


t1_result = {
    "test_id": "T1",
    "description": "One-sample t-test: mean resolution time differs from 24 hours",
    "statistic": t1_statistic,
    "df": sample_size - 1,
    "p_value": t1_p_value,
    "decision": t1_decision
}

closed_tickets["created_at"] = pd.to_datetime(closed_tickets["created_at"])

weekday_tickets = closed_tickets[
    closed_tickets["created_at"].dt.dayofweek < 5
]

weekend_tickets = closed_tickets[
    closed_tickets["created_at"].dt.dayofweek >= 5
]

print("Weekday:", weekday_tickets.shape)
print("Weekend:", weekend_tickets.shape)

weekday_mean = weekday_tickets["resolution_hours"].mean()
weekend_mean = weekend_tickets["resolution_hours"].mean()

weekday_std = weekday_tickets["resolution_hours"].std(ddof=1)
weekend_std = weekend_tickets["resolution_hours"].std(ddof=1)

n_weekday = len(weekday_tickets)
n_weekend = len(weekend_tickets)

print(weekday_mean, weekend_mean)
print(weekday_std, weekend_std)
print(n_weekday, n_weekend)

t2_statistic = (weekday_mean - weekend_mean) / np.sqrt(
    (weekday_std**2 / n_weekday) +
    (weekend_std**2 / n_weekend)
)

t2_df = n_weekday + n_weekend - 2

print(t2_statistic, t2_df)


t2_p_value = scipy_stats.t.sf(abs(t2_statistic), t2_df) * 2

print(t2_p_value)


if t2_p_value < 0.05:
    t2_decision = "reject_H0"
else:
    t2_decision = "fail_to_reject_H0"

print(t2_decision)


t2_result = {
    "test_id": "T2",
    "description": "Two-sample t-test: weekday vs weekend resolution time",
    "statistic": t2_statistic,
    "df": t2_df,
    "p_value": t2_p_value,
    "decision": t2_decision
}


agents = pd.read_csv("data/agents.csv")
print(agents.shape)
print(agents.columns.tolist())

agents["difference"] = agents["hours_before"] - agents["hours_after"]

difference_mean = agents["difference"].mean()
difference_std = agents["difference"].std(ddof=1)
n_agents = len(agents)

print(difference_mean)
print(difference_std)
print(n_agents)

t3_statistic = difference_mean / (difference_std / np.sqrt(n_agents))

t3_df = n_agents - 1

print(t3_statistic)
print(t3_df)


t3_p_value = scipy_stats.t.sf(abs(t3_statistic), t3_df) * 2

print(t3_p_value)


if t3_p_value < 0.05:
    t3_decision = "reject_H0"
else:
    t3_decision = "fail_to_reject_H0"

print(t3_decision)


t3_result = {
    "test_id": "T3",
    "description": "Paired t-test: agent hours before vs after",
    "statistic": t3_statistic,
    "df": t3_df,
    "p_value": t3_p_value,
    "decision": t3_decision
}


metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

metro_tickets = closed_tickets[
    closed_tickets["city"].isin(metro_cities)
]

print(metro_tickets["city"].value_counts())

bengaluru = metro_tickets.loc[
    metro_tickets["city"] == "Bengaluru", "resolution_hours"
]

delhi = metro_tickets.loc[
    metro_tickets["city"] == "Delhi", "resolution_hours"
]

hyderabad = metro_tickets.loc[
    metro_tickets["city"] == "Hyderabad", "resolution_hours"
]

mumbai = metro_tickets.loc[
    metro_tickets["city"] == "Mumbai", "resolution_hours"
]

t4_anova = scipy_stats.f_oneway(
    bengaluru,
    delhi,
    hyderabad,
    mumbai
)

t4_statistic = t4_anova.statistic
t4_p_value  = t4_anova.pvalue
t4_df = 3

print(t4_statistic)
print(t4_p_value)

if t4_p_value < 0.05:
    t4_decision = "reject_H0"
else:
    t4_decision = "fail_to_reject_H0"

print(t4_decision)

t4_result = {
    "test_id": "T4",
    "description": "One-way ANOVA: resolution time across four metro cities",
    "statistic": t4_statistic,
    "df": t4_df,
    "p_value": t4_p_value,
    "decision": t4_decision
}


channel_table = pd.crosstab(
    metro_tickets["city"],
    metro_tickets["channel"]
)

print(channel_table)


t5_chi2 = scipy_stats.chi2_contingency(channel_table)

t5_statistic = t5_chi2.statistic
t5_p_value = t5_chi2.pvalue
t5_df = t5_chi2.dof

print(t5_statistic)
print(t5_df)
print(t5_p_value)


if t5_p_value < 0.05:
    t5_decision = "reject_H0"
else:
    t5_decision = "fail_to_reject_H0"

print(t5_decision)


t5_result = {
    "test_id": "T5",
    "description": "Chi-square test of independence: city vs channel",
    "statistic": t5_statistic,
    "df": t5_df,
    "p_value": t5_p_value,
    "decision": t5_decision
}

hypothesis_results = [
    t1_result,
    t2_result,
    t3_result,
    t4_result,
    t5_result
]

hypothesis_tests_df = pd.DataFrame(hypothesis_results)

print(hypothesis_tests_df)

hypothesis_tests_df.to_csv(
    "outputs/hypothesis_tests.csv",
    index=False
)


#4. Intervals and erros-->

#Bengaluru
bengaluru_n = len(bengaluru)
bengaluru_mean = bengaluru.mean()
bengaluru_std = bengaluru.std(ddof=1)

bengaluru_t = scipy_stats.t.ppf(0.975, df = bengaluru_n-1)
bengaluru_se = bengaluru_std/ np.sqrt(bengaluru_n)
bengaluru_lower_bound = bengaluru_mean - bengaluru_t * bengaluru_se
bengaluru_upper_bound = bengaluru_mean + bengaluru_t * bengaluru_se
bengaluru_CI = (bengaluru_lower_bound, bengaluru_upper_bound)


# Delhi
delhi_n = len(delhi)
delhi_mean = delhi.mean()
delhi_std = delhi.std(ddof=1)
delhi_t = scipy_stats.t.ppf(0.975, df=delhi_n - 1)
delhi_se = delhi_std / np.sqrt(delhi_n)
delhi_CI = (
    delhi_mean - delhi_t * delhi_se,
    delhi_mean + delhi_t * delhi_se
)

# Hyderabad
hyderabad_n = len(hyderabad)
hyderabad_mean = hyderabad.mean()
hyderabad_std = hyderabad.std(ddof=1)
hyderabad_t = scipy_stats.t.ppf(0.975, df=hyderabad_n - 1)
hyderabad_se = hyderabad_std / np.sqrt(hyderabad_n)
hyderabad_CI = (
    hyderabad_mean - hyderabad_t * hyderabad_se,
    hyderabad_mean + hyderabad_t * hyderabad_se
)

# Mumbai
mumbai_n = len(mumbai)
mumbai_mean = mumbai.mean()
mumbai_std = mumbai.std(ddof=1)
mumbai_t = scipy_stats.t.ppf(0.975, df=mumbai_n - 1)
mumbai_se = mumbai_std / np.sqrt(mumbai_n)
mumbai_CI = (
    mumbai_mean - mumbai_t * mumbai_se,
    mumbai_mean + mumbai_t * mumbai_se
)

print("Bengaluru:", bengaluru_n, bengaluru_mean, bengaluru_CI)
print("Delhi:", delhi_n, delhi_mean, delhi_CI)
print("Hyderabad:", hyderabad_n, hyderabad_mean, hyderabad_CI)
print("Mumbai:", mumbai_n, mumbai_mean, mumbai_CI)

confidence_intervals = [
    {
        "city": "Bengaluru",
        "n": bengaluru_n,
        "mean": bengaluru_mean,
        "ci_low": bengaluru_lower_bound,
        "ci_high": bengaluru_upper_bound
    },
    {
        "city": "Delhi",
        "n": delhi_n,
        "mean": delhi_mean,
        "ci_low": delhi_CI[0],
        "ci_high": delhi_CI[1]
    },
    {
        "city": "Hyderabad",
        "n": hyderabad_n,
        "mean": hyderabad_mean,
        "ci_low": hyderabad_CI[0],
        "ci_high": hyderabad_CI[1]
    },
    {
        "city": "Mumbai",
        "n": mumbai_n,
        "mean": mumbai_mean,
        "ci_low": mumbai_CI[0],
        "ci_high": mumbai_CI[1]
    }
]

confidence_intervals_df = pd.DataFrame(confidence_intervals)

confidence_intervals_df.to_csv(
    "outputs/confidence_intervals.csv",
    index=False
)

print(confidence_intervals_df)


population = closed_tickets["resolution_hours"].to_numpy()

print("Population size:", len(population))
print("Original mean:", population.mean())


scenarios = [
    (24, 40),
    (28, 40),
    (24, 160),
    (28, 160)
]

error_rates = []

for true_mean, sample_size in scenarios:

    # Shift population to the required true mean
    shifted_population = population + (true_mean - population.mean())

    # Fresh random generator for each scenario
    rng = np.random.default_rng(11)

    # Critical t-value for a two-sided 5% test
    critical_t = scipy_stats.t.ppf(
        0.975,
        df=sample_size - 1
    )

    rejections = 0

    # Simulate 2,000 studies
    for _ in range(2000):

        sample = rng.choice(
            shifted_population,
            size=sample_size,
            replace=True
        )

        sample_mean = sample.mean()
        sample_std = sample.std(ddof=1)
        standard_error = sample_std / np.sqrt(sample_size)

        t_statistic = (sample_mean - 24) / standard_error

        if abs(t_statistic) > critical_t:
            rejections += 1

    rejection_rate = rejections / 2000

    error_rates.append({
        "true_mean": true_mean,
        "sample_size": sample_size,
        "rejection_rate": rejection_rate
    })

print(pd.DataFrame(error_rates))


error_rates_df = pd.DataFrame(error_rates)

error_rates_df.to_csv(
    "outputs/error_rates.csv",
    index=False
)

print(error_rates_df)