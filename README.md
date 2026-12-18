# Airtel Care & Retention Desk — Data Science Capstone

## 1. Project Overview

This project develops an end-to-end data science solution for an Airtel-style customer care and retention desk using synthetic customer, support ticket, billing, and usage data.

The objective is to transform raw operational data into actionable insights that help customer care teams understand customer behaviour, identify potential churn risks, retrieve relevant knowledge-base information, and prioritize support tickets.

The project follows a complete data science workflow, covering data ingestion and cleaning, database design and SQL analysis, exploratory data analysis, statistical hypothesis testing, machine learning, Generative AI, retrieval-augmented generation (RAG), guardrails, and risk-aware ticket prioritization.

All components run locally using synthetic data and offline stand-in services. No external API key or network connection is required.

## 2. Project Objectives

The main objectives of this project are to:

1. Build a reliable data ingestion and data-cleaning pipeline.
2. Design a relational database and perform SQL-based analysis.
3. Conduct exploratory data analysis (EDA) and statistical hypothesis testing.
4. Develop and evaluate machine learning models for customer churn prediction.
5. Implement structured information extraction using a language model.
6. Build and evaluate an offline retrieval-augmented generation (RAG) system for customer support.
7. Implement guardrails and rate limiting to improve the safety and reliability of interactions.
8. Develop a Streamlit-based customer care application.
9. Create a risk-aware ticket prioritization system to support customer retention decisions.

## 3. Technologies Used

The project uses the following tools and technologies:

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy, SciPy |
| Database | SQLite, DuckDB, SQL |
| Machine Learning | Scikit-learn, Imbalanced-learn |
| Generative AI | Python-based mock LLM |
| Retrieval-Augmented Generation | Offline hash embeddings and similarity search |
| Application Development | Streamlit |
| Testing | Pytest, Streamlit AppTest |
| Development Environment | VS Code, Python virtual environment |

## 4. Project Structure

The repository is organized into separate modules for data generation, ingestion, cleaning, database operations, statistical analysis, machine learning, Generative AI, retrieval, guardrails, and application development.

```text
Airtel-Care-Retention-Desk/
│
├── data/
├── outputs/
├── tests/
│
├── generate_data.py
├── mock_api.py
├── mock_llm.py
├── part_a_ingest.py
├── part_a_clean.py
├── build_db.py
├── schema.sql
├── schema_check.py
├── queries.sql
├── run_queries.py
├── part_b_reconcile.py
├── charts.py
├── part_c_stats.py
├── part_d_model.py
├── contract.py
├── part_e_extract.py
├── rag.py
├── guards.py
├── part_e_queue.py
├── app.py
├── project_audit.py
├── requirements.txt
├── pytest.ini
└── README.md
```

## 5. How to Run the Project

Follow these steps from the repository root to set up and run the project.

### Step 1. Clone the repository

```bash
git clone <your-public-repository-url>
cd <your-repository-folder>
```

### Step 2. Create and activate the virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4. Generate the synthetic data

Run this command once from the repository root:

```bash
python generate_data.py
```

### Step 5. Part A — Ingestion, validation and cleaning

```bash
python part_a_ingest.py
python schema_check.py
python part_a_clean.py
```

### Step 6. Part B — Database, SQL and reconciliation

```bash
python build_db.py
python run_queries.py
python part_b_reconcile.py
```

### Step 7. Part C — Statistical analysis and chart tests

```bash
python part_c_stats.py
pytest -q tests/test_charts.py | tee outputs/pytest_charts.txt
```

### Step 8. Part D — Churn modelling

```bash
python part_d_model.py
```

### Step 9. Part E — Extraction, retrieval, guardrails and prioritization

```bash
python part_e_extract.py
python rag.py
python guards.py
python part_e_queue.py
```

### Step 10. Test the Streamlit application

```bash
pytest -q tests/test_app.py | tee outputs/pytest_app.txt
```

### Step 11. Run the complete test suite and project audit

```bash
pytest -q
python project_audit.py
```

### Step 12. Launch the Streamlit application

```bash
streamlit run app.py
```

The project uses synthetic data and offline stand-in services. No external API key or network connection is required.

## 6. Part A — Data Quality Findings

### A-1. Three Major Data Quality Issues

Three data quality issues could significantly affect churn analysis. First, 90 subscriber records have missing tenure values, which can weaken the model's ability to understand the relationship between customer tenure and churn. Second, 90 records have billing total mismatches, making the billing information unreliable for financial analysis and customer behaviour interpretation. Third, the raw contract column contains 13 distinct values instead of the three expected categories, which could create inconsistent categorical features and affect model predictions. These findings highlight why data validation and cleaning are essential before building a churn prediction model.

### A-2. Imputation Decision and Trade-off

I selected plan-level median imputation for `monthly_charges_inr` because it produced the lowest MAE of INR 50.25, compared with INR 187.15 for global median and INR 194.38 for global mean. Choosing global mean instead would increase the average absolute imputation error by INR 144.13 per subscriber compared with the selected method. Plan-level median is more suitable because monthly charges can vary across subscription plans. However, global median could be a better fallback when a particular plan has too few valid records to calculate a reliable plan-specific median.


## 7. Part B — Relational Layer and SQL Answers

### B-1. Database Engine Selection and Trade-off

For a nightly analytical workload involving 100 million rows, I would choose DuckDB. In my benchmark, DuckDB was the fastest for both q07 and q08, taking 0.00281 seconds and 0.00703 seconds respectively. SQLite took 0.00663 and 0.02254 seconds, while Pandas took 0.00332 and 0.12135 seconds. These measurements come from a small dataset, so they do not guarantee the same performance at 100 million rows; a large-scale benchmark would be necessary to confirm the choice.

The q05 results show that `UNION ALL` returned 1,501 rows, while `UNION` returned 1,261 rows, a difference of 240 rows. `UNION ALL` preserves duplicates and is suitable when all records must be retained. `UNION` removes duplicate rows and is appropriate when only distinct records are required.

### B-2. Database Constraints and Their Importance

The five failed insert tests demonstrate how database constraints prevent incorrect records:

1. **Foreign key on plan_id:** Prevents assigning a subscriber to a non-existent plan. Without it, customer records could contain invalid plan references, affecting billing and plan-based analysis.
2. **Primary key on subscriber_id:** Prevents duplicate subscriber IDs. Without it, the same customer could be represented by multiple conflicting records.
3. **Unique constraint on phone:** Prevents multiple subscribers from sharing the same phone number. Without it, customer identification and communication could become unreliable.
4. **NOT NULL constraint on name:** Prevents creating a subscriber record without a required name. Without it, customer records would be incomplete and difficult to identify.
5. **Foreign key on ticket subscriber_id:** Prevents creating support tickets for subscribers who do not exist. Without it, tickets could become orphan records and distort support analysis.

The defaults test also succeeded. When country and support_calls_30d were omitted, the database automatically assigned `India` and `0`, ensuring consistent default values.


## 8. Part C — Statistical Evidence

### C-1. Hypothesis Testing and Business Interpretation

1. **T1 — One-sample t-test:** H₀ states that the average ticket resolution time is 24 hours, while H₁ states that it is different from 24 hours. A one-sample t-test is appropriate because one sample mean is compared with a fixed benchmark. The test statistic was 7.30, with a p-value below 0.001, so I rejected H₀. For the care team, this means the average resolution time is significantly different from the 24-hour benchmark; the observed mean of 26.07 hours is above it.

2. **T2 — Two-sample t-test:** H₀ states that weekday and weekend tickets have equal average resolution times, while H₁ states that their means differ. An independent two-sample t-test is appropriate because the two groups contain separate observations. The test statistic was -1.34, with a p-value of 0.180, so I failed to reject H₀. There is insufficient evidence that weekday and weekend resolution times differ.

3. **T3 — Paired t-test:** H₀ states that the mean difference in agent resolution hours before and after training is zero, while H₁ states that it is not zero. A paired t-test is appropriate because the same 30 agents were measured twice. The test statistic was 4.82, with a p-value below 0.001, so I rejected H₀. The results show a statistically significant reduction in average resolution hours after training.
However, this before-and-after comparison does not prove that training alone caused the improvement, because other factors may also have contributed.

4. **T4 — One-way ANOVA:** H₀ states that the four metro cities have equal average resolution times, while H₁ states that at least one city differs. One-way ANOVA is appropriate because it compares the means of more than two independent groups. The test statistic was 12.38, with a p-value below 0.001, so I rejected H₀. This indicates that resolution performance varies across the four cities, although further testing is needed to identify which cities differ.

5. **T5 — Chi-square test of independence:** H₀ states that city and support channel are independent, while H₁ states that they are associated. The chi-square test is appropriate because both variables are categorical and the analysis compares frequency counts. The test statistic was 42.39, with a p-value below 0.001, so I rejected H₀. This suggests that customer support-channel preferences vary across cities.

### C-2. Type I Error, Statistical Power and Sample-Size Trade-off

The simulation results show that increasing the sample size improves the ability to detect a genuine difference in average resolution time. When the true mean is 24 hours, the observed Type I error rate decreases from 6.85% at a sample size of 40 to 5.55% at 160. When the true mean is 28 hours, statistical power increases significantly from 26% to 89.15%.

The larger sample size provides much stronger evidence for detecting a real change in resolution time. However, increasing the sample size from 40 to 160 requires reviewing 120 additional tickets per study, which increases the workload for the customer care team.

I would prefer a sample size of 160 when reliable detection of changes is important, because the improvement in statistical power is substantial. For situations with limited review capacity, a sample size of 40 requires less effort but has a much higher risk of missing a genuine difference.

### C-3. Chart Interpretation and Business Communication

1. **City Bar Chart**
   - **Audience:** Customer care managers and regional operations teams.
   - **Main message:** Hyderabad has the highest average ticket resolution time among the four metro cities at 30.12 hours, compared with Bengaluru at 23.55 hours, Delhi at 25.84 hours and Mumbai at 25.83 hours.
   - **Why this chart:** A bar chart makes it easy to compare average resolution times across different cities and identify locations that may require operational improvement.

2. **Resolution Time Histogram**
   - **Audience:** Customer care managers and workforce planning teams.
   - **Main message:** The distribution of 3,492 closed tickets is right-skewed, with a mean resolution time of 26.07 hours, a median of 21.9 hours and skewness of 2.06. This indicates that a smaller number of tickets take considerably longer to resolve.
   - **Why this chart:** A histogram displays the frequency distribution of a continuous variable, making it suitable for identifying skewness, concentration and unusually long resolution times.

3. **Correlation Heatmap**
   - **Audience:** Data scientists, business analysts and customer retention teams.
   - **Main message:** The strongest positive correlation among the subscriber features is between `churned` and `retention_offer_declined`, at 0.819. Monthly charges and average three-month data usage also show a positive correlation of 0.693.
   - **Why this chart:** A correlation heatmap presents relationships between multiple numerical features in one visual, making stronger positive and negative associations easier to identify. Correlation does not establish causation.

### C-4. Outlier Detection and Manual Review Trade-off

I would select the IQR method with k = 1.5 for identifying unusually slow tickets for manual review. This rule flagged 160 tickets and provides a reasonable balance between identifying potential delays and keeping the review workload manageable.

Using a more sensitive threshold of IQR k = 1.0 would flag 254 tickets, requiring 94 additional reviews. On the other hand, the stricter IQR k = 3.0 would flag only 34 tickets, which is 126 fewer than the selected method and could leave potentially important delays unidentified. The Z-score method with a threshold of 3.0 flagged 64 tickets.

I prefer IQR k = 1.5 because it offers a practical balance between review effort and the identification of unusually long resolution times. Flagged tickets should be investigated individually rather than automatically treated as errors or service failures.


## 9. Part D — Churn Modelling

### D-1. Data Leakage Detection and Prevention

The leakage scan identified two problematic features: `retention_offer_declined` and `cancellation_reason`, with single-feature AUC scores of 0.923 and 1.000 respectively. The `cancellation_reason` column records why a subscriber cancelled, which is information available only after churn has occurred. Similarly, `retention_offer_declined` records the outcome of a retention interaction, which is unavailable when predicting which customers should initially be contacted.

The impact of leakage is visible in the model comparison. The clean model achieved a test ROC-AUC of 0.860, while the model containing both leakage features achieved a perfect ROC-AUC of 1.000. This artificially high performance is misleading because the model uses information that would not be available at prediction time.

To prevent similar problems in production, I would implement a point-in-time feature availability check. Every feature must be verified as available on or before the prediction timestamp, ensuring that future information cannot enter the model.

### D-2. Model Selection and Performance Trade-off

I would select Logistic Regression (`lr`) for the churn prediction system. It achieved the highest mean cross-validation F1 score of 0.5447 and ROC-AUC of 0.8783 among the 16 evaluated models. Its cross-validation accuracy was 0.8984, compared with a training accuracy of 0.9024, indicating a relatively small performance gap. It also had a very low average fitting time of 0.00335 seconds. Its two-standard-deviation ROC-AUC range was 0.8225–0.9340.

I would reject the `dt_entropy` decision tree because its training accuracy was 1.000, while its cross-validation accuracy was only 0.8419 and its ROC-AUC was 0.6708, indicating substantial overfitting and weaker generalisation. I would also reject `rf_100` because its training accuracy was 0.9999 while its cross-validation F1 was 0.4684, below Logistic Regression's 0.5447. It also required approximately 0.0917 seconds to fit, compared with 0.00335 seconds for Logistic Regression.

Choosing Logistic Regression means sacrificing some ability to capture complex nonlinear relationships. However, its stronger measured cross-validation results, interpretability and faster training make it a practical choice for this project.

### D-3. Class Imbalance Strategy and Business Trade-off

I would select class weighting (`class_weight='balanced'`) for the customer retention call list. It achieved the highest recall of 0.7576 and F1 score of 0.5000 among the three evaluated strategies. This means the model identifies approximately 75.76% of actual churners, compared with only 34.85% without balancing and 74.24% using SMOTE.

However, class weighting reduces accuracy from 0.8849 without balancing to 0.7908 and precision from 0.6571 to 0.3731. This means the retention team would need to contact more customers who may not actually churn, increasing outreach workload and costs.

I prefer class weighting because missing potential churners could mean losing customers without giving the retention team an opportunity to intervene. For this business objective, identifying more at-risk customers is more important than maximizing overall accuracy. The trade-off is a larger call list and more potentially unnecessary retention calls.

### D-4. Churn Threshold Selection and Financial Trade-off

I selected a probability threshold of 0.30 because it produced the highest estimated net value of INR 27,160 across the 478 test subscribers. Although the F1-optimal threshold was 0.25, it generated a net value of INR 26,700. Therefore, choosing the F1-optimal threshold instead of the net-value threshold would result in a loss of INR 460.

This demonstrates that the threshold maximizing F1 does not necessarily maximize business value. The F1 score balances precision and recall, whereas the net-value approach considers the financial impact of retention decisions.

When the contact cost doubles from INR 500 to INR 1,000, the best threshold among the tested thresholds moves to 0.70, with a net value of INR 8,880. This happens because contacting customers becomes more expensive, so the retention team must become more selective and prioritize customers with higher predicted churn probabilities. The trade-off is that fewer customers are contacted, potentially missing some customers who could have been retained.

### D-5. Logistic Regression Coefficients and Business Actions

The Logistic Regression coefficients provide useful insights into factors associated with customer churn. The coefficient for `monthly_charges_inr` is positive at +0.8951, indicating that higher monthly charges are associated with higher predicted churn odds, holding other features constant. Based on this finding, the retention team could review customers with high monthly bills and offer suitable lower-cost plans, discounts or bundled benefits.

The coefficient for `tenure_months` is negative at -0.4282, indicating that customers with longer tenure have lower predicted churn odds, holding other features constant. Based on this, the business could introduce loyalty rewards, renewal benefits and personalized engagement programmes to encourage customers to maintain long-term relationships.

However, these coefficients show associations rather than causation. They do not prove that higher monthly charges directly cause churn or that increasing customer tenure alone will prevent it.


## 10. Part E — Generative AI, RAG and Customer Care Application

### E-1. Ticket Extraction Quality and Retry Trade-off

The extraction evaluation accepted 293 tickets, with an issue-type agreement of 1.00 (100%) among the accepted results.

I compared three retry settings to determine the appropriate `max_attempts` value. With one attempt, 230 tickets were accepted and 70 were rejected. Increasing the limit to two attempts improved acceptance to 293 tickets and reduced rejections to 7. The mean number of attempts was 1.233.

Increasing the limit to three attempts did not improve the results: acceptance remained at 293 and rejections remained at 7. However, the mean number of attempts increased slightly to 1.257, and prompt size increased from 215,000 to 219,359 characters.

I selected `max_attempts=2` because it provides the same acceptance rate as three attempts while avoiding unnecessary retries and additional prompt processing. This is the best balance between extraction quality and processing cost among the tested settings.

### E-2. RAG Retrieval Evaluation and Configuration Trade-off

I evaluated two retrieval strategies, article-level retrieval and window-based retrieval, using different values of top-k and similarity thresholds.

The selected configuration uses article-level retrieval with `k=3` and a similarity threshold of `0.30`. Its retrieval Hit@1 was 0.70 for article-level retrieval, while window-based retrieval achieved 0.7333. The knowledge base contained 16 article chunks and 44 window chunks.

In the end-to-end evaluation, the selected article configuration with `k=3` and threshold `0.30` produced 19 correct answers, zero wrong answers, 11 over-refusals and 10 correct refusals. Compared with article retrieval using `k=1` at the same threshold, it improved correct answers from 17 to 19 and reduced over-refusals from 13 to 11 without introducing wrong answers.

Although some configurations produced more correct answers, they also produced incorrect answers. For example, article retrieval with `k=3` and threshold `0.15` produced 21 correct answers but also 3 wrong answers. I preferred the threshold of `0.30` because avoiding unsupported or incorrect customer-support answers is important for system reliability.

The trade-off is that a more conservative threshold can increase refusals, meaning some questions that could potentially be answered may remain unanswered.

### E-3. Guardrails, Input Validation and Rate Limiting

I implemented input guardrails to validate customer queries before processing them. The guardrails check for empty inputs, blocked keywords, excessive input length and repeated characters. The evaluation results show that all 14 test cases passed, with every actual result matching its expected behaviour.

I also implemented a rolling-window rate limiter to control request frequency. The configuration allows a maximum of 10 calls within a 60-second window. The test results confirmed that the first 10 calls were allowed, while subsequent calls at timestamps 10, 11 and 59 were blocked. At timestamp 60, a new call was allowed because the earliest call had moved outside the rolling window.

These controls help reduce invalid inputs, restrict requests containing blocked keywords and prevent excessive request frequency. The trade-off is that legitimate users may also be temporarily blocked when they exceed the request limit. Therefore, the limit should balance system protection with a smooth customer-support experience.

### E-4. Risk-Aware Ticket Prioritization and Business Impact

I compared two ticket prioritization strategies: urgency-only prioritization and risk-aware prioritization. The urgency-only approach selected 25 distinct subscribers and achieved a churn rate of 12%, compared with the overall base churn rate of 13.86%.

The risk-aware approach combined ticket urgency with predicted customer churn risk. It selected 23 distinct subscribers and achieved a churn rate of 60.87%. This represents a lift of approximately 4.39 times the overall base churn rate.

The results suggest that prioritizing tickets using both urgency and customer churn risk can create a more targeted retention queue than using urgency alone. For example, an urgent technical ticket from a high-risk subscriber can receive greater attention because resolving the issue may provide an opportunity to prevent customer loss.

The trade-off is that the risk-aware queue contains fewer distinct subscribers than the urgency-only queue. It also depends on the quality and reliability of the churn predictions. Incorrect risk estimates could cause some customers who need attention to receive lower priority.

The risk-aware ordering pushes these 17 Low-band tickets below higher-risk tickets, even though they may still represent customers with genuine service issues.

Overall, I would prefer risk-aware prioritization because it helps the retention team focus its limited resources on urgent customer issues involving subscribers with higher predicted churn risk.

I would choose urgency-only prioritization when strict service-level agreements, safety concerns or critical service outages require tickets to be handled strictly by urgency, regardless of predicted churn risk.


## 11. Trade-off Ledger

| ID | Alternatives compared | Measured numbers and file | Choice | What it costs |
|---|---|---|---|---|
| A-2 | Plan-level median vs global median vs global mean imputation | MAE: INR 50.25 vs INR 187.15 vs INR 194.38. `outputs/imputation_experiment.csv` | Plan-level median | Requires sufficient valid records within each plan; a fallback may be needed for small groups. |
| B-1 | DuckDB vs SQLite vs Pandas | q07: 0.00281s vs 0.00663s vs 0.00332s; q08: 0.00703s vs 0.02254s vs 0.12135s. `outputs/engine_comparison.csv`; `outputs/sql_q05_set_operations.csv` | DuckDB | The benchmark used a small dataset, so performance at 100 million rows remains unverified. |
| C-2 | Sample size 40 vs 160 | Type I error: 6.85% vs 5.55%; power: 26% vs 89.15%. `outputs/error_rates.csv` | Sample size 160 | Requires reviewing 120 additional tickets per study. |
| C-4 | IQR k=1.0 vs k=1.5 vs k=3.0 vs Z-score 3.0 | Flagged tickets: 254 vs 160 vs 34 vs 64. `outputs/outliers.csv` | IQR k=1.5 | Some unusual tickets may remain undetected, while flagged tickets still require manual review. |
| D-2 | Logistic Regression vs Decision Tree vs Random Forest and other evaluated models | Logistic Regression CV F1: 0.5447, ROC-AUC: 0.8783; `dt_entropy` ROC-AUC: 0.6708; `rf_100` CV F1: 0.4684. `outputs/model_comparison.csv` | Logistic Regression | Less ability to capture complex nonlinear relationships. |
| D-3 | No balancing vs class weighting vs SMOTE | Recall: 0.3485 vs 0.7576 vs 0.7424; F1: 0.4554 vs 0.5000 vs 0.4975. `outputs/imbalance_comparison.csv` | Class weighting | Lower precision (0.3731) and accuracy (0.7908), increasing potential unnecessary retention calls. |
| D-4 | F1-optimal threshold 0.25 vs net-value threshold 0.30 | Net value: INR 26,700 vs INR 27,160. With contact cost doubled, the best tested threshold is 0.70, with net value INR 8,880. `outputs/threshold_table.csv` | Threshold 0.30 | The selected threshold may miss some potential churners compared with a lower threshold. |
| E-1 | `max_attempts` = 1 vs 2 vs 3 | Accepted: 230 vs 293 vs 293; mean attempts: 1.000 vs 1.233 vs 1.257. `outputs/extraction_tradeoff.csv`; `outputs/extraction_quality.json` | `max_attempts=2` | Some additional processing is required compared with a single attempt. |
| E-2 | Article vs window retrieval; different k and similarity thresholds | Selected article configuration: k=3, threshold=0.30; 19 correct answers, 0 wrong answers, 11 over-refusals and 10 correct refusals. `outputs/retrieval_eval.csv`; `outputs/rag_choice.json` | Article retrieval, k=3, threshold=0.30 | More conservative retrieval can increase refusals and leave some answerable questions unanswered. |
| E-4 | Urgency-only vs risk-aware prioritization | Churn rate: 12% vs 60.87%; distinct subscribers: 25 vs 23; risk-aware lift: 4.39. Urgency-only queue contained 17 Low-band tickets. `outputs/queue_evaluation.json`; `outputs/priority_queue.csv` | Risk-aware prioritization | Lower-risk customers may receive less priority, even when their tickets are urgent. |



## 12. Final Decision Memo

I recommend presenting the Logistic Regression churn model and the risk-aware customer care queue to the retention team as a decision-support system.

The selected Logistic Regression model achieved a cross-validation F1 score of 0.5447 and ROC-AUC of 0.8783. With class weighting, recall improved to 0.7576. A probability threshold of 0.30 produced the highest estimated net value among the tested thresholds, at INR 27,160.

For ticket extraction, I selected `max_attempts=2`, which accepted 293 tickets and rejected only 7. For the RAG assistant, I selected article-level retrieval with `k=3` and a similarity threshold of 0.30. This configuration produced 19 correct answers, zero wrong answers and 11 over-refusals in the evaluation.

The risk-aware queue achieved a churn rate of 60.87% among 23 distinct subscribers, compared with 12% for the urgency-only queue.

Three major risks must be considered:

1. **Synthetic data:** The dataset does not represent real Airtel customers, so results may not generalize to actual customer behaviour.
2. **Stand-in models:** The language model and embedding implementation are offline stand-ins; their performance does not establish how production models would behave.
3. **Prediction and operational risk:** Churn predictions may be inaccurate, and prioritizing high-risk customers could push lower-risk customers with urgent service problems down the queue.

The system should therefore be introduced as a pilot decision-support tool with human oversight, further validation on real operational data and continuous performance monitoring.