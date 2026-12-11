-- name: q01_filter
SELECT subscriber_id,name,city, monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi','Pune') AND
monthly_charges_inr BETWEEN 600 AND 900 AND
name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT pl.plan_id , count(name) as subscribers, avg(monthly_charges_inr) as avg_charges_inr, (sum(churned)*100.0/count(name)) as churn_rate_pct
FROM subscribers as sb INNER JOIN plans as pl
ON sb.plan_id = pl.plan_id
GROUP BY pl.plan_id;

-- name: q03_plan_leftjoin
SELECT pl.plan_id, pl.plan_name, count(sb.subscriber_id) as subscribers
FROM plans as pl LEFT JOIN subscribers as sb
ON pl.plan_id = sb.plan_id
GROUP BY pl.plan_id
ORDER BY pl.plan_id;

-- name: q04_idle_agents
SELECT ag.agent_id, ag.agent_name FROM agents as ag
LEFT JOIN tickets tk
ON ag.agent_id = tk.agent_id
WHERE tk.ticket_id IS NULL;


-- name: q05_set_operations

SELECT
    (SELECT COUNT(*)
     FROM (
         SELECT DISTINCT subscriber_id
         FROM tickets
         WHERE category = 'billing'

         UNION ALL

         SELECT DISTINCT subscriber_id
         FROM tickets
         WHERE category = 'router'
     )) AS n_union_all,

    (SELECT COUNT(*)
     FROM (
         SELECT DISTINCT subscriber_id
         FROM tickets
         WHERE category = 'billing'

         UNION

         SELECT DISTINCT subscriber_id
         FROM tickets
         WHERE category = 'router'
     )) AS n_union,

    (SELECT COUNT(*)
     FROM (
         SELECT DISTINCT subscriber_id
         FROM tickets
         WHERE category = 'billing'

         INTERSECT

         SELECT DISTINCT subscriber_id
         FROM tickets
         WHERE category = 'router'
     )) AS n_intersect,

    (SELECT COUNT(*)
     FROM (
         SELECT DISTINCT subscriber_id
         FROM tickets
         WHERE category = 'billing'

         EXCEPT

         SELECT DISTINCT subscriber_id
         FROM tickets
         WHERE category = 'router'
     )) AS n_billing_only;


-- name: q06_slow_billing_subscribers
WITH res_hour AS(
    SELECT subscriber_id,count(ticket_id) as n_tickets, avg(resolution_hours) as avg_hours
    FROM tickets
    WHERE category = 'billing' AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),

overall_avg AS(
    SELECT avg(resolution_hours) as overall_avg_hours
    FROM tickets
    WHERE category = 'billing' AND resolution_hours IS NOT NULL
)

SELECT subscriber_id, n_tickets, avg_hours
FROM res_hour
WHERE avg_hours > (SELECT overall_avg_hours FROM overall_avg LIMIT 5)
ORDER BY avg_hours DESC,subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
SELECT * FROM (
SELECT city, subscriber_id, monthly_charges_inr,
ROW_NUMBER() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) as row_num,
RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) as rnk,
DENSE_RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) as dense_rnk,
avg(monthly_charges_inr) OVER(PARTITION BY city) as city_avg_charges_inr
 FROM subscribers
 ) AS ranked_subscribers
WHERE row_num <= 3
ORDER BY city, row_num;



-- name: q08_usage_trend

WITH usage_calculations AS (
    SELECT
        subscriber_id,
        month,
        data_gb,

        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_usage,

        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb

    FROM monthly_usage
)

SELECT
    subscriber_id,
    ROUND(data_gb, 2) AS usage_oct_gb,
    ROUND(previous_month_usage, 2) AS usage_sep_gb,

    ROUND(
        (data_gb - previous_month_usage)
        * 100.0 / NULLIF(previous_month_usage, 0),
        2
    ) AS usage_change_pct,

    ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb

FROM usage_calculations
WHERE month = '2026-10'
ORDER BY subscriber_id;


-- name: q09_features

WITH high_priority_summary as(
    SELECT subscriber_id, count(ticket_id) as high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
ticket_summary AS (
    SELECT
        ts.subscriber_id,
        ts.tickets_90d,
        ts.avg_resolution_hours,
        hps.high_priority_tickets
    FROM (
        SELECT
            subscriber_id,
            COUNT(ticket_id) AS tickets_90d,
            ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
        FROM tickets
        GROUP BY subscriber_id
    ) AS ts
    LEFT JOIN high_priority_summary AS hps
        ON ts.subscriber_id = hps.subscriber_id
),

usage_summary AS (
    SELECT
        subscriber_id,
        ROUND(
            (data_gb - previous_month_usage) * 100.0
            / NULLIF(previous_month_usage, 0),
            2
        ) AS usage_change_pct,
        ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
    FROM (
        SELECT
            subscriber_id,
            month,
            data_gb,
            LAG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
            ) AS previous_month_usage,
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS usage_3m_avg_gb
        FROM monthly_usage
    ) AS usage_calculations
    WHERE month = '2026-10'
)

SELECT
    sb.subscriber_id,
    pl.line,
    sb.contract,
    sb.tenure_months,
    sb.monthly_charges_inr,
    sb.support_calls_30d,
    sb.autopay,
    ts.tickets_90d,
    ts.avg_resolution_hours,
    ts.high_priority_tickets,
    us.usage_change_pct,
    us.usage_3m_avg_gb,
    sb.cancellation_reason,
    sb.retention_offer_declined,
    sb.churned
 FROM subscribers as sb
 INNER JOIN plans as pl
 ON sb.plan_id = pl.plan_id
 LEFT JOIN ticket_summary as ts
 ON sb.subscriber_id = ts.subscriber_id
 LEFT JOIN usage_summary as us
 ON sb.subscriber_id = us.subscriber_id
 ORDER BY sb.subscriber_id;