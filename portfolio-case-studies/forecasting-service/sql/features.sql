-- One row per store-week. No current week's sales appear in predictors.
-- CTE, JOIN, LAG and rolling window; ISO dates keep ordering portable.
WITH history AS (
    SELECT s.store_id, s.week, s.units AS target, d.capacity,
           LAG(s.units, 1) OVER (PARTITION BY s.store_id ORDER BY s.week) AS lag_1,
           LAG(s.units, 2) OVER (PARTITION BY s.store_id ORDER BY s.week) AS lag_2,
           LAG(s.units, 4) OVER (PARTITION BY s.store_id ORDER BY s.week) AS lag_4,
           AVG(s.units) OVER (
               PARTITION BY s.store_id ORDER BY s.week
               ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
           ) AS mean_4
    FROM weekly_sales s
    JOIN stores d ON s.store_id = d.store_id
)
SELECT store_id, week, target, capacity, lag_1, lag_2, lag_4, mean_4
FROM history
WHERE lag_4 IS NOT NULL
ORDER BY week, store_id;
