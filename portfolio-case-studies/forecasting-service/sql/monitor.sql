-- Score forecasts only after their actual demand has arrived.
SELECT f.model_version, f.store_id, f.target_week, f.predicted_units, s.units AS actual
FROM forecast_log f
JOIN weekly_sales s ON f.store_id = s.store_id AND f.target_week = s.week
ORDER BY f.target_week, f.store_id;
