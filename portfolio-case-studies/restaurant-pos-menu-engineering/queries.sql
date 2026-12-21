-- Assumes a table pos_lines with quantity, unit_price, unit_cost, discount_rate,
-- invoice_id, timestamp, item, category. Derived profit is contribution, not net profit.
SELECT category,
       SUM(quantity * unit_price * (1 - discount_rate)) AS net_revenue,
       SUM(quantity * (unit_price * (1 - discount_rate) - unit_cost)) AS estimated_contribution,
       SUM(quantity) AS units
FROM pos_lines
GROUP BY category
ORDER BY net_revenue DESC;

-- Peak hour by units using SQLite-compatible timestamps.
SELECT strftime('%H', timestamp) AS sale_hour, SUM(quantity) AS units
FROM pos_lines
GROUP BY sale_hour
ORDER BY units DESC;
