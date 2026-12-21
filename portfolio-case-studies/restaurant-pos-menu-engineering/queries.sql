-- SQLite-compatible analytical queries for a cleaned fictional POS table.
-- Expected fields: line_id, timestamp, item, category, quantity, price,
-- discount, unit_cost. One row per unique transaction line.
WITH item_performance AS (
  SELECT item, SUM(quantity) AS units,
         SUM(quantity * price * (1-discount)) AS net_revenue,
         SUM(quantity * (price*(1-discount)-unit_cost)) AS contribution
  FROM clean_pos GROUP BY item
), thresholds AS (
  SELECT 70.0/COUNT(*) AS popularity_cutoff,
         1.0*SUM(contribution)/SUM(units) AS margin_cutoff, SUM(units) AS total_units
  FROM item_performance
)
SELECT item, units, net_revenue, contribution,
       100.0*units/total_units AS popularity_pct, 1.0*contribution/units AS margin_per_unit,
       CASE WHEN 100.0*units/total_units >= popularity_cutoff AND 1.0*contribution/units >= margin_cutoff THEN 'Star'
            WHEN 100.0*units/total_units >= popularity_cutoff THEN 'Plowhorse'
            WHEN 1.0*contribution/units >= margin_cutoff THEN 'Puzzle'
            ELSE 'Dog' END AS menu_quadrant
FROM item_performance CROSS JOIN thresholds ORDER BY net_revenue DESC;

SELECT DATE(timestamp) AS sale_date, SUM(quantity) AS units,
       SUM(quantity * price * (1-discount)) AS net_revenue
FROM clean_pos GROUP BY DATE(timestamp) ORDER BY sale_date;

SELECT CAST(STRFTIME('%H',timestamp) AS INTEGER) AS sale_hour,
       SUM(quantity * price * (1-discount)) AS net_revenue
FROM clean_pos GROUP BY sale_hour ORDER BY sale_hour;
