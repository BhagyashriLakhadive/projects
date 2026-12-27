"""Validated, deterministic synthetic source and incremental upserts."""
from datetime import date, timedelta
import math
import random
from .db import sql, initialize

def synthetic_data(weeks=104, seed=42):
    rng = random.Random(seed)
    stores = [(f"S{i}", region, capacity) for i, (region, capacity) in enumerate(
        [("North", 130), ("South", 180), ("West", 150), ("East", 210)], 1)]
    start = date(2023, 1, 2)
    sales = []
    for sid, _, capacity in stores:
        for i in range(weeks):
            week = start + timedelta(weeks=i)
            demand = capacity * (0.70 + 0.12 * math.sin(2*math.pi*i/52)) + i*0.22 + rng.gauss(0, 8)
            sales.append((sid, week.isoformat(), max(0, round(demand))))
    return stores, sales

def ingest(con, stores, sales):
    """Validate keys, dates, and nonnegative demand before any write."""
    ids = [row[0] for row in stores]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Store IDs must be distinct and nonempty")
    if any(not sid or not region or isinstance(capacity, bool) or not isinstance(capacity, int)
           or capacity <= 0 for sid, region, capacity in stores):
        raise ValueError("Invalid store metadata")
    seen = set()
    for sid, week, units in sales:
        parsed = date.fromisoformat(week)
        if (sid not in ids or parsed.weekday() != 0 or parsed.isoformat() != week
            or isinstance(units, bool) or not isinstance(units, int) or units < 0
            or (sid, week) in seen):
            raise ValueError("Invalid or duplicate weekly sales row")
        seen.add((sid, week))
    initialize(con)
    for row in stores:
        sql(con, """INSERT INTO stores VALUES (?, ?, ?) ON CONFLICT(store_id)
            DO UPDATE SET region=excluded.region, capacity=excluded.capacity""", row)
    # Revisions are allowed explicitly because this is an upsert demo.
    for row in sales:
        sql(con, """INSERT INTO weekly_sales VALUES (?, ?, ?) ON CONFLICT(store_id, week)
            DO UPDATE SET units=excluded.units""", row)
