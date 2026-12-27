"""Part B, Task 4: check that SQL, pandas and DuckDB give the same answers, and time them.

Usage: python part_b_reconcile.py   (after build_db.py and run_queries.py)

Why the comparison allows 0.01 + 1e-9 and not a plain 0.01: SQL rounds a half away from zero while
pandas rounds it to the even digit, so the engines can differ by 0.01 on an exact half. For S1861,
SQLite says -15.63 and pandas -15.62, and in floating point abs(-15.63 - -15.62) is
0.010000000000001563, slightly more than 0.01.
"""
import re
import shutil
import statistics
import time

import duckdb
import numpy as np
import pandas as pd

from build_db import connect

TOLERANCE = 0.01 + 1e-9
TIMING_RUNS = 5


def named_query(name):
    """Return the text of one named query from queries.sql, so the SQL lives in one place only."""
    with open("queries.sql", encoding="utf-8") as f:
        parts = re.split(r"^-- name: (\w+)\s*$", f.read(), flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))[name].strip().rstrip(";")


def pandas_q02(subs):
    """Subscribers, average charges and churn rate per plan."""
    out = subs.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                      avg_charges_inr=("monthly_charges_inr", "mean"),
                                      churn_rate_pct=("churned", "mean")).reset_index()
    out["churn_rate_pct"] *= 100
    return out.round(2)


def pandas_q03(subs, plans):
    """Subscriber count of every plan, including the plan nobody uses."""
    joined = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    return joined.groupby(["plan_id", "plan_name"])["subscriber_id"].count().rename("subscribers").reset_index()


def pandas_q05(tickets):
    """Billing and router subscribers, counted with Python sets."""
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pandas_q07(subs):
    """Top three subscribers by charges in each city, with the three kinds of ranking."""
    df = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    charges = df.groupby("city")["monthly_charges_inr"]
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = charges.rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = charges.rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = charges.transform("mean").round(2)
    return df.loc[df["row_num"] <= 3, ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk",
                                       "city_avg_charges_inr"]]


def pandas_q08(usage):
    """October usage, September usage, the change in percent and the three-month average."""
    df = usage.sort_values(["subscriber_id", "month"]).copy()
    by_sub = df.groupby("subscriber_id")["data_gb"]
    df["usage_sep_gb"] = by_sub.shift(1)
    df["usage_3m_avg_gb"] = by_sub.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True).round(2)
    df["usage_change_pct"] = (100 * (df["data_gb"] - df["usage_sep_gb"]) / df["usage_sep_gb"]).round(2)
    df = df[df["month"] == "2026-10"].rename(columns={"data_gb": "usage_oct_gb"})
    return df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]


def duckdb_query(name, subscribers, monthly_usage):
    """Run a named query in DuckDB, which reads the DataFrame arguments as tables by their name."""
    return duckdb.sql(named_query(name)).df()


def frames_match(a, b):
    """True when both results have the same columns, rows and order; numbers may differ by 0.01."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            same = np.isclose(a[col].to_numpy(float), b[col].to_numpy(float), atol=TOLERANCE, rtol=0)
        else:
            same = a[col].astype(str).to_numpy() == b[col].astype(str).to_numpy()
        if not same.all():
            return False
    return True


def median_seconds(func):
    """Return the median run time of a function; one run alone would be noisy."""
    times = []
    for _ in range(TIMING_RUNS):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return round(statistics.median(times), 5)


def main():
    """Write the reconciliation, the timing table, the q01 row count and the feature table."""
    con = connect()
    subs = pd.read_csv("data/clean/subscribers.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    plans = pd.read_csv("data/plans.csv")

    def sqlite(name):
        return pd.read_sql_query(named_query(name), con)

    checks = [
        ("q02_plan_summary", "pandas", pandas_q02(subs)),
        ("q03_plan_leftjoin", "pandas", pandas_q03(subs, plans)),
        ("q05_set_operations", "pandas", pandas_q05(tickets)),
        ("q07_top_per_city", "pandas", pandas_q07(subs)),
        ("q08_usage_trend", "pandas", pandas_q08(usage)),
        ("q07_top_per_city", "duckdb", duckdb_query("q07_top_per_city", subs, usage)),
    ]
    rows = []
    for name, engine, other in checks:
        ours = sqlite(name)
        rows.append((name.split("_")[0], engine, len(ours), len(other), str(frames_match(ours, other)).lower()))
    reconciliation = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
    reconciliation.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    timings = []
    for name, pandas_version in [("q07_top_per_city", lambda: pandas_q07(subs)),
                                 ("q08_usage_trend", lambda: pandas_q08(usage))]:
        short = name.split("_")[0]
        timings.append(("sqlite", short, median_seconds(lambda: sqlite(name))))
        timings.append(("pandas", short, median_seconds(pandas_version)))
        timings.append(("duckdb", short, median_seconds(lambda: duckdb_query(name, subs, usage))))
    comparison = pd.DataFrame(timings, columns=["engine", "query", "seconds"])
    comparison.to_csv("outputs/engine_comparison.csv", index=False)

    unpaged = re.sub(r"\s*LIMIT \d+ OFFSET \d+\s*$", "", named_query("q01_filter"))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % len(pd.read_sql_query(unpaged, con)))
    con.close()

    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
    print(reconciliation.to_string(index=False))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
