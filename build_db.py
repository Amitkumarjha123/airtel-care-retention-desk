"""Part B, Tasks 1 and 2: build data/care.db from the clean files and prove the constraints work.

Usage: python build_db.py
Writes outputs/db_counts.csv and outputs/constraint_tests.csv.
"""
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"
# Parents come before children, so every foreign key already exists when it is referenced.
SOURCES = {
    "plans": "data/plans.csv",
    "agents": "data/agents.csv",
    "subscribers": "data/clean/subscribers.csv",
    "tickets": "data/clean/tickets.csv",
    "monthly_usage": "data/clean/monthly_usage.csv",
}
REPORT_ORDER = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]


def connect(path=DB_PATH):
    """Open the database with foreign keys enforced (SQLite leaves them off by default)."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def insert(con, table, record):
    """Insert one record (a dict) with a parameterised statement."""
    columns = ", ".join(record)
    marks = ", ".join("?" for _ in record)
    con.execute("INSERT INTO %s (%s) VALUES (%s)" % (table, columns, marks), list(record.values()))


def load_table(con, table, path):
    """Load the columns that exist in both the CSV file and the table; empty cells become NULL."""
    df = pd.read_csv(path, dtype={"phone": str})
    if table == "subscribers":
        df["autopay"] = df["autopay"].map({"Yes": 1, "No": 0})
    table_columns = [row[1] for row in con.execute("PRAGMA table_info(%s)" % table)]
    df = df[[c for c in table_columns if c in df.columns]]
    df.to_sql(table, con, if_exists="append", index=False)


def build():
    """Create the database from scratch, load the five tables and return the connection."""
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    for table, path in SOURCES.items():
        load_table(con, table, path)
    con.commit()
    return con


def constraint_tests(con):
    """Try five inserts that must fail and one that uses the defaults; undo every one of them."""
    good = {"subscriber_id": "S9000", "name": "Test Person", "phone": "0000000000", "city": "Delhi", "plan_id": "P01",
            "contract": "one-year", "tenure_months": 12, "monthly_charges_inr": 299, "autopay": 0,
            "retention_offer_declined": 0, "churned": 0}
    used_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    ticket = {"ticket_id": "T9999", "subscriber_id": "S9999", "created_at": "2026-10-31T10:00:00",
              "category": "billing", "channel": "app", "priority": "Low", "city": "Delhi", "agent_id": "A01",
              "text": "constraint test"}
    bad_inserts = [
        ("fk_unknown_plan", "subscribers", {**good, "plan_id": "P99"}),
        ("pk_duplicate", "subscribers", {**good, "subscriber_id": "S0001"}),
        ("unique_phone", "subscribers", {**good, "phone": used_phone}),
        ("not_null_name", "subscribers", {**good, "name": None}),
        ("fk_unknown_subscriber", "tickets", ticket),
    ]
    rows = []
    for test, table, record in bad_inserts:
        try:
            insert(con, table, record)
            rows.append((test, "false", ""))
        except sqlite3.IntegrityError as err:
            rows.append((test, "true", str(err)))
        finally:
            con.rollback()
    insert(con, "subscribers", good)  # country and support_calls_30d are left out on purpose
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9000'").fetchone()
    con.rollback()
    rows.append(("defaults", "false", "country=%s;support_calls_30d=%s" % (country, calls)))
    return pd.DataFrame(rows, columns=["test", "raised", "message"])


def main():
    """Build the database, run the constraint tests and write both reports."""
    os.makedirs("outputs", exist_ok=True)
    con = build()
    tests = constraint_tests(con)
    # Counted after the tests, so the file also shows that every test insert was rolled back.
    counts = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in REPORT_ORDER]
    con.close()
    tests.to_csv("outputs/constraint_tests.csv", index=False)
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    print(counts)
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
