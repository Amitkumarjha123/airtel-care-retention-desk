"""Part A, Tasks 3 to 6: audit, validate and clean the raw data, and price the imputation choice.

Usage: python part_a_clean.py
Writes data/clean/*.csv and the audit, validation, rejection, cleaning and imputation reports.
"""
import hashlib
import json
import os
import random
from collections import Counter

import numpy as np
import pandas as pd

from part_a_ingest import ingest
from schema_check import MISSING, SCHEMA, validate_record

RAW_PATH = "data/raw_subscribers.csv"
CLEAN_PATH = "data/clean/subscribers.csv"
IMPUTED = ["tenure_months", "monthly_charges_inr", "support_calls_30d"]
CLEAN_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
    "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
    "signup_date_invalid"]
TICKET_COLUMNS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id",
                  "resolution_hours", "text"]


def read_text(path):
    """Read a CSV as plain strings so that placeholders such as NA stay visible."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def parse_dates(column):
    """Parse YYYY-MM-DD dates; anything unreadable becomes missing."""
    return pd.to_datetime(column, format="%Y-%m-%d", errors="coerce")


# ---------------------------------------------------------------- Task 3: audit
def audit(raw, plan_ids):
    """Count what is wrong in the raw export, before anything is changed."""
    missing = raw.apply(lambda col: col.str.strip().isin(MISSING))
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    usable = tenure.between(1, 72) & (charges > 0)
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", raw.duplicated().sum()),
        ("key_duplicate_rows_after_exact", raw.drop_duplicates().duplicated("subscriber_id").sum()),
        ("missing_tenure_months", missing["tenure_months"].sum()),
        ("missing_monthly_charges_inr", missing["monthly_charges_inr"].sum()),
        ("missing_support_calls_30d", missing["support_calls_30d"].sum()),
        ("missing_plan_id", missing["plan_id"].sum()),
        ("contract_distinct_raw", raw["contract"].nunique()),
        ("city_distinct_raw", raw["city"].nunique()),
        ("tenure_out_of_range", (tenure.notna() & ~tenure.between(1, 72)).sum()),
        ("monthly_charges_not_positive", (charges <= 0).sum()),
        ("billing_total_mismatch", (usable & (total != tenure * charges)).sum()),
        ("unparseable_signup_date", parse_dates(raw["signup_date"]).isna().sum()),
        ("unknown_plan_id", (~missing["plan_id"] & ~raw["plan_id"].str.strip().isin(plan_ids)).sum()),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# ---------------------------------------------------------------- Task 4: validation report
def validation_rows(stage, frame):
    """Validate every record and return the report rows (stage, field, rule, violations)."""
    counts, bad_rows = Counter(), 0
    for record in frame.to_dict("records"):
        problems = validate_record(record, SCHEMA)
        counts.update(problems)
        bad_rows += bool(problems)
    rows = [(stage, field, rule, n) for (field, rule), n in sorted(counts.items())]
    return rows + [(stage, "ALL", "rows_with_any_violation", bad_rows)]


# ---------------------------------------------------------------- Task 5: cleaning rules
def trim_text(df):
    """Rule 1: trim every column and collapse repeated inner spaces."""
    return df.apply(lambda col: col.str.split().str.join(" "))


def mark_missing(df):
    """Rule 2: turn placeholders into missing values, except in cancellation_reason."""
    df = df.copy()
    for col in df.columns.drop("cancellation_reason"):
        df[col] = df[col].mask(df[col].isin(MISSING))
    return df


def normalise_text(df):
    """Rule 3: one spelling per name, phone, contract and city."""
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace("mnth-to-month", "month-to-month"))
    df["city"] = df["city"].str.title()
    return df


def drop_duplicates(df):
    """Rule 4: drop exact copies, then keep the latest row per subscriber (ties: later in the file)."""
    exact = df.drop_duplicates()
    latest = exact.sort_values("last_updated", kind="stable").drop_duplicates("subscriber_id", keep="last")
    return latest.sort_index(), len(df) - len(exact), len(exact) - len(latest)


def reject_bad_plans(df, plan_ids):
    """Rule 5: split off rows whose plan_id is missing or not in plans.csv."""
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plan_ids)
    reasons = pd.Series(np.where(missing, "missing_plan_id", "unknown_plan_id"), index=df.index)
    bad = missing | unknown
    rejected = pd.DataFrame({"entity": "subscriber", "record_id": df.loc[bad, "subscriber_id"],
                             "reason": reasons[bad]})
    return df[~bad].copy(), rejected


def convert_and_impute(df):
    """Rules 6 and 7: convert numbers, blank impossible values, then fill the gaps and flag them."""
    df = df.copy()
    for col in IMPUTED + ["total_billed_inr", "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col])
    df["tenure_months"] = df["tenure_months"].where(df["tenure_months"].between(1, 72))
    df["monthly_charges_inr"] = df["monthly_charges_inr"].where(df["monthly_charges_inr"] > 0)
    for col in IMPUTED:
        df[col + "_imputed"] = df[col].isna()
    for col in ["tenure_months", "support_calls_30d"]:
        df[col] = df[col].fillna(df[col].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    # A column that held missing values is float64; cast back so the file says 30 and not 30.0.
    integers = ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]
    df[integers] = df[integers].astype(int)
    return df


def flag_dates_and_bills(df):
    """Rules 8 and 9: blank unreadable dates and flag totals that do not add up (never change them)."""
    df = df.copy()
    dates = parse_dates(df["signup_date"])
    df["signup_date_invalid"] = dates.isna()
    df["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")
    comparable = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = comparable & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def clean_subscribers(plan_ids):
    """Run rules 1 to 10 on a fresh read of the raw file and write data/clean/subscribers.csv."""
    df = normalise_text(mark_missing(trim_text(read_text(RAW_PATH))))
    df, exact_dropped, stale_dropped = drop_duplicates(df)
    df, rejected = reject_bad_plans(df, plan_ids)
    df = flag_dates_and_bills(convert_and_impute(df))
    df = df.sort_values("subscriber_id").reset_index(drop=True)[CLEAN_COLUMNS]
    df.to_csv(CLEAN_PATH, index=False)
    return df, rejected, exact_dropped, stale_dropped


def clean_tickets(valid_ids):
    """Fetch the tickets, drop those of rejected subscribers and write data/clean/tickets.csv."""
    tickets = pd.DataFrame(ingest()[1])[TICKET_COLUMNS]
    tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    keep = tickets["subscriber_id"].isin(valid_ids)
    clean = tickets[keep].sort_values("ticket_id")
    clean.to_csv("data/clean/tickets.csv", index=False)
    rejected = pd.DataFrame({"entity": "ticket", "record_id": tickets.loc[~keep, "ticket_id"],
                             "reason": "orphan_subscriber"})
    return clean, rejected


def clean_usage(valid_ids):
    """Drop the usage rows of rejected subscribers and write data/clean/monthly_usage.csv."""
    usage = pd.read_csv("data/monthly_usage.csv")
    keep = usage["subscriber_id"].isin(valid_ids)
    clean = usage[keep]
    clean.to_csv("data/clean/monthly_usage.csv", index=False)
    lost = usage[~keep]
    rejected = pd.DataFrame({"entity": "monthly_usage", "record_id": lost["subscriber_id"] + "|" + lost["month"],
                             "reason": "orphan_subscriber"})
    return clean, rejected


def sha256(path):
    """Return the SHA-256 fingerprint of a file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------- Task 6: cost of the imputation choice
def imputation_experiment(subscribers):
    """Hide 200 known charges, guess them three ways and return the mean absolute error of each."""
    known = subscribers[~subscribers["monthly_charges_inr_imputed"]].reset_index(drop=True)
    hidden_rows = random.Random(7).sample(range(len(known)), 200)
    hidden, rest = known.loc[hidden_rows], known.drop(index=hidden_rows)
    charges = rest["monthly_charges_inr"]
    guesses = {
        "global_mean": charges.mean(),
        "global_median": charges.median(),
        "plan_median": hidden["plan_id"].map(rest.groupby("plan_id")["monthly_charges_inr"].median()),
    }
    rows = [(name, round((hidden["monthly_charges_inr"] - guess).abs().mean(), 2)) for name, guess in guesses.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def main():
    """Run Part A end to end and write every report."""
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    plan_ids = set(read_text("data/plans.csv")["plan_id"])
    raw = read_text(RAW_PATH)
    audit(raw, plan_ids).to_csv("outputs/audit_report.csv", index=False)

    clean_subscribers(plan_ids)
    hash_1 = sha256(CLEAN_PATH)
    subscribers, rejected_subs, exact_dropped, stale_dropped = clean_subscribers(plan_ids)
    hash_2 = sha256(CLEAN_PATH)
    if hash_1 != hash_2:
        raise RuntimeError("cleaning is not repeatable: two runs wrote different files")

    report = validation_rows("raw", raw) + validation_rows("clean", read_text(CLEAN_PATH))
    pd.DataFrame(report, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)

    valid_ids = set(subscribers["subscriber_id"])
    tickets, rejected_tickets = clean_tickets(valid_ids)
    usage, rejected_usage = clean_usage(valid_ids)
    pd.concat([rejected_subs, rejected_tickets, rejected_usage]).to_csv("outputs/rejected_rows.csv", index=False)

    log = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected_subs),
        "imputed_tenure_months": int(subscribers["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(subscribers["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(subscribers["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(subscribers["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(subscribers["signup_date_invalid"].sum()),
        "subscribers_out": len(subscribers),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": hash_1,
        "sha256_run2": hash_2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    imputation_experiment(subscribers).to_csv("outputs/imputation_experiment.csv", index=False)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
