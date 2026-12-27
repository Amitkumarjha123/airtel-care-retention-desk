"""Part E5: which 25 tickets should the team handle first, with and without the churn scores?

Usage: python part_e_queue.py   (after part_d_model.py and part_e_extract.py)
"""
import json

import pandas as pd

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def load_tickets():
    """Join the accepted extractions with the ticket dates and the churn scores."""
    results = pd.read_csv("outputs/extraction_results.csv")
    accepted = results.loc[results["status"] == "accepted", ["ticket_id", "issue_type", "urgency"]]
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    df = accepted.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    df["urgency_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["band_rank"] = df["risk_band"].map(BAND_ORDER)
    return df


def churn_rate(queue, churned):
    """Return (distinct subscribers, share of them who really churned)."""
    subscribers = queue["subscriber_id"].unique()
    return len(subscribers), float(churned.loc[subscribers].mean())


def main():
    """Build both queues, write the risk-aware one and compare them."""
    df = load_tickets()
    # ticket_id is unique, so sorting on the whole key leaves no ties.
    urgency_only = df.sort_values(["urgency_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["urgency_rank", "band_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)

    churned = pd.read_csv("outputs/subscriber_features.csv").set_index("subscriber_id")["churned"]
    base = float(churned.mean())
    urgent_n, urgent_rate = churn_rate(urgency_only, churned)
    risk_n, risk_rate = churn_rate(risk_aware, churned)
    evaluation = {
        "base_churn_rate": round(base, 4),
        "urgency_only_distinct_subscribers": urgent_n,
        "urgency_only_churn_rate": round(urgent_rate, 4),
        "risk_aware_distinct_subscribers": risk_n,
        "risk_aware_churn_rate": round(risk_rate, 4),
        "risk_aware_lift": round(risk_rate / base, 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
