"""Part E1: extract structured data from 300 tickets, retry with feedback, and measure the retries.

Usage: python part_e_extract.py
"""
import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

SAMPLE_SIZE = 300
RESULTS_MAX_ATTEMPTS = 2
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Ask the model for JSON, up to max_attempts times, telling it each time what was wrong.

    Returns a dictionary with status, attempts, failure_reason, result and prompt_chars. A ticket
    that still fails after the last attempt is rejected; it never stops the run.
    """
    feedback, prompt_chars, reason = "", 0, ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as err:
            reason, details = "parse", "not a plain JSON object (%s)" % err
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                        "prompt_chars": prompt_chars}
            reason, details = "validation", "; ".join(problems)
        feedback = "Your previous response was invalid: " + details
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": {},
            "prompt_chars": prompt_chars}


def run_sample(tickets, max_attempts):
    """Extract every ticket of the sample and return one row per ticket."""
    rows = []
    for ticket in tickets.itertuples():
        outcome = extract(ticket.ticket_id, ticket.clean_text, max_attempts)
        result = outcome.pop("result")
        rows.append({"ticket_id": ticket.ticket_id, **outcome, "issue_type": result.get("issue_type", ""),
                     "urgency": result.get("urgency", "")})
    return pd.DataFrame(rows)


def write_json(name, data):
    """Write a dictionary to outputs/<name>.json and print it."""
    with open("outputs/%s.json" % name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(name, data)


def main():
    """Measure one, two and three attempts, then write the four extraction reports."""
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(SAMPLE_SIZE).copy()
    tickets["clean_text"] = tickets["text"].map(clean_for_prompt)

    runs = {n: run_sample(tickets, n) for n in (1, 2, 3)}
    tradeoff = pd.DataFrame([{
        "max_attempts": n, "accepted": int((run["status"] == "accepted").sum()),
        "rejected": int((run["status"] == "rejected").sum()),
        "mean_attempts": round(run["attempts"].sum() / len(run), 4),
        "prompt_chars": int(run["prompt_chars"].sum())} for n, run in runs.items()])
    tradeoff.to_csv("outputs/extraction_tradeoff.csv", index=False)
    print(tradeoff.to_string(index=False))

    results = runs[RESULTS_MAX_ATTEMPTS]
    results[["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]].to_csv(
        "outputs/extraction_results.csv", index=False)

    before, after = int(tickets["text"].str.len().sum()), int(tickets["clean_text"].str.len().sum())
    write_json("prompt_cleaning", {"chars_before": before, "chars_after": after,
                                   "reduction_pct": round(100 * (before - after) / before, 2)})

    accepted = results[results["status"] == "accepted"].merge(tickets[["ticket_id", "category"]], on="ticket_id")
    agreement = (accepted["issue_type"] == accepted["category"].map(CATEGORY_TO_ISSUE)).mean()
    write_json("extraction_quality", {"accepted": len(accepted), "issue_type_agreement": round(float(agreement), 4)})


if __name__ == "__main__":
    main()
