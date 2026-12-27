"""Part A, Task 2: fetch every support ticket from the paginated, rate-limited service.

Usage: python part_a_ingest.py
Writes outputs/ingest_report.json. part_a_clean.py reuses ingest() to get the tickets.
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILURES = 5  # consecutive failures allowed on one page before giving up


class ApiStatusError(RuntimeError):
    """An HTTP error that retrying cannot fix (for example 400 or 401)."""

    def __init__(self, status_code):
        super().__init__("ticket service answered HTTP %d" % status_code)
        self.status_code = status_code


def auth_headers():
    """Build the Authorization header; the token comes from the environment and is never printed."""
    return {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}


def new_stats():
    """Return the empty counters that request_page() fills in."""
    return {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0, "waits": []}


def request_page(api, page, per_page, headers, sleep, stats):
    """Return the rows of one page, retrying on 429 and on timeouts.

    The wait is the Retry-After header when the service sends one, otherwise 1, 2, 4, ... seconds.
    Any other error status raises ApiStatusError at once, because repeating a bad request or a
    wrong key gives the same answer again.
    """
    failures = 0
    while True:
        stats["api_calls"] += 1
        retry_after = None
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
        else:
            if response.ok:
                return response.json()
            if response.status_code != 429:
                raise ApiStatusError(response.status_code)
            stats["rate_limited_429"] += 1
            # Exact capitalisation matters: the stand-in returns a plain, case-sensitive dict.
            retry_after = response.headers.get("Retry-After")
        failures += 1
        if failures >= MAX_FAILURES:
            raise RuntimeError("page %d failed %d times in a row" % (page, failures))
        wait = float(retry_after) if retry_after is not None else 2 ** (failures - 1)
        stats["waits"].append(wait)
        sleep(wait)


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch page 1, 2, 3, ... until the first empty page. Return (rows, stats)."""
    rows, stats, page = [], new_stats(), 1
    while True:
        batch = request_page(api, page, per_page, auth_headers(), sleep, stats)
        if not batch:
            return rows, stats
        stats["pages_with_data"] += 1
        rows.extend(batch)
        page += 1


def drop_repeated_tickets(rows):
    """Keep the first row of every ticket_id (paging can deliver a ticket twice)."""
    unique = {}
    for row in rows:
        unique.setdefault(row["ticket_id"], row)
    return list(unique.values())


def ingest():
    """Fetch and de-duplicate all tickets without really sleeping. Return (raw_rows, tickets, stats)."""
    raw_rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    return raw_rows, drop_repeated_tickets(raw_rows), stats


def probe_auth_failure():
    """Call the service once without the header. Return (status seen, whether our code retried)."""
    stats = new_stats()
    try:
        request_page(MockTicketAPI(), 1, 50, None, lambda s: None, stats)
    except ApiStatusError as err:
        return err.status_code, stats["api_calls"] > 1
    raise RuntimeError("the service accepted a request without a token")


def main():
    """Run the ingestion and write outputs/ingest_report.json."""
    raw_rows, tickets, stats = ingest()
    auth_status, auth_retried = probe_auth_failure()
    report = {
        "raw_rows_fetched": len(raw_rows),
        "unique_tickets": len(tickets),
        "duplicates_removed": len(raw_rows) - len(tickets),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": int(sum(stats["waits"])),
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
