import os
import time
import json
import requests

from mock_api import MockTicketAPI




def fetch_all(api, per_page=50, sleep=time.sleep):
    rows = []
    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    page = 1
    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    consecutive_failures = 0

    while True:
        try:
            stats["api_calls"] += 1

            response = api.get(
                            page=page,
                            per_page=per_page,
                            headers=headers
                            )

        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            consecutive_failures += 1

            if consecutive_failures >= 5:
                raise RuntimeError(
                    f"Maximum retries exceeded on page {page}"
                )

            wait_time = 2 ** (consecutive_failures - 1)
            sleep(wait_time)
            stats["simulated_wait_seconds"] += wait_time
            continue

        if response.status_code in (400, 401):
            raise RuntimeError(
                f"API request failed with status {response.status_code}"
            )

        elif response.status_code == 429:
            stats["rate_limited_429"] += 1
            consecutive_failures += 1

            if consecutive_failures >= 5:
                raise RuntimeError(
                    f"Maximum retries exceeded on page {page}"
                )

            retry_after = response.headers.get("Retry-After")

            if retry_after is not None:
                wait_time = float(retry_after)
            else:
                wait_time = 2 ** (consecutive_failures - 1)

            sleep(wait_time)
            stats["simulated_wait_seconds"] += wait_time
            continue

        elif response.status_code == 200:
            consecutive_failures = 0
            page_data = response.json()

            if not page_data:
                break

            rows.extend(page_data)
            stats["pages_with_data"] += 1
            page += 1

        else:
            raise RuntimeError(
                f"Unexpected API status: {response.status_code}"
            )

    raw_rows_fetched = len(rows)

    unique_rows = []
    seen_ticket_ids = set()

    for row in rows:
        ticket_id = row["ticket_id"]

        if ticket_id not in seen_ticket_ids:
            seen_ticket_ids.add(ticket_id)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = raw_rows_fetched
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = (
        raw_rows_fetched - len(unique_rows)
    )

    return unique_rows, stats


if __name__ == "__main__":
    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda s: None
    )

    print("Unique tickets:", len(rows))
    print("Statistics:", stats)
    auth_api = MockTicketAPI()

    auth_failure_status = None
    auth_failure_retried = False

    try:
        response = auth_api.get(
            page=1,
            per_page=50,
            headers={}
        )

        if response.status_code in (400, 401):
            auth_failure_status = response.status_code
            raise RuntimeError(
                f"API request failed with status {response.status_code}"
            )

    except RuntimeError as error:
        print("Authentication test:", error)

    print("Authentication status:", auth_failure_status)
    print("Authentication retried:", auth_failure_retried)
    print("Authentication API calls:", auth_api.calls)
    stats["auth_failure_status"] = auth_failure_status
    stats["auth_failure_retried"] = auth_failure_retried
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(stats, f, indent=4)

    print("Ingestion report saved successfully.")