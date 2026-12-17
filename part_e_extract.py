
import pandas as pd
import json
from pathlib import Path

from contract import build_prompt, parse, check, clean_for_prompt
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    feedback = ""
    failure_reason = ""
    attempts_used = 0
    prompt_chars = 0

    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt

        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)

        except ValueError as e:
            failure_reason = "parse"
            feedback = (
                "Your previous response was invalid: "
                + str(e)
            )
            continue
        problems = check(result)

        if problems:
            failure_reason = "; ".join(problems)
            feedback = (
                "Your previous response was invalid: "
                + failure_reason
            )
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempts_used,
            "failure_reason": "",
            "result": result,
            "prompt_chars": prompt_chars
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": attempts_used,
        "failure_reason": failure_reason,
        "result": None,
        "prompt_chars": prompt_chars
    }


def run_extraction_experiment():

    # Step 1: Load and prepare the 300-ticket sample
    tickets = pd.read_csv("data/clean/tickets.csv")

    tickets = tickets.sort_values(
        by="ticket_id",
        ascending=True
    )

    sample = tickets[:300]

    tradeoff_results = []
    results_for_two_attempts = []

    # Step 2: Measure prompt cleaning
    chars_before = sum(
        len(str(text)) for text in sample["text"]
    )

    chars_after = sum(
        len(clean_for_prompt(str(text)))
        for text in sample["text"]
    )

    reduction_pct = (
        (chars_before - chars_after) / chars_before
    ) * 100

    prompt_cleaning = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(reduction_pct, 2)
    }

    # Step 3: Run experiments with 1, 2 and 3 attempts
    for max_attempts in [1, 2, 3]:

        run_results = []

        for _, row in sample.iterrows():

            ticket_id = row["ticket_id"]
            text = clean_for_prompt(str(row["text"]))
            category = row["category"]

            result = extract(
                ticket_id,
                text,
                max_attempts
            )

            result["category"] = category

            run_results.append(result)

        # Step 4: Calculate trade-off metrics
        accepted = sum(
            1 for result in run_results
            if result["status"] == "accepted"
        )

        rejected = sum(
            1 for result in run_results
            if result["status"] == "rejected"
        )

        mean_attempts = (
            sum(result["attempts"] for result in run_results)
            / len(run_results)
        )

        total_prompt_chars = sum(
            result["prompt_chars"] for result in run_results
        )

        tradeoff_results.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": mean_attempts,
            "prompt_chars": total_prompt_chars
        })

        # Keep individual results from the two-attempt experiment
        if max_attempts == 2:
            results_for_two_attempts = run_results

    # Step 5: Save extraction trade-off results
    output_path = Path("outputs")
    output_path.mkdir(exist_ok=True)

    tradeoff_df = pd.DataFrame(tradeoff_results)

    tradeoff_df.to_csv(
        output_path / "extraction_tradeoff.csv",
        index=False
    )

    print("\nExtraction Trade-off Results:")
    print(tradeoff_df)

    # Step 6: Create extraction_results.csv
    extraction_records = []

    for result in results_for_two_attempts:

        if result["status"] == "accepted":
            issue_type = result["result"]["issue_type"]
            urgency = result["result"]["urgency"]
        else:
            issue_type = ""
            urgency = ""

        extraction_records.append({
            "ticket_id": result["ticket_id"],
            "status": result["status"],
            "attempts": result["attempts"],
            "failure_reason": result["failure_reason"],
            "issue_type": issue_type,
            "urgency": urgency
        })

    extraction_df = pd.DataFrame(
        extraction_records,
        columns=[
            "ticket_id",
            "status",
            "attempts",
            "failure_reason",
            "issue_type",
            "urgency"
        ]
    )

    extraction_df.to_csv(
        output_path / "extraction_results.csv",
        index=False
    )

    # Step 7: Save prompt cleaning results
    with open(
        output_path / "prompt_cleaning.json",
        "w"
    ) as file:
        json.dump(prompt_cleaning, file, indent=4)

    # Step 8: Calculate issue type agreement
    category_mapping = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    accepted_results = [
        result for result in results_for_two_attempts
        if result["status"] == "accepted"
    ]

    matching_results = sum(
        1 for result in accepted_results
        if result["result"]["issue_type"]
        == category_mapping.get(result["category"])
    )

    issue_type_agreement = (
        matching_results / len(accepted_results)
    )

    extraction_quality = {
        "accepted": len(accepted_results),
        "issue_type_agreement": round(
            issue_type_agreement, 4
        )
    }

    # Step 9: Save extraction quality results
    with open(
        output_path / "extraction_quality.json",
        "w"
    ) as file:
        json.dump(extraction_quality, file, indent=4)

    print("\nPrompt Cleaning:")
    print(prompt_cleaning)

    print("\nExtraction Quality:")
    print(extraction_quality)

    print("\nExtraction Results:")
    print(extraction_df.head())

    return tradeoff_df


if __name__ == "__main__":
    run_extraction_experiment()
