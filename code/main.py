#!/usr/bin/env python3
"""
main.py — HackerRank Orchestrate: Multi-Domain Support Triage Agent
Entry point. Reads support_tickets/support_tickets.csv and writes
support_tickets/output.csv.

Run:
    python code/main.py
"""

import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agent import TriageAgent

REPO_ROOT = Path(__file__).parent.parent
INPUT_CSV = REPO_ROOT / "support_tickets" / "support_tickets.csv"
OUTPUT_CSV = REPO_ROOT / "support_tickets" / "output.csv"

OUTPUT_COLUMNS = ["status", "product_area", "response", "justification", "request_type"]


def _safe_str(val):
    return (val or "").strip()


def main():
    if not INPUT_CSV.exists():
        print(f"[error] Input file not found: {INPUT_CSV}")
        sys.exit(1)

    agent = TriageAgent()

    rows = []
    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"\n[main] Processing {len(rows)} tickets …\n")

    results = []
    for i, row in enumerate(rows, 1):
        issue = _safe_str(row.get("Issue", row.get("issue", "")))
        subject = _safe_str(row.get("Subject", row.get("subject", "")))
        company = _safe_str(row.get("Company", row.get("company", "None")))

        print(f"[{i:02d}/{len(rows)}] {company!r} | {(subject or issue)[:60]!r}")

        t0 = time.time()
        try:
            result = agent.triage(issue, subject, company)
        except Exception as exc:
            print(f"       ERROR: {exc}")
            result = {
                "status": "escalated",
                "product_area": "general_support",
                "response": "An internal error occurred. This ticket has been escalated.",
                "justification": f"Processing error: {exc}",
                "request_type": "product_issue",
            }

        elapsed = time.time() - t0
        print(f"       -> status={result['status']:10s} | area={result['product_area']:25s} | "
              f"type={result['request_type']:15s} | {elapsed:.2f}s")

        results.append(result)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[main] Written {len(results)} rows -> {OUTPUT_CSV}")
    replied = sum(1 for r in results if r["status"] == "replied")
    escalated = sum(1 for r in results if r["status"] == "escalated")
    print(f"       replied={replied}  escalated={escalated}")


if __name__ == "__main__":
    main()
