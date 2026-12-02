"""Step 2: generate rider-style questions from snapshot alerts, labeled with
the alert id(s) that correctly answer them.

Usage:
  python3 generate_questions.py --pilot 10        # pilot: sample 10 alerts, ~2-3 Q each
  python3 generate_questions.py --all              # full run over every alert in the snapshot

Writes/appends to questions.jsonl: {question, expected_alert_ids, source, split}
split is left as "unsplit" here; the dev/test split happens in a separate step so it's
not re-done every time this script reruns.
"""
import argparse
import json
import os
import random
import re

from dotenv import load_dotenv
from google import genai

from eval_lib import load_snapshot, HERE
from llm_utils import call_gemini, print_running_total, BudgetExceeded

load_dotenv("/Users/junzeke/transit-rag-project/.env")

GEN_MODEL = "gemini-3.5-flash-lite"
OUT_PATH = os.path.join(HERE, "questions.jsonl")

PROMPT_TEMPLATE = """You are creating evaluation questions for a transit-alert assistant that answers
rider questions about NYC subway service alerts. Below is ONE real service alert.

Write 2-3 short, realistic questions a rider might actually type into the assistant, where the
correct answer must come from THIS alert (and no other alert would be needed to answer them).
Vary phrasing: some specific ("Is the C line suspended?"), some vaguer ("what's going on with the C
train"). Do not mention the alert text verbatim; paraphrase like a rider who hasn't read the alert.

Alert id: {alert_id}
Alert routes: {routes}
Alert header: {header}
Alert description: {desc}

Respond with ONLY a JSON array of strings, e.g. ["question 1", "question 2"]. No other text.
"""

# Out-of-scope / no-active-alert negatives. These don't need an LLM call: we know by
# construction that the snapshot (NYC subway GTFS-rt alerts only) has no answer for them.
HANDWRITTEN_NEGATIVES = [
    # subway lines/shuttles with no alert in this snapshot
    "Is the S 42nd St shuttle running normally?",
    "Is the Franklin Ave shuttle on a normal schedule?",
    "Any issues with the Rockaway Park shuttle right now?",
    # other transit systems the subway-alerts feed has no data on
    "Are there any delays on the Long Island Rail Road right now?",
    "Is Metro-North on schedule today?",
    "Is the PATH train running on time?",
    "Are there any issues with the Staten Island Ferry?",
    "Is the M60 bus running on schedule?",
    "Is NJ Transit having any delays into Penn Station?",
    "Is the AirTrain to JFK running normally?",
    "Is the Roosevelt Island Tram operating today?",
    "Any Amtrak delays out of Penn Station right now?",
    "Is Citibike having any outages near Union Square?",
    "Is the B52 bus on time right now?",
    "Are there delays on the Q58 bus?",
    "Is Access-A-Ride running on schedule today?",
    "Any issues with SEPTA service to Philadelphia?",
    "Is the ferry from Wall St to Rockaway running today?",
    # unrelated-to-alerts questions about the subway (fares, policy, non-service info)
    "How much is a subway fare right now?",
    "Does the subway accept tap-to-pay at every station?",
    "What time does the subway stop running overnight?",
    "Is there a senior discount on MetroCard refills?",
    "When does the Second Avenue Subway phase 2 extension open?",
    "Can I bring a bike on the subway during rush hour?",
]


def parse_json_array(text):
    text = text.strip()
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON array found in response: {text[:200]}")
    return json.loads(match.group(0))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", type=int, help="sample this many alerts")
    g.add_argument("--all", action="store_true", help="run over every alert")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    snapshot = load_snapshot()
    alerts = snapshot["alerts"]

    random.seed(args.seed)
    sample = alerts if args.all else random.sample(alerts, min(args.pilot, len(alerts)))

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    rows = []
    for a in sample:
        prompt = PROMPT_TEMPLATE.format(
            alert_id=a["id"],
            routes=", ".join(a["routes"]) or "(none listed)",
            header=a["header_text"],
            desc=a.get("description_text") or "(none)",
        )
        try:
            text = call_gemini(client, GEN_MODEL, prompt, tag="generate_questions")
        except BudgetExceeded as e:
            print(f"STOPPING: {e}")
            break
        try:
            questions = parse_json_array(text)
        except ValueError as e:
            print(f"  [skip] couldn't parse response for {a['id']}: {e}")
            continue
        for q in questions:
            rows.append({
                "question": q,
                "expected_alert_ids": [a["id"]],
                "source_alert_id": a["id"],
                "source": "generated",
                "split": "unsplit",
            })
        print(f"{a['id']}: {len(questions)} questions")

    existing_questions = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            for line in f:
                if line.strip():
                    existing_questions.add(json.loads(line)["question"])

    for q in HANDWRITTEN_NEGATIVES:
        if q in existing_questions:
            continue
        rows.append({
            "question": q,
            "expected_alert_ids": [],
            "source_alert_id": None,
            "source": "generated_negative",
            "split": "unsplit",
        })

    with open(OUT_PATH, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"\nWrote {len(rows)} questions to {OUT_PATH}")
    print_running_total(tag_filter="generate_questions")


if __name__ == "__main__":
    main()
