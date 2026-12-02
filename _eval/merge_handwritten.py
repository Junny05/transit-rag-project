"""Merge handwritten_questions.jsonl into questions.jsonl. Only run this after you've reviewed
the handwritten set (write_questions.py's summary) and are happy with it - it's a separate,
explicit step on purpose.
"""
import json
import os

from eval_lib import HERE

QUESTIONS_PATH = os.path.join(HERE, "questions.jsonl")
HANDWRITTEN_PATH = os.path.join(HERE, "handwritten_questions.jsonl")


def main():
    if not os.path.exists(HANDWRITTEN_PATH):
        print("No handwritten_questions.jsonl found yet - run write_questions.py first.")
        return

    existing = [json.loads(l) for l in open(QUESTIONS_PATH) if l.strip()]
    existing_questions = {r["question"] for r in existing}
    handwritten = [json.loads(l) for l in open(HANDWRITTEN_PATH) if l.strip()]

    added = 0
    for r in handwritten:
        if r["question"] in existing_questions:
            print(f"  skipping exact duplicate of an existing question: {r['question']!r}")
            continue
        # keep fields consistent with the rest of questions.jsonl
        row = {
            "question": r["question"],
            "expected_alert_ids": r["expected_alert_ids"],
            "source": "handwritten",
            "split": r["split"],
            "ambiguity": r["category"],  # vague / station / negative
        }
        existing.append(row)
        added += 1

    with open(QUESTIONS_PATH, "w") as f:
        for r in existing:
            f.write(json.dumps(r) + "\n")

    print(f"Merged {added} handwritten questions into {QUESTIONS_PATH} (total now {len(existing)}).")


if __name__ == "__main__":
    main()
