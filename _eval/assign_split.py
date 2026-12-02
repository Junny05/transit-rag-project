"""Assign dev (60%) / test (40%) split. Split key is source_alert_id for generated/negative
questions, so every question derived from one alert lands in the same split (no leakage from
seeing one alert's dev question and then its sibling in test). Handwritten questions have no
source_alert_id; they're split by hashing the question text instead, same ~60/40 ratio.
Deterministic (stable hash) so rerunning doesn't reshuffle an already-split file.
"""
import hashlib
import json
import os

from eval_lib import HERE

QUESTIONS_PATH = os.path.join(HERE, "questions.jsonl")
DEV_FRACTION = 0.60


def split_for_key(key):
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) / 0xFFFFFFFF
    return "dev" if bucket < DEV_FRACTION else "test"


def main():
    rows = [json.loads(l) for l in open(QUESTIONS_PATH) if l.strip()]
    for r in rows:
        key = r.get("source_alert_id") or r["question"]
        r["split"] = split_for_key(key)

    with open(QUESTIONS_PATH, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    from collections import Counter
    by_source_split = Counter((r["source"], r["split"]) for r in rows)
    print("Counts by (source, split):")
    for k, v in sorted(by_source_split.items()):
        print(f"  {k}: {v}")
    print(f"Total: {len(rows)}")


if __name__ == "__main__":
    main()
