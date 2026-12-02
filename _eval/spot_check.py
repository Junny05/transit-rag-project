"""Step 3: print N random generated questions with their labeled alert(s) so a human can
verify the labels by hand. Writes picks to spot_check_sample.jsonl with a blank "correction"
field for notes; rerun with --seed to get a different sample.
"""
import argparse
import json
import os
import random

from eval_lib import HERE, load_snapshot

QUESTIONS_PATH = os.path.join(HERE, "questions.jsonl")
OUT_PATH = os.path.join(HERE, "spot_check_sample.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    snapshot = load_snapshot()
    alerts_by_id = {a["id"]: a for a in snapshot["alerts"]}

    rows = [json.loads(l) for l in open(QUESTIONS_PATH) if l.strip()]
    candidates = [r for r in rows if r["source"] in ("generated", "generated_vague")]

    random.seed(args.seed)
    sample = random.sample(candidates, min(args.n, len(candidates)))

    out = []
    for r in sample:
        labels = []
        for aid in r["expected_alert_ids"]:
            a = alerts_by_id.get(aid)
            labels.append({"id": aid, "header": a["header_text"] if a else "(not found)"})
        print(f"\nQ: {r['question']}")
        print(f"   category: {r.get('ambiguity')}  (source={r['source']})")
        for l in labels:
            print(f"   -> [{l['id']}] {l['header']}")
        out.append({**r, "correction": ""})

    with open(OUT_PATH, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"\nWrote {len(out)} rows to {OUT_PATH} for you to annotate (fill in 'correction' for any wrong labels).")


if __name__ == "__main__":
    main()
