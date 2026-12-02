"""Interactive, offline (no API calls) tool for writing handwritten eval questions from
scenario_cards.jsonl. Resumable: progress is saved to handwritten_questions.jsonl after every
card, and already-answered/skipped cards aren't shown again on a rerun.

Usage: python3 write_questions.py
  - type your question the way you'd actually ask it
  - 's' to skip a card, 'q' to save and quit
  - for in-scope (vague/station) cards, pick which listed candidate alert(s) answer it,
    by number(s) comma-separated, or 'none'
"""
import hashlib
import json
import os

from eval_lib import load_snapshot, HERE

CARDS_PATH = os.path.join(HERE, "scenario_cards.jsonl")
OUT_PATH = os.path.join(HERE, "handwritten_questions.jsonl")
SKIPPED_PATH = os.path.join(HERE, "write_questions_skipped.json")

TEST_FRACTION = 0.55  # handwritten set is weighted toward test, per spec: "at least half in test"


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def candidate_alerts(card, alerts):
    routes = set(card.get("hint_routes", []))
    station = card.get("hint_station", "").lower()
    out = []
    for a in alerts:
        route_match = bool(routes & set(a["routes"]))
        station_match = False
        if station:
            text = ((a["header_text"] or "") + " " + (a.get("description_text") or "")).lower()
            station_match = station in text
        if (card["category"] == "station" and (station_match or route_match)) or \
           (card["category"] == "vague" and route_match):
            out.append(a)
    return out


def split_for(row):
    key = row["expected_alert_ids"][0] if len(row["expected_alert_ids"]) == 1 else row["question"]
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) / 0xFFFFFFFF
    return "test" if bucket < TEST_FRACTION else "dev"


def main():
    snapshot = load_snapshot()
    alerts = snapshot["alerts"]

    cards = load_jsonl(CARDS_PATH)
    done_rows = load_jsonl(OUT_PATH)
    answered_card_ids = {r["card_id"] for r in done_rows if "card_id" in r}
    skipped = set(json.load(open(SKIPPED_PATH))) if os.path.exists(SKIPPED_PATH) else set()

    remaining = [c for c in cards if c["id"] not in answered_card_ids and c["id"] not in skipped]
    print(f"{len(done_rows)} already written, {len(skipped)} skipped, {len(remaining)} left.\n")

    out_f = open(OUT_PATH, "a")
    try:
        for card in remaining:
            print(f"\n[{card['id']} / {card['category']}] {card['text']}")
            q = input("Your question ('s'=skip, 'q'=save & quit): ").strip()
            if q.lower() == "q":
                break
            if q.lower() == "s":
                skipped.add(card["id"])
                continue

            if card["category"] == "negative":
                expected_ids = []
            else:
                candidates = candidate_alerts(card, alerts)
                if not candidates:
                    print("  (no candidate alerts matched this card's hint - treating as 'none')")
                    expected_ids = []
                else:
                    print("  Candidate alerts:")
                    for i, a in enumerate(candidates):
                        summary = (a["header_text"] or "")[:100]
                        print(f"    [{i}] {a['id']}: {summary}")
                    sel = input("  Which answer this correctly? (comma-separated numbers, or 'none'): ").strip()
                    if sel.lower() == "none" or sel == "":
                        expected_ids = []
                    else:
                        idxs = [int(x) for x in sel.split(",") if x.strip().isdigit()]
                        expected_ids = [candidates[i]["id"] for i in idxs if 0 <= i < len(candidates)]

            row = {
                "question": q,
                "expected_alert_ids": expected_ids,
                "category": card["category"],
                "source": "handwritten",
                "card_id": card["id"],
            }
            row["split"] = split_for(row)
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()
    finally:
        out_f.close()
        json.dump(sorted(skipped), open(SKIPPED_PATH, "w"))

    final_rows = load_jsonl(OUT_PATH)
    from collections import Counter
    print(f"\n--- Summary: {len(final_rows)} handwritten questions written so far ---")
    print("By category:", dict(Counter(r["category"] for r in final_rows)))
    print("By split:   ", dict(Counter(r["split"] for r in final_rows)))
    print("By (category, split):", dict(Counter((r["category"], r["split"]) for r in final_rows)))
    print(f"\n{len(cards) - len(final_rows) - len(skipped)} cards remain unanswered/unskipped.")
    print("Not merged into questions.jsonl yet - run merge_handwritten.py once you've confirmed these.")


if __name__ == "__main__":
    main()
