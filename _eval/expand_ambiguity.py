"""Step 2 (ambiguity pass): for each generated question, check whether other alerts in the
snapshot could also correctly answer it (same station, or same line with no station named),
and either add them as acceptable alternates or drop the question if it's too vague to have
a clear answer. No LLM calls - pure heuristic over the snapshot text. Rewrites questions.jsonl
in place and prints a report of how many questions were affected.
"""
import json
import os
import re
from collections import defaultdict

from eval_lib import load_snapshot, HERE

QUESTIONS_PATH = os.path.join(HERE, "questions.jsonl")

STATION_RE = re.compile(
    r"\b[A-Z0-9][\w'-]*(?:\s[A-Z0-9][\w'-]*)*\s(?:St|Ave|Av|Sq|Pl|Rd|Blvd|Pkwy|Ter|Ct|Ln)\b"
)

# Alerts sharing a route with no named station: once more than this many *other* alerts
# could equally answer it, the question moves into the separate "line_level_vague" category
# (set-level scoring: correct if the answer references ANY alert on that line) instead of the
# headline station/line-expanded category.
MAX_LINE_LEVEL_ALTERNATES = 4

# Alerts listing this many routes or more are system-wide notices (e.g. the Thanksgiving
# Sunday-schedule alert lists 22 of ~24 routes), not real single/multi-line service alerts.
# Checked: 175 alerts have exactly 1 route, 25 have 2, a handful have 3-7, then a hard jump to
# 10 and 22 routes for the two Thanksgiving system-wide notices - 10 is a clean cutoff.
# They must NOT be pulled in as "alternates" for other lines' questions (that's how the
# Thanksgiving-schedule alert was showing up as an acceptable answer for nearly every line),
# and their own questions must not be expanded via their huge route list either.
SYSTEM_WIDE_MIN_ROUTES = 10


def build_indexes(alerts):
    route_to_alerts = defaultdict(set)
    alert_stations = {}
    station_to_alerts = defaultdict(set)
    system_wide_ids = {a["id"] for a in alerts if len(a["routes"]) >= SYSTEM_WIDE_MIN_ROUTES}
    for a in alerts:
        if a["id"] in system_wide_ids:
            continue  # excluded from the route index so they can't be pulled in as alternates
        for r in a["routes"]:
            route_to_alerts[r].add(a["id"])
        text = (a["header_text"] or "") + " " + (a.get("description_text") or "")
        stations = {s.lower() for s in STATION_RE.findall(text)}
        alert_stations[a["id"]] = stations
        for s in stations:
            station_to_alerts[s].add(a["id"])
    # still need station lookups for system-wide alerts' own questions, if any name a station
    for a in alerts:
        if a["id"] in system_wide_ids:
            text = (a["header_text"] or "") + " " + (a.get("description_text") or "")
            alert_stations[a["id"]] = {s.lower() for s in STATION_RE.findall(text)}
    return route_to_alerts, alert_stations, station_to_alerts, system_wide_ids


def main():
    snapshot = load_snapshot()
    alerts = snapshot["alerts"]
    alerts_by_id = {a["id"]: a for a in alerts}
    route_to_alerts, alert_stations, station_to_alerts, system_wide_ids = build_indexes(alerts)

    rows = [json.loads(l) for l in open(QUESTIONS_PATH) if l.strip()]

    counts = {"specific_unique": 0, "station_expanded": 0, "line_expanded": 0,
              "line_level_vague": 0, "system_wide_unexpanded": 0}
    out_rows = []
    for row in rows:
        if row["source"] != "generated":
            out_rows.append(row)
            continue

        alert_id = row["source_alert_id"]
        alert = alerts_by_id[alert_id]
        q_lower = row["question"].lower()

        if alert_id in system_wide_ids:
            # per spec: keep the source alert as the only expected id, plus any other
            # system-wide alert that clearly covers the SAME notice (checked by hand below -
            # with only 2 system-wide alerts in this snapshot and they cover different notices,
            # there's nothing to add).
            row["expected_alert_ids"] = [alert_id]
            row["ambiguity"] = "specific_unique"
            counts["system_wide_unexpanded"] += 1
            counts["specific_unique"] += 1
            out_rows.append(row)
            continue

        mentioned_stations = [s for s in alert_stations[alert_id] if s in q_lower]

        if mentioned_stations:
            alternates = set()
            for s in mentioned_stations:
                alternates |= station_to_alerts[s]
            alternates.discard(alert_id)
            row["expected_alert_ids"] = sorted({alert_id} | alternates)
            if alternates:
                row["ambiguity"] = "station_expanded"
                counts["station_expanded"] += 1
            else:
                row["ambiguity"] = "specific_unique"
                counts["specific_unique"] += 1
            out_rows.append(row)
        else:
            alternates = set()
            for r in alert["routes"]:
                alternates |= route_to_alerts[r]
            alternates.discard(alert_id)
            if len(alternates) > MAX_LINE_LEVEL_ALTERNATES:
                # too many alerts on this line could equally answer it: keep it, but as a
                # separate set-level-scored category, not folded into headline accuracy.
                row["expected_alert_ids"] = sorted({alert_id} | alternates)
                row["ambiguity"] = "line_level_vague"
                row["source"] = "generated_vague"
                row["scoring"] = "set_level"
                counts["line_level_vague"] += 1
                out_rows.append(row)
                continue
            row["expected_alert_ids"] = sorted({alert_id} | alternates)
            if alternates:
                row["ambiguity"] = "line_expanded"
                counts["line_expanded"] += 1
            else:
                row["ambiguity"] = "specific_unique"
                counts["specific_unique"] += 1
            out_rows.append(row)

    with open(QUESTIONS_PATH, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")

    headline = counts["specific_unique"] + counts["station_expanded"] + counts["line_expanded"]
    print("Ambiguity pass report (generated questions only):")
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print(f"  headline-category total (specific_unique + station_expanded + line_expanded): {headline}")
    print(f"  line_level_vague (separate category, set-level scoring): {counts['line_level_vague']}")
    print(f"  total rows written: {len(out_rows)} (was {len(rows)})")


if __name__ == "__main__":
    main()
