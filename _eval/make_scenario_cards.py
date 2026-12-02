"""Build scenario_cards.jsonl: ~60 short commute situations for a human to turn into their
own handwritten eval questions. No LLM calls - pure Python, built from the frozen snapshot's
routes/stations plus a small hardcoded table of real, public NYC-geography flavor (which
neighborhood/trip a line is known for). Card text never copies alert wording verbatim.
"""
import json
import re
from collections import defaultdict

from eval_lib import load_snapshot, HERE

OUT_PATH = f"{HERE}/scenario_cards.jsonl"

STATION_RE = re.compile(
    r"\b[A-Z0-9][\w'-]*(?:\s[A-Z0-9][\w'-]*)*\s(?:St|Ave|Av|Sq|Pl|Rd|Blvd|Pkwy|Ter|Ct|Ln)\b"
)

# Public-knowledge geography, not sourced from any alert's wording - used only to give vague
# cards a bit of real-world color (a line a rider might actually ride for that trip).
ROUTE_FLAVOR = {
    "1": "home in Washington Heights", "2": "a visit to the Bronx", "3": "work in Harlem",
    "4": "work every morning", "5": "a weekend trip to the Bronx Zoo", "6": "an appointment on the Upper East Side",
    "7": "a Mets game at Citi Field", "A": "JFK this weekend (switching to the AirTrain)",
    "B": "a day at Brighton Beach", "C": "work downtown", "D": "a Nets game at Barclays Center",
    "E": "work in Midtown", "F": "a friend's place in Park Slope", "G": "a transfer connection in Brooklyn",
    "H": "the Rockaways for the day", "J": "a shift that starts early in Jamaica",
    "L": "a night out in Williamsburg", "M": "work near Myrtle Ave", "N": "Coney Island on a hot day",
    "Q": "class at Brooklyn College", "R": "get home to Bay Ridge", "SI": "a trip to Staten Island",
    "W": "work near Astoria", "Z": "work on an early shift",
}

VAGUE_TEMPLATES = [
    "You're heading to {flavor} and want to know if your train is running normally.",
    "You take the {route} to get to {flavor}.",
    "You're about to leave for {flavor} and check your usual line, the {route}, first.",
    "Your commute today depends on the {route} getting you to {flavor}.",
    "You're running late for {flavor} and need to know if the {route} is on schedule.",
]

# Stations with a real, in-scope positive case: drawn from stations actually named across the
# snapshot's alerts, paired with one real route that serves them per the snapshot.
STATION_TEMPLATES = [
    "You're at {station} waiting for the {route}.",
    "You just got to {station} and need the {route} to keep moving.",
    "You're transferring at {station} and your connection is the {route}.",
]

# Confirmed NOT mentioned anywhere in this snapshot's alert text (checked by substring search) -
# genuinely no-alert situations for these real stations.
NO_ALERT_STATIONS = [
    "New Lots Av", "Sheepshead Bay", "Jefferson St", "Bedford Av",
    "Journal Square", "Hoboken", "Sutphin Blvd-Archer Av-JFK Airport",
]

OTHER_SYSTEM_SCENARIOS = [
    "You're waiting for an LIRR train at Penn Station.",
    "You take Metro-North from Grand Central every evening.",
    "You're commuting into the city on the PATH train from New Jersey.",
    "You're heading to NJ Transit's platform for your train home.",
    "You're checking the Staten Island Ferry schedule before heading out.",
    "You unlock a Citibike near your office instead of taking the subway today.",
    "You're riding the AirTrain to catch a flight out of JFK.",
    "You booked an Amtrak train leaving from Penn Station this afternoon.",
    "You're waiting on a city bus instead of the subway this morning.",
    "You scheduled an Access-A-Ride pickup for an appointment today.",
]

MISC_OUT_OF_SCOPE_SCENARIOS = [
    "You're trying to figure out how much a subway ride costs right now.",
    "You want to know if your station accepts tap-to-pay.",
    "You're wondering what time the subway stops running overnight.",
]


def extract_stations(alerts):
    station_display = {}
    station_to_routes = defaultdict(set)
    for a in alerts:
        text = (a["header_text"] or "") + " " + (a.get("description_text") or "")
        for s in set(STATION_RE.findall(text)):
            key = s.lower()
            station_display.setdefault(key, s)
            for r in a["routes"]:
                station_to_routes[key].add(r)
    return station_display, station_to_routes


def main():
    snapshot = load_snapshot()
    alerts = snapshot["alerts"]
    station_display, station_to_routes = extract_stations(alerts)

    cards = []
    cid = 0

    # --- 25 vague (line-only) cards ---
    routes = sorted(ROUTE_FLAVOR.keys())  # 24 routes
    routes = routes + ["GS"]  # pad to 25 with the Grand Central shuttle
    for i, route in enumerate(routes):
        flavor = ROUTE_FLAVOR.get(route, "your usual stop")
        template = VAGUE_TEMPLATES[i % len(VAGUE_TEMPLATES)]
        text = template.format(route=route, flavor=flavor)
        cid += 1
        cards.append({
            "id": f"c{cid}", "text": text, "category": "vague",
            "hint_routes": [route],
        })

    # --- 15 station-specific cards: real stations named in this snapshot's alerts ---
    station_keys = sorted(station_to_routes.keys())
    step = max(1, len(station_keys) // 15)
    picked = station_keys[::step][:15]
    for i, key in enumerate(picked):
        display = station_display[key]
        route = sorted(station_to_routes[key])[0]
        template = STATION_TEMPLATES[i % len(STATION_TEMPLATES)]
        text = template.format(station=display, route=route)
        cid += 1
        cards.append({
            "id": f"c{cid}", "text": text, "category": "station",
            "hint_station": display, "hint_routes": sorted(station_to_routes[key]),
        })

    # --- 20 negative / out-of-scope cards ---
    for s in NO_ALERT_STATIONS:
        cid += 1
        cards.append({
            "id": f"c{cid}", "text": f"You're at {s} and wondering if anything's affecting your trip.",
            "category": "negative", "note": "station with no alert mention in this snapshot",
        })
    for s in OTHER_SYSTEM_SCENARIOS:
        cid += 1
        cards.append({"id": f"c{cid}", "text": s, "category": "negative", "note": "other transit system"})
    for s in MISC_OUT_OF_SCOPE_SCENARIOS:
        cid += 1
        cards.append({"id": f"c{cid}", "text": s, "category": "negative", "note": "unrelated to alerts"})

    with open(OUT_PATH, "w") as f:
        for c in cards:
            f.write(json.dumps(c) + "\n")

    from collections import Counter
    print(Counter(c["category"] for c in cards))
    print(f"Wrote {len(cards)} cards to {OUT_PATH}")


if __name__ == "__main__":
    main()
