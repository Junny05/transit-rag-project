import requests
from google.transit import gtfs_realtime_pb2
from dotenv import load_dotenv
import os, json, datetime

load_dotenv("/Users/junzeke/transit-rag-project/.env")
api_key = os.getenv("MTA_API_KEY")
url = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/camsys%2Fsubway-alerts"
response = requests.get(url, headers={"x-api-key": api_key})
response.raise_for_status()

feed = gtfs_realtime_pb2.FeedMessage()
feed.ParseFromString(response.content)

alerts = []
for entity in feed.entity:
    alert = entity.alert
    header = None
    for t in alert.header_text.translation:
        if t.language == "en":
            header = t.text
            break
    desc = None
    for t in alert.description_text.translation:
        if t.language == "en":
            desc = t.text
            break
    if header is None:
        continue
    routes = []
    for ie in alert.informed_entity:
        if ie.route_id:
            routes.append(ie.route_id)
    alerts.append({
        "id": entity.id,
        "header_text": header,
        "description_text": desc,
        "routes": sorted(set(routes)),
    })

snapshot = {
    "fetched_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "source_url": url,
    "num_alerts": len(alerts),
    "alerts": alerts,
}

out_path = os.path.join(os.path.dirname(__file__), "snapshot.json")
with open(out_path, "w") as f:
    json.dump(snapshot, f, indent=2)

print(f"Saved {len(alerts)} alerts to {out_path}")
