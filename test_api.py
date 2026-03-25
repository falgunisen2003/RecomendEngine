import urllib.request
import json

url = "http://localhost:8000/recommend"
payload = json.dumps({"subject": "police"}).encode("utf-8")
req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
resp = urllib.request.urlopen(req)
data = json.loads(resp.read().decode("utf-8"))

print(f"Status: {resp.status}")
print(f"Total available: {data['total_available']}")
print(f"Total recommended: {data['total_recommended']}")
print(f"Message: {data['message']}")
print(f"\nFirst 3 questions:")
for q in data["questions"][:3]:
    print(f"  {q.get('q_no', '?')}: {q['question'][:100]}")
