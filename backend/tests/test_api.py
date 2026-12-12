from fastapi.testclient import TestClient
from app.main import app
client=TestClient(app)
def test_health():
    r=client.get("/health"); assert r.status_code==200 and r.json()["status"]=="ok"
def test_metrics():
    assert client.get("/api/metrics").status_code==200
def test_short_text():
    assert client.post("/api/predict",json={"text":"hi"}).status_code==422
def test_not_trained_is_explicit():
    if not client.get("/health").json()["model_ready"]:
        r=client.post("/api/predict",json={"text":"এটি একটি পরীক্ষামূলক সংবাদ বাক্য।"})
        assert r.status_code==503 and r.json()["detail"]["code"]=="model_not_trained"
