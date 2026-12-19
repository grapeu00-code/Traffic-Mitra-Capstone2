from fastapi.testclient import TestClient
import database
from app import app
def test_quiz_and_checklist(tmp_path, monkeypatch):
    monkeypatch.setattr(database,"DB_PATH",tmp_path/"test.db")
    database.init_db()
    client=TestClient(app)
    q=client.get("/api/quiz")
    assert q.status_code==200 and len(q.json()["questions"])>=5
    submit=client.post("/api/quiz/submit",json={"answers":{"q1":1,"q2":1}})
    assert submit.status_code==200
    assert submit.json()["total"]>=5
    assert client.get("/api/checklist").status_code==200
def test_observation_validation(tmp_path,monkeypatch):
    monkeypatch.setattr(database,"DB_PATH",tmp_path/"api.db")
    database.init_db()
    client=TestClient(app)
    r=client.post("/api/observations",json={"category":"Visibility","severity":"high","area":"Town road","description":"Fog reduced visibility near the junction."})
    assert r.status_code==200
    assert client.get("/api/observations").json()["items"]
