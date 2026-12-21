
"""Local smoke tests. Creates synthetic test-only I/Q in memory; does not modify project datasets."""
import os, tempfile, io, sys
from pathlib import Path
os.environ["SPECTRASENSE_DB"] = str(Path(tempfile.gettempdir())/"spectrasense_smoke_test.sqlite3")
Path(os.environ["SPECTRASENSE_DB"]).unlink(missing_ok=True)
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from fastapi.testclient import TestClient
from app.main import app
from app.db import init_db,connect
from app.auth import hash_password
from datetime import datetime,timezone

def run():
    init_db()
    with connect() as con:
        for name,email,role in [
          ("Smoke Admin","smoke.admin@example.org","administrator"),
          ("Researcher One","smoke.one@example.org","researcher"),
          ("Researcher Two","smoke.two@example.org","researcher")]:
            con.execute("INSERT OR IGNORE INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",
              (name,email,hash_password("SmokeTestPassword123!"),role,datetime.now(timezone.utc).isoformat()))
    client=TestClient(app)
    assert client.get("/api/status").status_code==401
    def login(email):
        r=client.post("/api/v2/auth/login",json={"email":email,"password":"SmokeTestPassword123!"})
        assert r.status_code==200,r.text
        return {"Authorization":"Bearer "+r.json()["access_token"]}
    admin=login("smoke.admin@example.org")
    r1=login("smoke.one@example.org")
    r2=login("smoke.two@example.org")
    assert client.get("/api/status",headers=admin).status_code==200
    assert client.get("/api/v2/admin/users",headers=admin).status_code==200
    assert client.get("/api/v2/admin/users",headers=r1).status_code==403
    buf=io.BytesIO()
    iq=(np.exp(2j*np.pi*np.arange(4096)/32)).astype(np.complex64)
    np.savez_compressed(buf,iq_samples=iq)
    up=client.post("/api/v2/dataset/samples",headers=r1,
      data={"label":"test_modulation","source":"synthetic smoke-test fixture"},
      files={"file":("smoke.npz",buf.getvalue(),"application/octet-stream")})
    assert up.status_code==200,up.text
    sid=up.json()["id"]
    assert client.patch(f"/api/v2/dataset/samples/{sid}",headers=r1,
      json={"label":"test_modulation","source":"smoke","snr_db":None}).status_code==403
    assert client.patch(f"/api/v2/dataset/samples/{sid}",headers=r2,
      json={"label":"test_modulation","source":"smoke","snr_db":None}).status_code==200
    assert client.get("/api/v2/dataset/export",headers=r2).status_code==200
    assert client.get("/api/v2/dataset/metadata.csv",headers=r2).status_code==200
    assert client.post("/api/v2/signal/analyze-sample",headers=r2,json={"sample_id":sid,"fft_size":1024}).status_code==200
    # Play a small number of actual supplied CSV metadata rows (not generated labels).
    start=client.post("/api/playback/start",headers=admin,json={"interval_seconds":0.1})
    assert start.status_code==200,start.text
    import time
    time.sleep(0.25)
    client.post("/api/playback/stop",headers=admin)
    # Replay the uploaded test-only I/Q sample through the FFT frame pipeline.
    iqplay=client.post(f"/api/v2/acquisition/play-iq/{sid}",headers=admin,
      params={"center_frequency_mhz":100.0,"sample_rate_hz":250000,"interval_seconds":0.05})
    assert iqplay.status_code==200,iqplay.text
    time.sleep(0.1)
    assert client.post("/api/v2/auth/logout",headers=r1).status_code==200
    assert client.get("/api/status",headers=r1).status_code==401
    print("PASS: auth, RBAC, logout/revocation, NPZ upload, independent review, NPZ export, CSV manifest export, FFT analysis, supplied CSV playback and recorded-I/Q playback.")
    print("NOTE: synthetic I/Q above is a disposable unit-test fixture only; it is not included in the project dataset.")

if __name__=="__main__": run()
