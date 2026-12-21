from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query, Depends, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pathlib import Path
from datetime import datetime, timezone
import asyncio, io, json, threading
import pandas as pd
import numpy as np
import joblib
from .db import init_db, connect, USE_POSTGRES
from .chunk2 import router as chunk2_router
from .acquisition import AcquisitionManager
from .signal_processing import power_spectrum, estimate_noise_floor, detect_active_bins
from .ml_service import train_all, JAM_FEATURES
from .auth import require_roles, audit, current_user
from . import selectable_models as sel

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data"/"provided"
MODELS=Path(__file__).resolve().parents[1]/"models"
rf_df=pd.read_csv(DATA/"rf_signal_extracted.csv")
jam_df=pd.read_csv(DATA/"jamming_extracted.csv")
try:
    jam_model=joblib.load(MODELS/"jamming_classifier.joblib")
    jam_encoder=joblib.load(MODELS/"jamming_label_encoder.joblib")
except Exception:
    jam_model=jam_encoder=None
try:
    anomaly_model=joblib.load(MODELS/"anomaly_detector.joblib")
    enc_meta=json.load(open(MODELS/"feature_encoders_meta.json",encoding="utf-8"))
except Exception:
    anomaly_model=enc_meta=None

app=FastAPI(title="SpectraSense API",version="0.1.0",
 description="Dataset-backed development build. CSV playback is not live RF capture.")
app.include_router(chunk2_router)

@app.middleware("http")
async def require_api_session(request, call_next):
    path=request.url.path
    if path == "/api/v2/acquisition/scan":
        # Only live hardware scanning is disabled in this dataset-only edition.
        # Recorded I/Q file playback (/play-iq), status and stop are dataset
        # features and must reach their endpoints below.
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail":"Hardware scanning is disabled in this dataset-only edition. Use recorded CSV or I/Q file playback from the dashboard."},status_code=410)
    if path.startswith("/api/") and path not in ("/api/v2/auth/register","/api/v2/auth/login","/api/v2/auth/reset-with-key"):
        from .auth import current_user
        from fastapi import HTTPException
        auth=request.headers.get("authorization","")
        token=auth.split(" ",1)[1].strip() if auth.lower().startswith("bearer ") else ""
        if not token:
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail":"Authentication required. Sign in at /login.html."},status_code=401)
        import hashlib
        from datetime import datetime, timezone
        with connect() as con:
            session=con.execute("""SELECT u.id,u.active,s.expires_at FROM auth_sessions s
              JOIN users u ON u.id=s.user_id WHERE s.token_hash=?""",
              (hashlib.sha256(token.encode()).hexdigest(),)).fetchone()
        if not session or not session["active"] or datetime.fromisoformat(session["expires_at"])<=datetime.now(timezone.utc):
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail":"Session invalid or expired. Sign in again."},status_code=401)
        with connect() as con:
            role=con.execute("SELECT role FROM users WHERE id=?",(session["id"],)).fetchone()["role"]
        required=None
        if path.startswith("/api/bands/") and request.method=="PATCH": required={"administrator"}
        elif path.startswith("/api/alerts/") and path.endswith("/acknowledge") and request.method=="POST": required={"operator","administrator"}
        elif path=="/api/jamming/predict" and request.method=="POST": required={"researcher","administrator"}
        elif path.startswith("/api/v2/ml/") and request.method != "GET": required={"researcher","administrator"}
        elif path.startswith("/api/v2/dataset/metadata.csv"): required={"researcher","administrator"}
        elif path.startswith("/api/v2/models"): required={"researcher","administrator"}
        elif path.startswith("/api/v2/alerts/rules"): required={"administrator"}
        elif path.startswith("/api/v2/acquisition/") and request.method in ("POST","DELETE"): required={"operator","administrator"}
        elif path.startswith("/api/v2/models/") and request.method in ("POST","PATCH"): required={"researcher","administrator"}
        elif path.startswith("/api/v2/maintenance/"): required={"administrator"}
        elif path.startswith("/api/v2/export/"): required={"operator","researcher","administrator"}
        elif path.startswith("/api/v2/signal/"): required={"researcher","administrator"}
        if required and role not in required:
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail":"Your account role is not permitted to perform this action."},status_code=403)
    return await call_next(request)
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],allow_credentials=True,allow_methods=["*"],allow_headers=["*"])

@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Cache-Control", "no-store")
    return response
playback={"running":False,"index":0,"session_id":None,"modulation_model":"random_forest"}
clients=set()
acquisition=AcquisitionManager()
live_session={"id":None}
iq_playback={"task":None,"session_id":None}

class PlaybackRequest(BaseModel):
    interval_seconds:float=Field(default=1.0,ge=0.1,le=30)
    modulation_model:str|None=None
class AckRequest(BaseModel):
    acknowledged:bool=True
class BandUpdate(BaseModel):
    enabled:bool|None=None
    dwell_seconds:int|None=Field(default=None,ge=1,le=600)
    center_mhz:float|None=Field(default=None,gt=0)
    sample_rate:float|None=Field(default=None,ge=225000,le=3200000)

def now(): return datetime.now(timezone.utc).isoformat()

@app.on_event("startup")
def startup(): init_db()

@app.get("/health")
def health():
    db_ok=True
    try:
        with connect() as con: con.execute("SELECT 1").fetchone()
    except Exception:
        db_ok=False
    return {"service":"online","mode":"dataset_only","hardware_acquisition":False,
      "data":{"rf_signal_rows":int(len(rf_df)),"jamming_rows":int(len(jam_df))},
      "models":{"jamming_classifier_loaded":jam_model is not None,"anomaly_detector_loaded":anomaly_model is not None,
                "modulation_classifier":"evidence_only","modulation_accuracy":0.1417},
      "database_ok":db_ok,"database_type":"postgres" if USE_POSTGRES else "sqlite"}

@app.get("/api/status")
def status():
    with connect() as con:
        d=con.execute("SELECT COUNT(*) n FROM detections").fetchone()["n"]
        a=con.execute("SELECT COUNT(*) n FROM alerts WHERE acknowledged=0").fetchone()["n"]
    return {"service":"online","acquisition":"recorded_dataset_playback" if playback["running"] else "offline",
      "rtl_sdr_connected":acquisition.sdr is not None,"acquisition_status":acquisition.status(),"playback_running":playback["running"],"detections_stored":d,"unacknowledged_alerts":a,
      "models":{"jamming_classifier":jam_model is not None,"modulation_classifier":"14.17% measured accuracy; not enabled for operational predictions","anomaly_detector":"IsolationForest; contamination=0.1; exploratory flags only"},
      "limitations":["No live RTL-SDR connection is detected by this build.","The RF CSV contains metadata rows, not raw I/Q samples.","Dataset modulation labels are source labels, not model predictions."]}

@app.get("/api/bands")
def get_bands():
    with connect() as con: return [dict(r) for r in con.execute("SELECT * FROM bands ORDER BY center_mhz")]
@app.patch("/api/bands/{band_id}")
def update_band(band_id:int,body:BandUpdate,user=Depends(require_roles("administrator"))):
    changes=body.model_dump(exclude_none=True)
    if not changes: raise HTTPException(400,"No fields supplied")
    with connect() as con:
        if not con.execute("SELECT id FROM bands WHERE id=?",(band_id,)).fetchone(): raise HTTPException(404,"Band not found")
        con.execute("UPDATE bands SET "+", ".join(f"{k}=?" for k in changes)+" WHERE id=?",(*changes.values(),band_id))
        updated=dict(con.execute("SELECT * FROM bands WHERE id=?",(band_id,)).fetchone())
    audit(user["id"],"band_configuration_updated","band",str(band_id),json.dumps(changes))
    return updated

@app.get("/api/v2/dashboard/recorded-spectrum")
def recorded_spectrum():
    """Return a metadata-derived frequency profile from the supplied CSV.

    This is deliberately NOT labelled as FFT or raw-I/Q spectrum: rf_signal_extracted.csv
    contains per-record metadata only. Each bin holds the maximum observed RSSI in its
    frequency bucket, with empty buckets left at the documented display floor.
    """
    import numpy as _np
    freq=rf_df["frequency_mhz"].astype(float).to_numpy()
    rssi=rf_df["signal_strength_dbm"].astype(float).to_numpy()
    lo=float(_np.nanmin(freq)); hi=float(_np.nanmax(freq))
    bins=512; profile=[-120.0]*bins
    if hi<=lo: hi=lo+1.0
    indices=_np.clip(((freq-lo)/(hi-lo)*(bins-1)).astype(int),0,bins-1)
    for idx,val in zip(indices,rssi): profile[int(idx)]=max(profile[int(idx)],float(val))
    # A single-bin gap interpolation is a display aid only; no unobserved values are fabricated.
    observed=[i for i,v in enumerate(profile) if v>-120.0]
    return {"source":"rf_signal_extracted.csv","source_rows":int(len(rf_df)),
      "min_frequency_mhz":lo,"max_frequency_mhz":hi,
      "center_freq_hz":((lo+hi)/2)*1e6,"span_hz":(hi-lo)*1e6,
      "mean_signal_strength_dbm":float(_np.nanmean(rssi)),
      "peak_signal_strength_dbm":float(_np.nanmax(rssi)),
      "psd_db":profile,"profile_type":"metadata_bucket_max_rssi",
      "is_fft":False,"contains_raw_iq":False,
      "note":"Metadata-derived frequency profile; not a waveform FFT, live spectrum, or raw-I/Q measurement."}

@app.get("/api/v2/dashboard/metadata-waterfall")
def dashboard_metadata_waterfall(limit:int=Query(160,ge=10,le=600)):
    """Return source RF metadata rows in source order for a frequency/RSSI activity map.

    These are metadata events, not time-stamped I/Q waterfall frames.
    """
    cols=["row_index","frequency_mhz","signal_strength_dbm","bandwidth","modulation"]
    frame=rf_df[cols].copy().sort_values(["row_index","frequency_mhz"],kind="stable").tail(limit)
    items=[]
    for row in frame.itertuples(index=False):
        items.append({"row_index":int(row.row_index),"frequency_mhz":float(row.frequency_mhz),
          "signal_strength_dbm":float(row.signal_strength_dbm),"bandwidth":float(row.bandwidth),
          "modulation":str(row.modulation)})
    return {"source":"rf_signal_extracted.csv","profile_type":"record_order_frequency_rssi_map",
      "items":items,"count":len(items),
      "note":"Rows are ordered by source row_index. Color encodes recorded RSSI. This is not a time-resolved RF waterfall or raw-I/Q measurement."}


@app.get("/api/v2/dashboard/frequency-distribution")
def dashboard_frequency_distribution():
    """Counts of source CSV records across 30 equal-width frequency buckets."""
    import numpy as _np
    values=rf_df["frequency_mhz"].astype(float).to_numpy()
    lo=float(_np.nanmin(values)); hi=float(_np.nanmax(values))
    counts,edges=_np.histogram(values,bins=30,range=(lo,hi if hi>lo else lo+1.0))
    return {"source":"rf_signal_extracted.csv","min_frequency_mhz":lo,"max_frequency_mhz":hi,
      "counts":counts.astype(int).tolist(),"share_percent":(counts.astype(float)/max(1,len(values))*100.0).tolist(),"edges_mhz":edges.astype(float).tolist(),
      "note":"Counts are computed from original CSV metadata records; they are not channel occupancy measurements over time."}

@app.get("/api/v2/dashboard/audit")
def dashboard_audit(limit:int=Query(100,ge=1,le=500),user=Depends(require_roles("administrator"))):
    with connect() as con:
        rows=con.execute("""SELECT a.id,a.action_type,a.target_type,a.target_id,a.occurred_at,a.details,u.name AS user_name
          FROM audit_log a LEFT JOIN users u ON u.id=a.user_id ORDER BY a.id DESC LIMIT ?""",(limit,)).fetchall()
    return [dict(r) for r in rows]

@app.get("/api/v2/dashboard/modules")
def dashboard_modules():
    return {"modules":["overview","spectrum","waterfall","detections","alerts","statistics","history","heatmap","devices","settings","logs","about"],
      "dashboard_source":"Project B original dashboard UI","authentication_source":"Project A",
      "data_source":"Project A supplied datasets","hardware_required":False}

@app.get("/api/v2/dashboard/metrics")
def dashboard_metrics():
    p=MODELS/"latest_training_metrics.json"
    if not p.exists(): raise HTTPException(404,"No training metrics found.")
    return json.loads(p.read_text(encoding="utf-8"))

@app.get("/api/v2/dashboard/jamming-results")
def dashboard_jamming_results():
    if jam_model is None: raise HTTPException(503,"Supplied jamming model is unavailable.")
    fields=["capture_frequency_mhz","derived_mean_rssi","derived_mean_relpwr_db","derived_mean_avgpwr_db","derived_mean_magnitude"]
    try:
        x=jam_df[fields].astype(float)
        predictions=jam_model.predict(x)
        labels=jam_encoder.inverse_transform(np.asarray(predictions,dtype=int)) if jam_encoder is not None else np.asarray(predictions).astype(str)
        counts={str(k):int(v) for k,v in pd.Series(labels).value_counts().items()}
        return {"rows":int(len(jam_df)),"prediction_counts":counts,
          "source_class_counts":{str(k):int(v) for k,v in jam_df["class_hint"].value_counts().items()},
          "model":"ExtraTreesClassifier","features":fields,
          "note":"Predictions are generated from all supplied jamming_extracted.csv feature rows. This is offline dataset inference, not live RF detection."}
    except Exception as exc:
        raise HTTPException(500,f"Could not run supplied jamming model: {type(exc).__name__}: {exc}")

@app.get("/api/dataset/summary")
def dataset_summary():
    return {"rf":{"rows":len(rf_df),"unique_row_index":int(rf_df.row_index.nunique()),"columns":list(rf_df.columns),
      "modulation_counts":rf_df.modulation.value_counts().to_dict(),"frequency_mhz_values":sorted(rf_df.frequency_mhz.dropna().unique().tolist()),
      "note":"Source labels from rf_signal_extracted.csv; no raw I/Q waveform samples."},
      "jamming":{"rows":len(jam_df),"class_counts":jam_df.class_hint.value_counts().to_dict(),"columns":list(jam_df.columns)},
      "sft":{"train_rows":7415,"validation_rows":823,"note":"Instruction/input/output text records; not raw I/Q arrays."}}

@app.get("/api/detections")
def detections(limit:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0)):
    with connect() as con:
        rows=con.execute("SELECT * FROM detections ORDER BY id DESC LIMIT ? OFFSET ?",(limit,offset)).fetchall()
        total=con.execute("SELECT COUNT(*) n FROM detections").fetchone()["n"]
    return {"items":[dict(r) for r in rows],"total":total}
@app.get("/api/alerts")
def alerts(limit:int=100):
    with connect() as con: return [dict(r) for r in con.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?",(min(max(limit,1),500),))]
@app.post("/api/alerts/{alert_id}/acknowledge")
def acknowledge(alert_id:int,body:AckRequest,user=Depends(require_roles("operator","administrator"))):
    with connect() as con:
        cur=con.execute("UPDATE alerts SET acknowledged=?,acknowledged_by=?,acknowledged_at=? WHERE id=?",
          (int(body.acknowledged),user["id"] if body.acknowledged else None,now() if body.acknowledged else None,alert_id))
        if cur.rowcount==0: raise HTTPException(404,"Alert not found")
    from .auth import audit
    audit(user["id"],"alert_acknowledged" if body.acknowledged else "alert_reopened","alert",str(alert_id))
    return {"id":alert_id,"acknowledged":body.acknowledged,"acknowledged_by":user["id"] if body.acknowledged else None}
@app.get("/api/occupancy")
def occupancy():
    with connect() as con: rows=con.execute("SELECT ROUND(CAST(frequency_mhz AS NUMERIC),1) band_mhz,COUNT(*) detections FROM detections GROUP BY ROUND(CAST(frequency_mhz AS NUMERIC),1) ORDER BY detections DESC").fetchall()
    return [dict(r) for r in rows]
@app.get("/api/sessions")
def sessions():
    with connect() as con: return [dict(r) for r in con.execute("SELECT * FROM sessions ORDER BY id DESC LIMIT 100")]

async def broadcast(payload):
    for ws in list(clients):
        try: await ws.send_json(payload)
        except Exception: clients.discard(ws)

async def run_playback(interval):
    while playback["running"] and playback["index"]<len(rf_df):
        row=rf_df.iloc[playback["index"]]; playback["index"]+=1; ts=now(); anomaly=0; anomaly_score=None
        if anomaly_model is not None:
            try:
                vals=[float(row.frequency_mhz),float(row.signal_strength_dbm),float(row.bandwidth)]
                for col in ["device_type","antenna_type","weather","interference_type"]:
                    values=enc_meta[col]
                    vals.append(values.index(str(row[col])) if str(row[col]) in values else 0)
                vector=np.array(vals).reshape(1,-1)
                anomaly=int(anomaly_model.predict(vector)[0]==-1)
                anomaly_score=float(anomaly_model.decision_function(vector)[0])
            except Exception: anomaly=0; anomaly_score=None
        # Runtime-selected model prediction, computed BEFORE storing so the
        # detection record itself shows which model classified this signal.
        pred_label=None; pred_conf=None; pred_disp=None; vec=None
        pred_algo=playback.get("modulation_model") or sel.DEFAULT_ALGORITHM["modulation"]
        try:
            vec=sel.encode_mod_row(row,sel.get_encoders())
            pred_label,pred_conf=sel.predict("modulation",pred_algo,vec)
            pred_disp=sel.ALGORITHMS[pred_algo][0]
        except Exception:
            pred_label=None; pred_conf=None; pred_disp=None; vec=None
        with connect() as con:
            cur=con.execute("""INSERT INTO detections(session_id,timestamp,frequency_mhz,signal_strength_dbm,bandwidth,protocol,modulation,confidence,anomaly,source_row_index,source,model_version,anomaly_score,predicted_modulation,prediction_model,prediction_confidence)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",(playback["session_id"],ts,float(row.frequency_mhz),float(row.signal_strength_dbm),float(row.bandwidth),None,str(row.modulation),None,anomaly,int(row.row_index),"provided_csv",f"source-label; AI prediction by {pred_disp}" if pred_disp else "source-label; confidence unavailable",anomaly_score,pred_label,pred_disp,pred_conf))
            did=cur.lastrowid
            if anomaly:
                rule=con.execute("SELECT quiet_period_seconds FROM alert_rules WHERE severity='medium'").fetchone()
                quiet=int(rule["quiet_period_seconds"]) if rule else 60
                last=con.execute("SELECT timestamp FROM alerts WHERE message LIKE ? ORDER BY id DESC LIMIT 1",
                  (f"%{round(float(row.frequency_mhz),3)} MHz%",)).fetchone()
                can_alert=True
                if last:
                    last_dt=datetime.fromisoformat(last["timestamp"])
                    can_alert=(datetime.fromisoformat(ts)-last_dt).total_seconds()>=quiet
                if can_alert:
                    con.execute("INSERT INTO alerts(detection_id,timestamp,severity,message) VALUES(?,?,?,?)",
                      (did,ts,"medium",f"Exploratory Isolation Forest flag at {round(float(row.frequency_mhz),3)} MHz; review required"))
        # The same prediction is also written to the predictions table, the
        # project's check-and-balance record of which model classified which
        # signal (reviewable in the Prediction Log).
        if pred_label is not None:
            try:
                with connect() as con:
                    con.execute("""INSERT INTO predictions(created_at,user_id,task,algorithm,model_display_name,input_source,source_ref,frequency_mhz,predicted_label,confidence,actual_label,session_id,features_json)
                      VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",(ts,None,"modulation",pred_algo,pred_disp,"playback",f"rf row_index {int(row.row_index)}",float(row.frequency_mhz),pred_label,pred_conf,str(row.modulation),playback["session_id"],json.dumps(vec)))
            except Exception: pass
        await broadcast({"type":"detection","id":did,"timestamp":ts,"frequency_mhz":float(row.frequency_mhz),
          "signal_strength_dbm":float(row.signal_strength_dbm),"bandwidth":float(row.bandwidth),"protocol":None,
          "modulation":str(row.modulation),"confidence":None,"anomaly":bool(anomaly),"anomaly_score":anomaly_score,"source":"provided_csv","source_row_index":int(row.row_index),
          "predicted_modulation":pred_label,"prediction_model":pred_disp,"prediction_confidence":pred_conf})
        await asyncio.sleep(interval)
    playback["running"]=False
    if playback["session_id"]:
        with connect() as con: con.execute("UPDATE sessions SET ended_at=? WHERE id=?",(now(),playback["session_id"]))
    await broadcast({"type":"playback","running":False,"message":"Dataset playback completed or stopped."})

@app.post("/api/playback/start")
async def start_playback(body:PlaybackRequest):
    if playback["running"]: return {"running":True,"message":"Playback already running"}
    if playback["index"]>=len(rf_df): playback["index"]=0
    if body.modulation_model in sel.ALGORITHMS: playback["modulation_model"]=body.modulation_model
    with connect() as con:
        cur=con.execute("INSERT INTO sessions(source,mode,started_at,notes) VALUES(?,?,?,?)",("rf_signal_extracted.csv","recorded_csv_playback",now(),"Provided dataset; not live SDR capture"))
        playback["session_id"]=cur.lastrowid
    playback["running"]=True
    asyncio.create_task(run_playback(body.interval_seconds))
    return {"running":True,"session_id":playback["session_id"],"starting_row":playback["index"],"modulation_model":playback["modulation_model"]}
@app.post("/api/playback/stop")
async def stop_playback():
    playback["running"]=False
    return {"running":False,"message":"Stop requested"}

@app.post("/api/jamming/predict")
def predict_jamming(payload:dict,user=Depends(current_user)):
    fields=JAM_FEATURES
    try: vec=[float(payload[k]) for k in fields]
    except Exception: raise HTTPException(422,f"Supply numeric fields: {fields}")
    algo=payload.get("algorithm") or sel.DEFAULT_ALGORITHM["jamming"]
    if algo not in sel.ALGORITHMS: raise HTTPException(422,f"Unknown algorithm '{algo}'")
    x=np.array([vec])
    if algo==sel.DEFAULT_ALGORITHM["jamming"] and jam_model is not None and jam_encoder is not None:
        pred=int(jam_model.predict(x)[0]); label=str(jam_encoder.inverse_transform([pred])[0])
        probs=jam_model.predict_proba(x)[0].tolist()
        probabilities={str(c):float(p) for c,p in zip(jam_encoder.classes_,probs)}
        confidence=max(probabilities.values()) if probabilities else None
        display="RandomForestClassifier (production)"
    else:
        try: label,confidence=sel.predict("jamming",algo,vec)
        except LookupError as e: raise HTTPException(409,str(e))
        probabilities=None; display=sel.ALGORITHMS[algo][0]
    pid=None
    try: pid=_log_prediction(user["id"],"jamming",algo,"manual_classify","jamming predict form",vec[0],label,confidence,None,None,vec)
    except Exception: pass
    return {"predicted_class":label,"probabilities":probabilities,
      "model":display,"algorithm":algo,"prediction_id":pid,"test_accuracy_on_supplied_split":None,
      "warning":"Dataset test-split result only; not validated as real-world threat identification. This prediction was logged to the database with the model that made it."}


# ---------- Signal-processing and acquisition API (SRS Modules 1–2) ----------
class FFTRequest(BaseModel):
    sample_id:int|None=None
    fft_size:int=Field(default=1024,ge=64,le=65536)
    window:str=Field(default="hann",pattern="^(hann|hamming|rectangular)$")
    noise_percentile:float=Field(default=20,gt=0,lt=100)
    threshold_margin_db:float=Field(default=6,ge=0,le=60)

@app.get("/api/v2/acquisition/status")
def acquisition_status(): return acquisition.status()

@app.post("/api/v2/acquisition/scan")
async def acquisition_scan(focused_band_id:int|None=None):
    with connect() as con:
        bands=[dict(r) for r in con.execute("SELECT * FROM bands WHERE enabled=1 ORDER BY center_mhz")]
    if focused_band_id is not None and not any(b["id"]==focused_band_id for b in bands):
        raise HTTPException(404,"Focused band is not configured and enabled.")
    if not bands: raise HTTPException(409,"No enabled bands are configured.")
    if acquisition.running or playback["running"] or (iq_playback["task"] and not iq_playback["task"].done()):
        raise HTTPException(409,"Stop current playback/acquisition before starting RTL-SDR scanning.")
    with connect() as con:
        cur=con.execute("INSERT INTO sessions(source,mode,started_at,notes,band_id,sample_rate) VALUES(?,?,?,?,?,?)",
          ("RTL-SDR","focused" if focused_band_id else "scan",now(),"SRS six-band acquisition session",focused_band_id,None))
        live_session["id"]=cur.lastrowid
    await acquisition.start_scan(bands,broadcast,store_live_detection,focused_band_id)
    return {"accepted":True,"mode":"focused" if focused_band_id else "scan","status":acquisition.status(),
            "note":"Requires an attached RTL-SDR, supported driver and pyrtlsdr."}

@app.post("/api/v2/acquisition/play-iq/{sample_id}")
async def play_iq_sample(sample_id:int,center_frequency_mhz:float=Query(...,gt=0),
                          sample_rate_hz:float=Query(2.4e6,gt=0,le=20e6),
                          interval_seconds:float=Query(0.25,ge=0.05,le=10)):
    if acquisition.running or playback["running"] or (iq_playback["task"] and not iq_playback["task"].done()):
        raise HTTPException(409,"Stop the current acquisition/playback before starting I/Q file playback.")
    with connect() as con:
        rec=con.execute("SELECT * FROM dataset_samples WHERE id=? AND active=1",(sample_id,)).fetchone()
    if not rec: raise HTTPException(404,"Uploaded I/Q sample not found.")
    path=ROOT/rec["stored_path"]
    try:
        with np.load(path,allow_pickle=False) as z:
            raw=np.asarray(z["iq_samples"])
        if np.iscomplexobj(raw): iq=raw.reshape(-1)
        elif raw.ndim==2 and raw.shape[1]==2: iq=raw[:,0]+1j*raw[:,1]
        else: raise ValueError("Expected complex samples or Nx2 I/Q pairs.")
        if iq.size<1024: raise ValueError("At least 1024 I/Q values are required for streaming.")
    except Exception as exc: raise HTTPException(422,f"Invalid I/Q file: {exc}")
    with connect() as con:
        cur=con.execute("INSERT INTO sessions(source,mode,started_at,notes,sample_rate) VALUES(?,?,?,?,?)",
          (rec["file_name"],"recorded_iq_playback",now(),f"label={rec['label']}; center_frequency_mhz={center_frequency_mhz}",sample_rate_hz))
        sid=cur.lastrowid
    async def stream_iq():
        nfft=1024
        try:
         for start in range(0,len(iq)-nfft+1,nfft):
            block=iq[start:start+nfft]
            offsets,power=power_spectrum(block,nfft,"hann")
            noise=estimate_noise_floor(power)
            active=detect_active_bins(power,noise,6)
            peak=int(np.argmax(power)); peak_mhz=center_frequency_mhz+float(offsets[peak]*sample_rate_hz/1e6)
            ts=now()
            frame={"type":"spectrum_frame","timestamp":ts,"band":rec["label"],"center_frequency_mhz":center_frequency_mhz,
              "sample_rate_hz":sample_rate_hz,"fft_size":nfft,"frequency_offset_hz":offsets.tolist(),
              "power_db":power.tolist(),"noise_floor_db":noise,"active_bin_count":int(active.sum()),
              "peak_frequency_mhz":peak_mhz,"peak_power_db":float(power[peak]),"source":"recorded_iq_file"}
            await broadcast(frame)
            if active.any():
                with connect() as con:
                    cur=con.execute("""INSERT INTO detections(session_id,timestamp,frequency_mhz,signal_strength_dbm,
                      bandwidth,protocol,modulation,confidence,anomaly,source,model_version,snr_db)
                      VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (sid,ts,peak_mhz,float(power[peak]),int(active.sum()),None,None,None,0,"recorded_iq_file",
                       "unclassified; waveform classifier unavailable",float(power[peak]-noise)))
            await asyncio.sleep(interval_seconds)
         with connect() as con: con.execute("UPDATE sessions SET ended_at=? WHERE id=?",(now(),sid))
         await broadcast({"type":"iq_playback","running":False,"session_id":sid})
        except asyncio.CancelledError:
         with connect() as con: con.execute("UPDATE sessions SET ended_at=? WHERE id=?",(now(),sid))
         await broadcast({"type":"iq_playback","running":False,"session_id":sid,"stopped":True})
         raise
    iq_playback["session_id"]=sid
    iq_playback["task"]=asyncio.create_task(stream_iq())
    return {"accepted":True,"session_id":sid,"sample_id":sample_id,"sample_count":int(iq.size),
            "center_frequency_mhz":center_frequency_mhz,"sample_rate_hz":sample_rate_hz,
            "note":"Recorded I/Q file playback; not live RF reception."}

@app.post("/api/v2/acquisition/stop")
async def acquisition_stop():
    await acquisition.stop()
    if iq_playback["task"] and not iq_playback["task"].done():
        iq_playback["task"].cancel()
        try: await iq_playback["task"]
        except asyncio.CancelledError: pass
    iq_playback["task"]=None
    if live_session["id"] is not None:
        with connect() as con: con.execute("UPDATE sessions SET ended_at=? WHERE id=?",(now(),live_session["id"]))
        live_session["id"]=None
    return {"stopped":True,"status":acquisition.status()}

async def store_live_detection(band,frequency_mhz,peak_db,noise_db,active_bins,timestamp):
    with connect() as con:
        sid=live_session["id"]
        if sid is not None:
            con.execute("UPDATE sessions SET band_id=?,sample_rate=? WHERE id=?",
              (band["id"],band["sample_rate"],sid))
        cur=con.execute("""INSERT INTO detections(session_id,timestamp,frequency_mhz,signal_strength_dbm,
          bandwidth,protocol,modulation,confidence,anomaly,source_row_index,source,model_version,snr_db)
          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
          (sid,timestamp,frequency_mhz,peak_db,active_bins,None,None,None,0,None,"rtl_sdr_fft",
           "unclassified; raw-IQ model not available",peak_db-noise_db))
        did=cur.lastrowid
    await broadcast({"type":"detection","id":did,"timestamp":timestamp,"frequency_mhz":frequency_mhz,
      "signal_strength_dbm":peak_db,"bandwidth":None,"protocol":None,"modulation":None,
      "confidence":None,"anomaly":False,"source":"rtl_sdr_fft","noise_floor_db":noise_db})

@app.post("/api/v2/signal/analyze-sample")
def analyze_sample(req:FFTRequest):
    if req.sample_id is None: raise HTTPException(422,"sample_id is required.")
    with connect() as con:
        sample=con.execute("SELECT * FROM dataset_samples WHERE id=? AND active=1",(req.sample_id,)).fetchone()
    if not sample: raise HTTPException(404,"I/Q sample not found.")
    p=ROOT/sample["stored_path"]
    if not p.exists(): raise HTTPException(410,"Stored I/Q sample file is missing.")
    try:
        with np.load(p,allow_pickle=False) as z:
            iq=np.asarray(z["iq_samples"])
        if np.iscomplexobj(iq): x=iq.reshape(-1)
        elif iq.ndim==2 and iq.shape[1]==2: x=iq[:,0]+1j*iq[:,1]
        else: raise ValueError("Expected complex iq_samples or Nx2 [I,Q] samples.")
        offsets,power=power_spectrum(x,req.fft_size,req.window)
        noise=estimate_noise_floor(power,req.noise_percentile)
        mask=detect_active_bins(power,noise,req.threshold_margin_db)
        peak=int(np.argmax(power))
        # Record how this real-world I/Q signal was defined, so the database
        # keeps the same check-and-balance for uploaded signals as for ML
        # predictions: which method defined it, and what it found.
        try:
            with connect() as con:
                con.execute("""INSERT INTO predictions(created_at,user_id,task,algorithm,model_display_name,input_source,source_ref,frequency_mhz,predicted_label,confidence,actual_label,features_json)
                  VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",(now(),None,"iq_signal","fft_analysis","FFT signal processing (not ML)","iq_upload",f"dataset sample {req.sample_id}",None,
                  f"peak bin {peak}, {int(mask.sum())} active bins, peak {float(power[peak]):.1f} dB",None,sample["label"],
                  json.dumps({"fft_size":req.fft_size,"window":req.window,"noise_floor_db":float(noise)})))
        except Exception: pass
        return {"sample_id":req.sample_id,"label":sample["label"],"sample_count":int(x.size),
          "fft_size":req.fft_size,"window":req.window,"frequency_offset_normalized":offsets.tolist(),
          "power_db":power.tolist(),"noise_floor_db":noise,"active_bin_count":int(mask.sum()),
          "peak_bin":peak,"peak_power_db":float(power[peak]),
          "timestamp":now(),"note":"Frequency offsets are normalized because this archive has no center-frequency/sample-rate metadata."}
    except Exception as exc: raise HTTPException(422,f"Cannot process I/Q sample: {exc}")

@app.get("/api/v2/alerts/rules")
def get_alert_rules():
    with connect() as con: return [dict(r) for r in con.execute("SELECT * FROM alert_rules ORDER BY severity")]
class AlertRuleUpdate(BaseModel):
    anomaly_threshold:float=Field(ge=0,le=1)
    quiet_period_seconds:int=Field(ge=0,le=86400)
    email_enabled:bool=False
    sms_enabled:bool=False
@app.put("/api/v2/alerts/rules/{severity}")
def update_alert_rule(severity:str,body:AlertRuleUpdate,user=Depends(require_roles("administrator"))):
    if severity not in ("low","medium","high"): raise HTTPException(422,"Severity must be low, medium or high.")
    with connect() as con:
        cur=con.execute("""UPDATE alert_rules SET anomaly_threshold=?,quiet_period_seconds=?,
          email_enabled=?,sms_enabled=?,updated_at=? WHERE severity=?""",
          (body.anomaly_threshold,body.quiet_period_seconds,int(body.email_enabled),int(body.sms_enabled),now(),severity))
        if not cur.rowcount: raise HTTPException(404,"Alert rule not found.")
    audit(user["id"],"alert_rule_updated","alert_rule",severity,json.dumps(body.model_dump()))
    return {"severity":severity,**body.model_dump(),"note":"SMTP/SMS delivery requires separately configured provider credentials; no message is sent by this endpoint."}

# ---------- ML training, model registry and benchmark evidence (Modules 3–4) ----------
@app.post("/api/v2/ml/train")
def train_models_endpoint(user=Depends(require_roles("researcher","administrator"))):
    try:
        result=train_all()
        with connect() as con:
            for item in result["models"]:
                con.execute("""INSERT OR REPLACE INTO model_registry(model_name,version,algorithm,model_path,
                  metrics_json,dataset_reference,trained_at,active) VALUES(?,?,?,?,?,?,?,0)""",
                  (item["name"],item["version"],item["metrics"].get("model",item["metrics"].get("algorithm","unknown")),
                   str((MODELS/{"modulation_random_forest":"modulation_classifier.joblib","jamming_random_forest":"jamming_classifier.joblib","isolation_forest":"anomaly_detector.joblib"}.get(item["name"],"")).relative_to(ROOT)),
                   json.dumps(item["metrics"]),json.dumps(result["source_files"]),result["created_at"]))
        audit(user["id"],"model_training_completed","model_registry","latest",f"models={len(result['models'])}")
        return result
    except Exception as exc: raise HTTPException(500,f"Training failed: {type(exc).__name__}: {exc}")

@app.get("/api/v2/ml/metrics")
def ml_metrics():
    p=MODELS/"latest_training_metrics.json"
    if not p.exists(): raise HTTPException(404,"No reproducible training run recorded yet.")
    return json.loads(p.read_text(encoding="utf-8"))

@app.get("/api/v2/models")
def model_registry():
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM model_registry ORDER BY id DESC")]
@app.post("/api/v2/models/{model_id}/activate")
def activate_model(model_id:int,user=Depends(require_roles("researcher","administrator"))):
    with connect() as con:
        row=con.execute("SELECT * FROM model_registry WHERE id=?",(model_id,)).fetchone()
        if not row: raise HTTPException(404,"Model version not found.")
        con.execute("UPDATE model_registry SET active=0 WHERE model_name=?",(row["model_name"],))
        con.execute("UPDATE model_registry SET active=1 WHERE id=?",(model_id,))
    audit(user["id"],"model_version_activated","model_version",str(model_id))
    return {"activated":model_id,"warning":"Registry activation is recorded. Runtime model hot-reload is not enabled; restart the backend to load updated model files."}

# ---------- Runtime model selection, prediction log & researcher datasets ----------
# Task summary: (1) at run time the user picks WHICH of the 12 benchmarked
# algorithms performs a prediction; every prediction is written to the
# `predictions` table with the model that made it. (2) Researchers can add
# datasets; retraining learns from those datasets AND from predictions that a
# researcher confirmed/corrected (feedback), so patterns from reviewed
# predictions feed the next model version.
USER_DATASETS_DIR=ROOT/"data"/"user_datasets"

def _log_prediction(user_id,task,algorithm,input_source,source_ref,frequency,predicted,confidence,actual,session_id,features):
    disp=sel.ALGORITHMS.get(algorithm,(algorithm,))[0]
    with connect() as con:
        cur=con.execute("""INSERT INTO predictions(created_at,user_id,task,algorithm,model_display_name,input_source,source_ref,frequency_mhz,predicted_label,confidence,actual_label,session_id,features_json)
          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",(now(),user_id,task,algorithm,disp,input_source,source_ref,frequency,predicted,confidence,actual,session_id,
          json.dumps(features) if features is not None else None))
        return cur.lastrowid

@app.get("/api/v2/ml/selectable-models")
def selectable_models_list():
    return sel.list_models()

class ClassifyRequest(BaseModel):
    task:str=Field(pattern="^(modulation|jamming)$")
    algorithm:str|None=None
    source_row_index:int|None=None
    features:dict|None=None

@app.post("/api/v2/ml/classify")
def classify_with_selected_model(body:ClassifyRequest,user=Depends(current_user)):
    task=body.task; algo=body.algorithm or sel.DEFAULT_ALGORITHM[task]
    if algo not in sel.ALGORITHMS: raise HTTPException(422,f"Unknown algorithm '{algo}'")
    try:
        if task=="modulation":
            if body.source_row_index is not None:
                rows=rf_df[rf_df["row_index"]==body.source_row_index]
                if rows.empty: raise HTTPException(404,"source_row_index not found in the RF dataset")
                row=rows.iloc[0]; vec=sel.encode_mod_row(row,sel.get_encoders())
                actual=str(row.modulation); freq=float(row.frequency_mhz); ref=f"rf row_index {body.source_row_index}"
            elif body.features:
                vec=sel.encode_mod_row(body.features,sel.get_encoders())
                actual=None; freq=float(body.features["frequency_mhz"]); ref="manual features"
            else: raise HTTPException(422,"Provide source_row_index or features")
        else:
            if body.source_row_index is not None:
                if not (0<=body.source_row_index<len(jam_df)): raise HTTPException(404,"source_row_index out of range for the jamming dataset")
                row=jam_df.iloc[body.source_row_index]; vec=[float(row[c]) for c in JAM_FEATURES]
                actual=str(row.class_hint); freq=float(row.capture_frequency_mhz); ref=f"jamming row {body.source_row_index}"
            elif body.features:
                vec=[float(body.features[k]) for k in JAM_FEATURES]
                actual=None; freq=vec[0]; ref="manual features"
            else: raise HTTPException(422,"Provide source_row_index or features")
        label,conf=sel.predict(task,algo,vec)
    except LookupError as e: raise HTTPException(409,str(e))
    pid=_log_prediction(user["id"],task,algo,"manual_classify",ref,freq,label,conf,actual,None,vec)
    return {"prediction_id":pid,"task":task,"algorithm":algo,"model":sel.ALGORITHMS[algo][0],
      "predicted_label":label,"confidence":conf,"actual_label":actual,"source_ref":ref,
      "note":"Logged to the database (predictions table) together with the model that classified this signal."}

@app.get("/api/v2/ml/predictions")
def list_predictions(limit:int=Query(100,ge=1,le=500),task:str|None=None,algorithm:str|None=None):
    q="SELECT p.*,u.name AS user_name,u.email AS user_email FROM predictions p LEFT JOIN users u ON u.id=p.user_id WHERE 1=1"; args=[]
    if task: q+=" AND p.task=?"; args.append(task)
    if algorithm: q+=" AND p.algorithm=?"; args.append(algorithm)
    q+=" ORDER BY p.id DESC LIMIT ?"; args.append(limit)
    with connect() as con:
        items=[dict(r) for r in con.execute(q,args)]
        total=con.execute("SELECT COUNT(*) c FROM predictions").fetchone()["c"]
    return {"items":items,"total":total}

class FeedbackRequest(BaseModel):
    status:str=Field(pattern="^(confirmed|corrected)$")
    correct_label:str|None=None

@app.post("/api/v2/ml/predictions/{prediction_id}/feedback")
def prediction_feedback(prediction_id:int,body:FeedbackRequest,user=Depends(require_roles("researcher","administrator"))):
    with connect() as con:
        row=con.execute("SELECT * FROM predictions WHERE id=?",(prediction_id,)).fetchone()
        if not row: raise HTTPException(404,"Prediction not found")
        if body.status=="confirmed": actual=row["predicted_label"]
        else:
            if not body.correct_label: raise HTTPException(422,"correct_label is required when correcting a prediction")
            actual=body.correct_label
        con.execute("UPDATE predictions SET feedback_status=?,actual_label=? WHERE id=?",(body.status,actual,prediction_id))
    audit(user["id"],"prediction_feedback","prediction",str(prediction_id),f"{body.status} -> {actual}")
    return {"prediction_id":prediction_id,"feedback_status":body.status,"actual_label":actual,
      "note":"Reviewed predictions join the training data at the next retrain, so the models learn from confirmed/corrected predictions."}

@app.get("/api/v2/datasets")
def list_all_datasets():
    with connect() as con: uploaded=[dict(r) for r in con.execute("SELECT * FROM user_datasets ORDER BY id DESC")]
    builtin=[{"name":"rf_signal_extracted.csv","task_type":"modulation","rows":int(len(rf_df)),"source":"supplied with project"},
             {"name":"jamming_extracted.csv","task_type":"jamming","rows":int(len(jam_df)),"source":"supplied with project"}]
    return {"builtin":builtin,"uploaded":uploaded}

@app.post("/api/v2/datasets/upload")
async def upload_dataset(file:UploadFile=File(...),task_type:str=Form(...),user=Depends(require_roles("researcher","administrator"))):
    if task_type not in ("modulation","jamming"): raise HTTPException(422,"task_type must be 'modulation' or 'jamming'")
    if not (file.filename or "").lower().endswith(".csv"): raise HTTPException(422,"Only CSV datasets are supported")
    raw=await file.read()
    try: df=pd.read_csv(io.BytesIO(raw))
    except Exception as e: raise HTTPException(422,f"Could not parse the CSV: {e}")
    required=(["frequency_mhz","signal_strength_dbm","bandwidth","device_type","antenna_type","weather","interference_type","modulation"]
              if task_type=="modulation" else JAM_FEATURES+["class_hint"])
    missing=[c for c in required if c not in df.columns]
    if missing: raise HTTPException(422,f"Missing required columns for a {task_type} dataset: {missing}")
    if len(df)==0: raise HTTPException(422,"The CSV has no data rows")
    USER_DATASETS_DIR.mkdir(parents=True,exist_ok=True)
    safe="".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in Path(file.filename).name)
    stored=f"{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{safe}"
    (USER_DATASETS_DIR/stored).write_bytes(raw)
    with connect() as con:
        cur=con.execute("""INSERT INTO user_datasets(name,task_type,stored_filename,rows,columns_json,uploaded_by,uploaded_at,status)
          VALUES(?,?,?,?,?,?,?,?)""",(file.filename,task_type,stored,int(len(df)),json.dumps(list(df.columns)),user["id"],now(),"ready"))
        did=cur.lastrowid
    audit(user["id"],"dataset_uploaded","user_dataset",str(did),f"{file.filename} ({task_type}, {len(df)} rows)")
    return {"dataset_id":did,"name":file.filename,"task_type":task_type,"rows":int(len(df)),"status":"ready",
      "note":"Dataset stored in the database registry. Press Retrain to include it in model training."}

def _build_training_extras():
    """Encoded extra training rows: researcher datasets + reviewed feedback."""
    _Xm,_ym,_Xj,_yj,encoders=sel.prepare_base_data()
    mod_X,mod_y,jam_X,jam_y=[],[],[],[]
    counts={"dataset_rows_modulation":0,"dataset_rows_jamming":0,"feedback_rows":0}
    with connect() as con:
        datasets=[dict(r) for r in con.execute("SELECT * FROM user_datasets WHERE status='ready'")]
        feedback=[dict(r) for r in con.execute("SELECT * FROM predictions WHERE feedback_status IN ('confirmed','corrected') AND features_json IS NOT NULL AND actual_label IS NOT NULL")]
    used_ids=[]
    for ds in datasets:
        try:
            df=pd.read_csv(USER_DATASETS_DIR/ds["stored_filename"])
            if ds["task_type"]=="modulation":
                for c in ["frequency_mhz","signal_strength_dbm","bandwidth"]: df[c]=pd.to_numeric(df[c],errors="coerce")
                df=df.dropna(subset=["frequency_mhz","signal_strength_dbm","bandwidth","modulation"])
                for _,r in df.iterrows(): mod_X.append(sel.encode_mod_row(r,encoders)); mod_y.append(str(r["modulation"]))
                counts["dataset_rows_modulation"]+=int(len(df))
            else:
                for c in JAM_FEATURES: df[c]=pd.to_numeric(df[c],errors="coerce")
                df=df.dropna(subset=JAM_FEATURES+["class_hint"])
                for _,r in df.iterrows(): jam_X.append([float(r[c]) for c in JAM_FEATURES]); jam_y.append(str(r["class_hint"]))
                counts["dataset_rows_jamming"]+=int(len(df))
            used_ids.append(ds["id"])
        except Exception:
            continue
    for fb in feedback:
        try: vec=json.loads(fb["features_json"])
        except Exception: continue
        if fb["task"]=="modulation": mod_X.append(vec); mod_y.append(fb["actual_label"])
        elif fb["task"]=="jamming": jam_X.append(vec); jam_y.append(fb["actual_label"])
        else: continue
        counts["feedback_rows"]+=1
    extra_mod=(np.array(mod_X,dtype=float),np.array(mod_y,dtype=str)) if mod_y else None
    extra_jam=(np.array(jam_X,dtype=float),np.array(jam_y,dtype=str)) if jam_y else None
    return extra_mod,extra_jam,counts,used_ids

def _run_retrain(run_id,user_id):
    try:
        extra_mod,extra_jam,counts,used_ids=_build_training_extras()
        result=train_all(extra_mod=extra_mod,extra_jam=extra_jam)
        sel.train_selectable_models(extra_mod=extra_mod,extra_jam=extra_jam)
        paths={"modulation_random_forest":"modulation_classifier.joblib","jamming_random_forest":"jamming_classifier.joblib","isolation_forest":"anomaly_detector.joblib"}
        with connect() as con:
            for item in result["models"]:
                fname=paths.get(item["name"],"")
                con.execute("""INSERT OR REPLACE INTO model_registry(model_name,version,algorithm,model_path,metrics_json,dataset_reference,trained_at,active)
                  VALUES(?,?,?,?,?,?,?,0)""",(item["name"],item["version"],item["metrics"].get("model",item["metrics"].get("algorithm","unknown")),
                  str((MODELS/fname).relative_to(ROOT)) if fname else "",json.dumps(item["metrics"]),json.dumps(result["source_files"]),result["created_at"]))
            for did in used_ids: con.execute("UPDATE user_datasets SET used_in_training=1 WHERE id=?",(did,))
            con.execute("UPDATE training_runs SET status='completed',finished_at=?,results_json=? WHERE id=?",
              (now(),json.dumps({"extra_rows":counts,"production_models":[{"name":m["name"],"accuracy":m["metrics"].get("accuracy")} for m in result["models"]]}),run_id))
        audit(user_id,"model_retrained_with_datasets","training_run",str(run_id),json.dumps(counts))
    except Exception as exc:
        with connect() as con:
            con.execute("UPDATE training_runs SET status='failed',finished_at=?,results_json=? WHERE id=?",
              (now(),json.dumps({"error":f"{type(exc).__name__}: {exc}"}),run_id))

@app.post("/api/v2/ml/retrain")
def retrain_with_datasets(user=Depends(require_roles("researcher","administrator"))):
    with connect() as con:
        cur=con.execute("INSERT INTO training_runs(started_at,triggered_by,status) VALUES(?,?,?)",(now(),user["id"],"running"))
        run_id=cur.lastrowid
    threading.Thread(target=_run_retrain,args=(run_id,user["id"]),daemon=True).start()
    return {"training_run_id":run_id,"status":"running",
      "note":"Training runs in the background on: supplied datasets + researcher-uploaded datasets + reviewed (confirmed/corrected) predictions. Poll /api/v2/ml/training-runs for the result."}

@app.get("/api/v2/ml/training-runs")
def training_runs(limit:int=Query(20,ge=1,le=100)):
    with connect() as con: return [dict(r) for r in con.execute("SELECT * FROM training_runs ORDER BY id DESC LIMIT ?",(limit,))]

@app.post("/api/v2/ml/train-cnn")
def train_cnn_endpoint():
    try:
        from .cnn_benchmark import train_cnn
        return train_cnn()
    except Exception as exc:
        raise HTTPException(422, f"CNN benchmark was not run: {type(exc).__name__}: {exc}")

@app.get("/api/v2/ml/benchmark/metrics")
def cnn_benchmark_metrics():
    p=MODELS/"cnn_iq_benchmark"/"metrics.json"
    if not p.exists(): raise HTTPException(404,"No CNN benchmark run is recorded.")
    return json.loads(p.read_text(encoding="utf-8"))

@app.get("/api/v2/ml/benchmark/status")
def benchmark_status():
    return {"benchmark":"small 1-D CNN modulation benchmark","status":"blocked_missing_dataset",
      "required_data":"Labeled raw complex I/Q modulation benchmark arrays with train/test methodology.",
      "available_data":{"rf_signal_extracted.csv":"metadata rows only","radio_signals_sft_train.csv":"instruction/input/output text rows","radio_signals_sft_val.csv":"instruction/input/output text rows"},
      "result":None,"reason":"No supplied file contains raw I/Q arrays for the proposal's CNN benchmark. No CNN accuracy is reported."}

@app.get("/api/v2/occupancy/trends")
def occupancy_trends(window:str=Query("day",pattern="^(hour|day|week)$")):
    # Records are grouped by UTC time and frequency; this is an observed detection count, not a calibrated duty-cycle.
    with connect() as con:
        rows=con.execute("SELECT timestamp,frequency_mhz FROM detections ORDER BY timestamp DESC LIMIT 10000").fetchall()
    from collections import defaultdict
    counts=defaultdict(int)
    for row in rows:
        dt=datetime.fromisoformat(row["timestamp"].replace("Z","+00:00"))
        if window=="hour": key=dt.strftime("%Y-%m-%d %H:00")
        elif window=="day": key=dt.strftime("%Y-%m-%d")
        else: key=f"{dt.isocalendar().year}-W{dt.isocalendar().week:02d}"
        counts[(key,round(float(row["frequency_mhz"] or 0),3))]+=1
    return {"window":window,"metric":"stored detection count by frequency and UTC time bucket",
      "items":[{"period":k[0],"frequency_mhz":k[1],"detections":v} for k,v in sorted(counts.items())]}

@app.get("/api/v2/export/detections.csv")
def export_detections():
    from fastapi.responses import StreamingResponse
    import io
    with connect() as con: rows=con.execute("SELECT * FROM detections ORDER BY id").fetchall()
    df=pd.DataFrame([dict(r) for r in rows])
    buf=io.StringIO(); df.to_csv(buf,index=False)
    return StreamingResponse(iter([buf.getvalue()]),media_type="text/csv",
      headers={"Content-Disposition":"attachment; filename=spectrasense_detections.csv"})

@app.get("/api/v2/dataset/metadata.csv")
def export_dataset_metadata():
    from fastapi.responses import StreamingResponse
    import io
    with connect() as con:
        rows=con.execute("""SELECT id,file_name,label,snr_db,source,labeler_id,reviewer_id,
          reviewed_at,sample_count,sample_shape,created_at FROM dataset_samples WHERE active=1 ORDER BY id""").fetchall()
    buf=io.StringIO()
    pd.DataFrame([dict(r) for r in rows]).to_csv(buf,index=False)
    return StreamingResponse(iter([buf.getvalue()]),media_type="text/csv",
      headers={"Content-Disposition":"attachment; filename=spectrasense_dataset_manifest.csv"})

@app.post("/api/v2/maintenance/archive")
def archive_old_detections(days:int=Query(90,ge=1,le=3650),user=Depends(require_roles("administrator"))):
    cutoff=(datetime.now(timezone.utc)-pd.Timedelta(days=days)).isoformat()
    with connect() as con:
        old=con.execute("SELECT * FROM detections WHERE timestamp<?",(cutoff,)).fetchall()
        if not old:return {"archived":0,"message":"No detections older than the selected retention period."}
        archive_dir=ROOT/"data"/"archive"; archive_dir.mkdir(parents=True,exist_ok=True)
        target=archive_dir/f"detections_before_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.csv"
        pd.DataFrame([dict(r) for r in old]).to_csv(target,index=False)
        ids=[r["id"] for r in old]
        con.executemany("UPDATE detections SET archived=1 WHERE id=?",[(i,) for i in ids])
    audit(user["id"],"detections_archived","detection",str(len(old)),f"days={days}; file={target.name}")
    return {"archived":len(old),"archive_file":str(target.relative_to(ROOT)),
            "note":"Detection records remain in the database; archived flag is set as required by the SRS."}


@app.websocket("/ws")
async def websocket_endpoint(ws:WebSocket):
    token=ws.query_params.get("token","")
    import hashlib
    from datetime import datetime, timezone
    with connect() as con:
        session=con.execute("""SELECT u.active,s.expires_at FROM auth_sessions s
          JOIN users u ON u.id=s.user_id WHERE s.token_hash=?""",
          (hashlib.sha256(token.encode()).hexdigest(),)).fetchone() if token else None
    if not session or not session["active"] or datetime.fromisoformat(session["expires_at"])<=datetime.now(timezone.utc):
        await ws.close(code=1008,reason="Authentication required")
        return
    await ws.accept(); clients.add(ws)
    try:
        await ws.send_json({"type":"connected","timestamp":now(),"playback_running":playback["running"]})
        while True: await ws.receive_text()
    except (WebSocketDisconnect,Exception): clients.discard(ws)


# Serve the compiled React frontend from the same local FastAPI process.
# This allows a single local server and avoids needing a separate Vite process.
FRONTEND_DIST = ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
