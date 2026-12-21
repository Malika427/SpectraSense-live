
"""Reproducible model training/evaluation on the exact supplied CSV data."""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import json, uuid
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data"/"provided"
MODEL_DIR=Path(__file__).resolve().parents[1]/"models"
MODEL_DIR.mkdir(parents=True,exist_ok=True)
RF_FEATURES=["frequency_mhz","signal_strength_dbm","bandwidth","device_type_enc","antenna_type_enc","weather_enc","interference_type_enc"]
CAT_COLS=["device_type","antenna_type","weather","interference_type"]
JAM_FEATURES=["capture_frequency_mhz","derived_mean_rssi","derived_mean_relpwr_db","derived_mean_avgpwr_db","derived_mean_magnitude"]

def _safe_metrics(y_true,y_pred,labels):
    return {
      "accuracy":float(accuracy_score(y_true,y_pred)),
      "classification_report":classification_report(y_true,y_pred,labels=list(range(len(labels))),target_names=[str(x) for x in labels],output_dict=True,zero_division=0),
      "confusion_matrix":confusion_matrix(y_true,y_pred,labels=list(range(len(labels)))).tolist(),
      "labels":[str(x) for x in labels]
    }

def train_all(random_state=42,test_size=0.2,extra_mod=None,extra_jam=None):
    # extra_mod / extra_jam: optional (X_array, y_label_strings) of additional
    # ENCODED training rows (researcher-uploaded datasets + reviewed prediction
    # feedback). Default None reproduces the original training exactly.
    results={"created_at":datetime.now(timezone.utc).isoformat(),"random_state":random_state,"test_size":test_size,
             "source_files":{},"models":[],"limitations":[],"extra_training_rows":{"modulation":0,"jamming":0}}
    rf=pd.read_csv(DATA/"rf_signal_extracted.csv")
    results["source_files"]["rf_signal_extracted.csv"]={"rows":len(rf),"sha256":_sha(DATA/"rf_signal_extracted.csv")}
    rf=rf.drop_duplicates(subset="row_index").reset_index(drop=True)
    for c in ["frequency_mhz","signal_strength_dbm","bandwidth"]:
        rf[c]=pd.to_numeric(rf[c],errors="coerce")
    rf=rf.dropna(subset=["frequency_mhz","signal_strength_dbm","bandwidth","modulation"]).copy()
    encoders={}
    for c in CAT_COLS:
        enc=LabelEncoder()
        rf[c+"_enc"]=enc.fit_transform(rf[c].fillna("unknown").astype(str))
        encoders[c]=enc
    X=rf[RF_FEATURES].astype(float).to_numpy(); y_labels=rf["modulation"].astype(str).to_numpy()
    if extra_mod is not None and len(extra_mod[1]):
        Xe,ye=extra_mod; X=np.vstack([X,np.asarray(Xe,dtype=float)]); y_labels=np.concatenate([y_labels,np.asarray(ye,dtype=str)])
        results["extra_training_rows"]["modulation"]=int(len(ye))
    le=LabelEncoder(); y=le.fit_transform(y_labels)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=random_state,stratify=y)
    clf=RandomForestClassifier(n_estimators=200,random_state=random_state,n_jobs=-1,class_weight=None)
    clf.fit(Xtr,ytr); pred=clf.predict(Xte)
    mod_metrics=_safe_metrics(yte,pred,le.classes_)
    mod_metrics.update({"model":"RandomForestClassifier","n_train":len(Xtr),"n_test":len(Xte),
      "features":RF_FEATURES,"label_source":"rf_signal_extracted.csv source modulation column",
      "warning":"Metadata-derived classification only; not RF waveform modulation recognition."})
    joblib.dump(clf,MODEL_DIR/"modulation_classifier.joblib")
    joblib.dump(le,MODEL_DIR/"modulation_label_encoder.joblib")
    joblib.dump(encoders,MODEL_DIR/"feature_encoders.joblib")
    results["models"].append({"name":"modulation_random_forest","version":_version(),"metrics":mod_metrics})
    # Isolation Forest fitted on the deduplicated metadata rows; contamination retained as supplied.
    iso=IsolationForest(contamination=0.1,random_state=random_state)
    iso.fit(X); flags=iso.predict(X)
    joblib.dump(iso,MODEL_DIR/"anomaly_detector.joblib")
    results["models"].append({"name":"isolation_forest","version":_version(),
      "metrics":{"algorithm":"IsolationForest","contamination":0.1,"fit_rows":len(X),
       "flagged_rows":int((flags==-1).sum()),"flagged_fraction":float((flags==-1).mean()),
       "warning":"Unsupervised outlier flags on metadata; not a validated malicious-transmission detector."}})
    jam=pd.read_csv(DATA/"jamming_extracted.csv")
    for c in JAM_FEATURES: jam[c]=pd.to_numeric(jam[c],errors="coerce")
    jam=jam.dropna(subset=JAM_FEATURES+["class_hint"]).copy()
    jy_labels=jam["class_hint"].astype(str).to_numpy(); jX=jam[JAM_FEATURES].astype(float).to_numpy()
    if extra_jam is not None and len(extra_jam[1]):
        Xe,ye=extra_jam; jX=np.vstack([jX,np.asarray(Xe,dtype=float)]); jy_labels=np.concatenate([jy_labels,np.asarray(ye,dtype=str)])
        results["extra_training_rows"]["jamming"]=int(len(ye))
    jl=LabelEncoder(); jy=jl.fit_transform(jy_labels)
    jtr,jte,jytr,jyte=train_test_split(jX,jy,test_size=test_size,random_state=random_state,stratify=jy)
    jclf=RandomForestClassifier(n_estimators=200,random_state=random_state,n_jobs=-1)
    jclf.fit(jtr,jytr); jp=jclf.predict(jte)
    jm=_safe_metrics(jyte,jp,jl.classes_); jm.update({"model":"RandomForestClassifier","n_train":len(jtr),"n_test":len(jte),
       "features":JAM_FEATURES,"label_source":"jamming_extracted.csv class_hint",
       "warning":"Random held-out split of supplied dataset; independent field validation is not available."})
    joblib.dump(jclf,MODEL_DIR/"jamming_classifier.joblib"); joblib.dump(jl,MODEL_DIR/"jamming_label_encoder.joblib")
    results["models"].append({"name":"jamming_random_forest","version":_version(),"metrics":jm})
    results["model_selection"]={
      "method":"12 classifiers benchmarked on the supplied datasets with the same features (5-fold stratified CV; leave-one-device-out for modulation). Full results: docs/model_benchmark_results.json; rationale: docs/MODEL_SELECTION.md.",
      "jamming":{"chosen":"RandomForestClassifier","cv_accuracy":0.9812,"note":"Best of 12 models benchmarked on jamming_extracted.csv."},
      "modulation":{"chosen":"RandomForestClassifier (EXPERIMENTAL)","cv_accuracy":0.1608,"chance_baseline":0.175,
        "note":"All 12 benchmarked models scored 14-18% (chance 17.5%), including XGBoost/LightGBM/CatBoost/MLP; leave-one-device-out also ~17.7%. Metadata does not determine modulation; genuine AMC requires raw I/Q (CLDNN/CNN path, see docs/MODEL_SELECTION.md)."},
      "anomaly":{"chosen":"IsolationForest","note":"Research-consensus default for small tabular metadata; unsupervised flags only."}}
    results["limitations"]=[
      "The RF extracted CSV contains metadata and source labels, not complex I/Q waveform arrays.",
      "The SFT train/validation CSV files contain instruction/input/output text records, not a modulation benchmark tensor dataset.",
      "No CNN benchmark was trained because the required public raw-I/Q modulation dataset is not present among the supplied files.",
      "Metrics describe the supplied dataset split only; no external or live receiver validation is claimed."
    ]
    out=MODEL_DIR/"latest_training_metrics.json"; out.write_text(json.dumps(results,indent=2,default=_json),encoding="utf-8")
    (MODEL_DIR/"training_metrics.txt").write_text(_human(results),encoding="utf-8")
    return results

def _version(): return datetime.now(timezone.utc).strftime("v%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:6]
def _sha(path):
    import hashlib
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def _json(o):
    if isinstance(o,(np.integer,)):return int(o)
    if isinstance(o,(np.floating,)):return float(o)
    if isinstance(o,np.ndarray):return o.tolist()
    raise TypeError(type(o).__name__)
def _human(r):
    lines=["SpectraSense reproducible model evaluation",f"Created: {r['created_at']}",f"Random state: {r['random_state']}",f"Test size: {r['test_size']}"]
    for m in r["models"]:
        lines += ["",m["name"],json.dumps(m["metrics"],indent=2,default=_json)]
    lines += ["","Limitations:"]+["- "+x for x in r["limitations"]]
    return "\n".join(lines)
