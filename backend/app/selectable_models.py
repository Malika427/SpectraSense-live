"""Runtime-selectable benchmark models for SpectraSense.

During model selection, 12 classifiers were benchmarked on the supplied
datasets (5-fold stratified CV, seed 42; see docs/model_benchmark_results.json
and docs/MODEL_SELECTION.md). This module trains those same 12 algorithms on
the same 80% train split the production models use, so that at run time the
user can choose WHICH model performs a prediction instead of being locked to
the production default — and so that model differences stay genuine on
held-out records.

Design rules (the existing project must keep working exactly as before):
- The production models in backend/models/ are untouched by this module.
- Every selectable model is optional at run time: if its library is not
  installed (xgboost / lightgbm / catboost live in the optional
  requirements-models.txt), the model is reported as unavailable and the
  production default (RandomForest) keeps serving predictions.
- Benchmark CV numbers shown in the UI come from
  docs/model_benchmark_results.json and are labelled as benchmark evidence.
"""
from __future__ import annotations

import importlib.util
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from .ml_service import RF_FEATURES, JAM_FEATURES, CAT_COLS, DATA, MODEL_DIR

SELECTABLE_DIR = MODEL_DIR / "selectable"
MANIFEST_PATH = SELECTABLE_DIR / "manifest.json"
ROOT = Path(__file__).resolve().parents[2]

# key -> (benchmark display name, python library that must be importable)
ALGORITHMS = {
    "dummy": ("Dummy (majority)", "sklearn"),
    "logistic_regression": ("LogisticRegression", "sklearn"),
    "knn": ("kNN(5)", "sklearn"),
    "decision_tree": ("DecisionTree", "sklearn"),
    "random_forest": ("RandomForest", "sklearn"),
    "extra_trees": ("ExtraTrees", "sklearn"),
    "hist_gradient_boosting": ("HistGradientBoosting", "sklearn"),
    "svc": ("SVC(rbf)", "sklearn"),
    "mlp": ("MLP", "sklearn"),
    "xgboost": ("XGBoost", "xgboost"),
    "lightgbm": ("LightGBM", "lightgbm"),
    "catboost": ("CatBoost", "catboost"),
}
DEFAULT_ALGORITHM = {"modulation": "random_forest", "jamming": "random_forest"}
TASKS = ("modulation", "jamming")

_cache: dict = {}
_lock = threading.Lock()


# --------------------------------------------------------------------------
# Data preparation — mirrors backend/app/ml_service.py train_all() exactly,
# so a feature vector means the same thing to every model in the project.
# --------------------------------------------------------------------------
def _load_encoders(rf: pd.DataFrame) -> dict:
    saved = MODEL_DIR / "feature_encoders.joblib"
    if saved.exists():
        try:
            return joblib.load(saved)
        except Exception:
            pass
    encoders = {}
    for c in CAT_COLS:
        enc = LabelEncoder()
        enc.fit(rf[c].fillna("unknown").astype(str))
        encoders[c] = enc
    return encoders


def encode_mod_row(raw: dict, encoders: dict) -> list:
    """Encode one raw RF-metadata record into the app feature vector."""
    def code(col, value):
        enc = encoders[col]
        value = "unknown" if value is None else str(value)
        classes = list(enc.classes_)
        return float(classes.index(value)) if value in classes else float(len(classes))

    return [
        float(raw["frequency_mhz"]),
        float(raw["signal_strength_dbm"]),
        float(raw["bandwidth"]),
        code("device_type", raw.get("device_type")),
        code("antenna_type", raw.get("antenna_type")),
        code("weather", raw.get("weather")),
        code("interference_type", raw.get("interference_type")),
    ]


_encoders_cache = None


def get_encoders() -> dict:
    """Production feature encoders (cached), for encoding live records."""
    global _encoders_cache
    if _encoders_cache is None:
        rf = pd.read_csv(DATA / "rf_signal_extracted.csv", usecols=CAT_COLS)
        _encoders_cache = _load_encoders(rf)
    return _encoders_cache


def prepare_base_data():
    """Return (X_mod, y_mod_labels, X_jam, y_jam_labels, encoders)."""
    rf = pd.read_csv(DATA / "rf_signal_extracted.csv")
    rf = rf.drop_duplicates(subset="row_index").reset_index(drop=True)
    for c in ["frequency_mhz", "signal_strength_dbm", "bandwidth"]:
        rf[c] = pd.to_numeric(rf[c], errors="coerce")
    rf = rf.dropna(subset=["frequency_mhz", "signal_strength_dbm", "bandwidth", "modulation"]).copy()
    encoders = _load_encoders(rf)
    for c in CAT_COLS:
        enc = encoders[c]
        classes = list(enc.classes_)
        rf[c + "_enc"] = rf[c].fillna("unknown").astype(str).map(
            lambda v: classes.index(v) if v in classes else len(classes))
    X_mod = rf[RF_FEATURES].astype(float).to_numpy()
    y_mod = rf["modulation"].astype(str).to_numpy()

    jam = pd.read_csv(DATA / "jamming_extracted.csv")
    for c in JAM_FEATURES:
        jam[c] = pd.to_numeric(jam[c], errors="coerce")
    jam = jam.dropna(subset=JAM_FEATURES + ["class_hint"]).copy()
    X_jam = jam[JAM_FEATURES].astype(float).to_numpy()
    y_jam = jam["class_hint"].astype(str).to_numpy()
    return X_mod, y_mod, X_jam, y_jam, encoders


def _factories():
    """Model constructors mirroring the 12-model benchmark configuration.

    One deliberate deviation: SVC uses probability=True so the UI can show a
    confidence value; the benchmark's plain SVC has no probability output.
    Tree ensembles use 200 trees (benchmark used 300) to keep the shipped
    package small; the CV figures in the manifest are the benchmark's own.
    """
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rs = 42
    models = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=2000))]),
        "knn": Pipeline([("s", StandardScaler()), ("c", KNeighborsClassifier(5))]),
        "decision_tree": DecisionTreeClassifier(random_state=rs),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=rs, n_jobs=-1),
        "extra_trees": ExtraTreesClassifier(n_estimators=200, random_state=rs, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=rs),
        "svc": Pipeline([("s", StandardScaler()), ("c", SVC(probability=True, random_state=rs))]),
        "mlp": Pipeline([("s", StandardScaler()), ("c", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=800, random_state=rs))]),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(n_estimators=200, random_state=rs, n_jobs=-1)
    except Exception:
        pass
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = LGBMClassifier(n_estimators=200, random_state=rs, n_jobs=-1, verbose=-1)
    except Exception:
        pass
    try:
        from catboost import CatBoostClassifier
        models["catboost"] = CatBoostClassifier(iterations=200, random_state=rs, verbose=0)
    except Exception:
        pass
    return models


def _benchmark_cv() -> dict:
    path = ROOT / "docs" / "model_benchmark_results.json"
    out = {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        by_display = {disp: key for key, (disp, _lib) in ALGORITHMS.items()}
        for task, rows in raw.items():
            out[task] = {}
            for display, mean, std in rows:
                key = by_display.get(display)
                if key:
                    out[task][key] = {"cv_accuracy": float(mean), "cv_std": float(std)}
    except Exception:
        pass
    return out


def train_selectable_models(extra_mod=None, extra_jam=None) -> dict:
    """Train all available algorithms for both tasks and write the manifest.

    extra_mod / extra_jam: optional (X_array, y_label_strings) tuples of
    additional ENCODED training rows (researcher datasets + reviewed
    prediction feedback), appended to the supplied data before fitting.
    """
    X_mod, y_mod, X_jam, y_jam, _enc = prepare_base_data()
    tasks_data = {"modulation": (X_mod, y_mod), "jamming": (X_jam, y_jam)}
    extras = {"modulation": extra_mod, "jamming": extra_jam}
    cv = _benchmark_cv()
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cv_source": "docs/model_benchmark_results.json — 5-fold stratified CV, seed 42, supplied datasets",
        "note": "Runtime models are fitted on the same 80% train split (seed 42) as the production models, plus any researcher-added rows; test_accuracy is measured on the held-out 20% so model behaviour on unseen records is genuine. CV figures are the benchmark's, kept as the comparison evidence.",
        "tasks": {},
    }
    for task, (X, y_labels) in tasks_data.items():
        extra = extras.get(task)
        n_extra = 0
        Xe = ye = None
        if extra is not None and len(extra[1]):
            Xe, ye = np.asarray(extra[0], dtype=float), np.asarray(extra[1], dtype=str)
            n_extra = len(ye)
        # One label encoder over base + extra labels (mirrors ml_service).
        le = LabelEncoder()
        le.fit(np.concatenate([y_labels, ye]) if ye is not None else y_labels)
        y_all = le.transform(y_labels)
        # Same 80/20 stratified split (seed 42) as the production models.
        # Selectable models train ONLY on the train split, so on held-out
        # records their predictions are genuine — switching models visibly
        # changes results instead of every model memorising the full dataset.
        idx_tr, idx_te = train_test_split(np.arange(len(y_all)), test_size=0.2,
                                          random_state=42, stratify=y_all)
        X_train, y_train = X[idx_tr], y_all[idx_tr]
        X_test, y_test = X[idx_te], y_all[idx_te]
        if Xe is not None:
            X_train = np.vstack([X_train, Xe])
            y_train = np.concatenate([y_train, le.transform(ye)])
        X, y = X_train, y_train
        task_dir = SELECTABLE_DIR / task
        task_dir.mkdir(parents=True, exist_ok=True)
        entries = {}
        best_key, best_cv = None, -1.0
        for key, (display, library) in ALGORITHMS.items():
            bench = cv.get(task, {}).get(key, {})
            if bench.get("cv_accuracy", -1) > best_cv:
                best_cv = bench.get("cv_accuracy", -1)
                best_key = key
            entries[key] = {
                "display_name": display, "library": library,
                "cv_accuracy": bench.get("cv_accuracy"), "cv_std": bench.get("cv_std"),
                "is_benchmark_best": False, "trained": False, "n_train": int(len(y)),
                "n_test": int(len(y_test)), "test_accuracy": None,
                "n_extra_rows": int(n_extra), "file": None,
            }
        if best_key:
            entries[best_key]["is_benchmark_best"] = True
        factories = _factories()
        for key, entry in entries.items():
            model = factories.get(key)
            if model is None:
                entry["unavailable_reason"] = f"{entry['library']} is not installed in this environment"
                continue
            try:
                model.fit(X, y)
                fname = f"{key}.joblib"
                joblib.dump(model, task_dir / fname, compress=3)
                entry["trained"] = True
                entry["file"] = f"{task}/{fname}"
                try:
                    entry["test_accuracy"] = float(accuracy_score(y_test, model.predict(X_test)))
                except Exception:
                    entry["test_accuracy"] = None
            except Exception as exc:  # one bad model must never block the rest
                entry["unavailable_reason"] = f"training failed: {type(exc).__name__}: {exc}"
        manifest["tasks"][task] = {"labels": [str(c) for c in le.classes_], "models": entries}
    SELECTABLE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with _lock:
        _cache.clear()
    return manifest


# --------------------------------------------------------------------------
# Run-time side: manifest, availability, cached loading, prediction.
# --------------------------------------------------------------------------
def load_manifest() -> dict | None:
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def library_available(library: str) -> bool:
    if library == "sklearn":
        return True
    try:
        return importlib.util.find_spec(library) is not None
    except Exception:
        return False


def list_models() -> dict:
    manifest = load_manifest()
    result = {"available": manifest is not None, "defaults": DEFAULT_ALGORITHM,
              "cv_source": None, "tasks": {}}
    if not manifest:
        return result
    result["cv_source"] = manifest.get("cv_source")
    for task in TASKS:
        rows = []
        for key, (display, library) in ALGORITHMS.items():
            entry = (manifest.get("tasks", {}).get(task, {}).get("models", {}) or {}).get(key, {})
            file_ok = bool(entry.get("file")) and (SELECTABLE_DIR / entry["file"]).exists()
            lib_ok = library_available(library)
            rows.append({
                "key": key, "display_name": display,
                "cv_accuracy": entry.get("cv_accuracy"), "cv_std": entry.get("cv_std"),
                "test_accuracy": entry.get("test_accuracy"),
                "is_benchmark_best": bool(entry.get("is_benchmark_best")),
                "is_default": DEFAULT_ALGORITHM[task] == key,
                "available": bool(file_ok and lib_ok),
                "unavailable_reason": None if (file_ok and lib_ok) else (
                    entry.get("unavailable_reason")
                    or (f"{library} library not installed (optional install)" if file_ok else "model file not trained yet")),
            })
        result["tasks"][task] = rows
    return result


def _get_model(task: str, key: str):
    cache_key = (task, key)
    with _lock:
        if cache_key in _cache:
            return _cache[cache_key]
    manifest = load_manifest()
    entry = (manifest or {}).get("tasks", {}).get(task, {}).get("models", {}).get(key) if manifest else None
    if not entry or not entry.get("file"):
        raise LookupError(f"Selectable model '{key}' for task '{task}' is not trained.")
    if not library_available(entry.get("library", "sklearn")):
        raise LookupError(f"Model '{key}' needs the optional '{entry.get('library')}' library, which is not installed.")
    model = joblib.load(SELECTABLE_DIR / entry["file"])
    labels = (manifest.get("tasks", {}).get(task, {}) or {}).get("labels") or []
    with _lock:
        _cache[cache_key] = (model, labels)
        # Cloud copy: cap the cache so switching through many models cannot
        # grow memory without bound on a 500 MiB instance. Oldest entries
        # (insertion order) are evicted first; they reload on next use.
        while len(_cache) > 4:
            _cache.pop(next(iter(_cache)))
    return model, labels


def predict(task: str, key: str, X) -> tuple[str, float | None]:
    """Return (predicted_label, confidence_or_None) for one feature row."""
    if task not in TASKS:
        raise LookupError(f"Unknown task '{task}'.")
    if key not in ALGORITHMS:
        raise LookupError(f"Unknown algorithm '{key}'.")
    model, labels = _get_model(task, key)
    X = np.asarray(X, dtype=float).reshape(1, -1)
    pred = model.predict(X)[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        try:
            confidence = float(np.max(model.predict_proba(X)[0]))
        except Exception:
            confidence = None
    idx = int(pred)
    label = labels[idx] if 0 <= idx < len(labels) else str(pred)
    return label, confidence
