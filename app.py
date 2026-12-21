import os
os.environ.setdefault("SPECTRASENSE_DB", "/tmp/spectrasense.db")
from backend.app.main import app
