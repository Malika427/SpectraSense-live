import os, sys
os.environ.setdefault("SPECTRASENSE_DB", "/tmp/spectrasense.db")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.app.main import app
