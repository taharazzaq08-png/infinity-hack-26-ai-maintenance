"""Central configuration: paths, constants, thresholds."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("PDM_DATA_DIR", ROOT / "data" / "raw"))
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", ROOT / "artifacts"))
MANUALS_DIR = Path(os.getenv("MANUALS_DIR", ROOT / "manuals"))

SENSORS = ["volt", "rotate", "pressure", "vibration"]
ERROR_IDS = [f"error{i}" for i in range(1, 6)]

# A row is labelled 1 if the machine fails within this many hours.
HORIZON_HOURS = 24

STATUS_EMOJI = {"green": "🟢", "yellow": "🟡", "red": "🔴"}
