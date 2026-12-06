import sys
from pathlib import Path

# The scripts under test live in video_pose/ (scripts are grouped by analysis since 2026-12-06).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video_pose"))
