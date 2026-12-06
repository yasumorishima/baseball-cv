"""Where the C3D analyses read and write (repository-relative, so any working directory works).

Each analysis writes into data/output/<its folder>/ (core, body_efficiency, head_stability, lead_leg_block).
Exception: PUBLISHED files stay directly in data/output/, because articles (Zenn) and the profile README embed them
by raw.githubusercontent.com URL; moving them would break those pages.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "output"

PUBLISHED = frozenset({
    "skeleton_pitching_anim.gif", "skeleton_hitting_anim.gif",             # Zenn + profile README
    "correlation_pitching.png", "scatter_pitching.png", "kinematic_sequence_pitching.png",
    "body_efficiency_breakdown.png", "efficient_thrower_comparison.gif", "efficient_throwing_story.png",
    "body_efficiency_hitting_breakdown.png", "efficient_hitter_comparison.gif", "efficient_hitting_story.png",
    "llb_brace_hitting.png", "llb_knee_detail_hitting.gif", "llb_wall_hitting.gif",
})


def output_path(topic, name):
    """data/output/<name> for a PUBLISHED file, else data/output/<topic>/<name> (folder created)."""
    if name in PUBLISHED:
        return OUTPUT_DIR / name
    d = OUTPUT_DIR / topic
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def features_csv(mode):
    """Per-trial features written by core/statcast_correlation.py."""
    return OUTPUT_DIR / "core" / f"features_{mode}.csv"
