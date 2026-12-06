"""Step 4: Skeleton features × Statcast/OBP metrics correlation analysis.

Uses Driveline OBP metadata (pitch speed, exit velocity) and skeleton features
(joint angles, angular velocities) to find correlations between body mechanics
and performance outcomes.

Usage:
    python core/statcast_correlation.py                      # Default: pitching
    python core/statcast_correlation.py --mode hitting        # Hitting analysis
    python core/statcast_correlation.py --mode both            # Both

Output:
    data/output/core/correlation_{mode}.png
    data/output/core/correlation_{mode}.csv
    data/output/core/scatter_{mode}.png
"""

import argparse
from pathlib import Path

import ezc3d
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from skeleton_analysis import (
    compute_angular_velocity,
    compute_elbow_flexion,
    compute_knee_flexion,
    compute_lead_leg_block_features,
    compute_shoulder_abduction,
    compute_release_features,
    compute_smoothness_features,
    compute_whip_features,
    compute_trunk_rotation,
    load_c3d,
)
from paths import RAW_DIR, OUTPUT_DIR, output_path



def parse_pitching_filename(filename):
    """Extract metadata from pitching C3D filename.

    Format: USERid_SESSIONid_HEIGHT_WEIGHT_PITCHNUMBER_PITCHTYPE_PITCHSPEED.c3d
    Speed: last 3 digits with implied decimal (e.g., 809 = 80.9 mph)
    """
    parts = Path(filename).stem.split("_")
    if len(parts) < 7:
        return None
    try:
        return {
            "user_id": parts[0],
            "session_id": parts[1],
            "height_in": int(parts[2]),
            "weight_lb": int(parts[3]),
            "pitch_number": int(parts[4]),
            "pitch_type": parts[5],
            "pitch_speed_mph": int(parts[6]) / 10.0,
        }
    except ValueError:
        return None


def parse_hitting_filename(filename):
    """Extract metadata from hitting C3D filename.

    Format: USERid_SESSIONid_HEIGHT_WEIGHT_SIDE_SWINGNUMBER_EXITVELOCITY.c3d
    """
    parts = Path(filename).stem.split("_")
    if len(parts) < 7:
        return None
    try:
        return {
            "user_id": parts[0],
            "session_id": parts[1],
            "height_in": int(parts[2]),
            "weight_lb": int(parts[3]),
            "side": parts[4],
            "swing_number": int(parts[5]),
            "exit_velocity_mph": int(parts[6]) / 10.0,
        }
    except ValueError:
        return None


def extract_peak_features(markers, rate, mode="pitching"):
    """Extract peak joint angle and angular velocity features from a C3D file."""
    n_frames = next(iter(markers.values())).shape[1]
    features = {}

    # Detect throwing/hitting arm by comparing elbow angular velocity
    elbow_R = compute_elbow_flexion(markers, "R")
    elbow_L = compute_elbow_flexion(markers, "L")
    vel_R = np.nanmax(np.abs(compute_angular_velocity(elbow_R, rate))) if elbow_R is not None else 0
    vel_L = np.nanmax(np.abs(compute_angular_velocity(elbow_L, rate))) if elbow_L is not None else 0
    side = "R" if vel_R >= vel_L else "L"

    # Elbow flexion (throwing arm)
    elbow = elbow_R if side == "R" else elbow_L
    if elbow is not None:
        features["peak_elbow_flexion"] = np.nanmax(elbow)
        features["min_elbow_flexion"] = np.nanmin(elbow)
        features["elbow_rom"] = np.nanmax(elbow) - np.nanmin(elbow)
        vel = compute_angular_velocity(elbow, rate)
        features["peak_elbow_velocity"] = np.nanmax(np.abs(vel))

    # Shoulder abduction
    shoulder = compute_shoulder_abduction(markers, side)
    if shoulder is not None:
        features["peak_shoulder_abduction"] = np.nanmax(shoulder)
        vel = compute_angular_velocity(shoulder, rate)
        features["peak_shoulder_velocity"] = np.nanmax(np.abs(vel))

    # Trunk rotation
    trunk = compute_trunk_rotation(markers)
    if trunk is not None:
        features["peak_trunk_rotation"] = np.nanmax(trunk)
        features["trunk_rotation_range"] = np.nanmax(trunk) - np.nanmin(trunk)
        vel = compute_angular_velocity(trunk, rate)
        features["peak_trunk_velocity"] = np.nanmax(np.abs(vel))

    # Knee flexion (lead leg)
    lead_side = "L" if side == "R" else "R"  # lead leg is opposite of throwing arm
    knee = compute_knee_flexion(markers, lead_side)
    if knee is not None:
        features["peak_knee_flexion"] = np.nanmax(knee)
        features["min_knee_flexion"] = np.nanmin(knee)

    # Lead leg block features
    llb = compute_lead_leg_block_features(markers, rate, side=lead_side, verbose=True)
    features.update(llb)

    # Smoothness, acceleration, kinematic sequence
    smooth = compute_smoothness_features(markers, rate, side=side)
    features.update(smooth)

    # Arm whip (しなり): elbow → wrist → finger speed amplification
    whip = compute_whip_features(markers, rate, side=side)
    features.update(whip)

    # Release point: finger deceleration, wrist snap, direction
    release = compute_release_features(markers, rate, side=side)
    features.update(release)

    return features


def process_multiple_files(mode="pitching"):
    """Process all available C3D files and extract features + metadata."""
    c3d_dir = RAW_DIR
    rows = []

    # Find all C3D files matching the mode
    pattern = f"{mode}_sample*.c3d" if mode == "pitching" else f"{mode}_sample*.c3d"
    c3d_files = sorted(c3d_dir.glob("*.c3d"))

    # Filter to mode-relevant files
    parse_fn = parse_pitching_filename if mode == "pitching" else parse_hitting_filename
    speed_key = "pitch_speed_mph" if mode == "pitching" else "exit_velocity_mph"

    for fpath in c3d_files:
        meta = parse_fn(fpath.name)
        if meta is None:
            # Try as sample file
            if mode in fpath.name:
                meta = {speed_key: None}
            else:
                continue

        try:
            markers, rate, n_frames = load_c3d(str(fpath))
            features = extract_peak_features(markers, rate, mode)
            row = {**meta, **features, "filename": fpath.name}
            rows.append(row)
            print(f"  Processed: {fpath.name}")
        except Exception as e:
            print(f"  Error processing {fpath.name}: {e}")

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def download_additional_samples(mode="pitching", n_samples=15):
    """Download additional C3D files from Driveline OBP for correlation analysis.

    Uses GITHUB_TOKEN env var for authenticated requests (5000 req/h)
    if available, otherwise falls back to unauthenticated (60 req/h).
    Supports pagination for >100 athletes.
    """
    import json
    import os
    import urllib.request

    token = os.environ.get("GITHUB_TOKEN", "")
    base_url = "https://api.github.com/repos/drivelineresearch/openbiomechanics/contents"
    data_path = f"baseball_{mode}/data/c3d"

    def _headers():
        h = {"User-Agent": "baseball-cv"}
        if token:
            h["Authorization"] = f"token {token}"
        return h

    # Fetch folder list with pagination
    print(f"  Fetching folder list from Driveline OBP ({mode})...")
    folders = []
    page = 1
    while True:
        api_url = f"{base_url}/{data_path}?per_page=100&page={page}"
        try:
            req = urllib.request.Request(api_url, headers=_headers())
            with urllib.request.urlopen(req, timeout=15) as resp:
                batch = json.loads(resp.read())
        except Exception as e:
            print(f"  Error fetching folder list (page {page}): {e}")
            break

        if not isinstance(batch, list) or len(batch) == 0:
            break
        folders.extend(batch)
        if len(batch) < 100:
            break
        # Stop paginating once we have enough folders
        if len(folders) >= n_samples:
            break
        page += 1

    print(f"  Found {len(folders)} athlete folders")

    downloaded = []
    count = 0

    for folder in folders:
        if count >= n_samples:
            break
        folder_name = folder["name"]
        folder_url = f"{base_url}/{data_path}/{folder_name}"

        try:
            req = urllib.request.Request(folder_url, headers=_headers())
            with urllib.request.urlopen(req, timeout=15) as resp:
                files = json.loads(resp.read())
        except Exception:
            continue

        if not isinstance(files, list):
            continue

        # Pick the first non-model C3D file
        for f in files:
            fname = f["name"]
            if fname.endswith(".c3d") and "model" not in fname:
                raw_url = f"https://github.com/drivelineresearch/openbiomechanics/raw/main/{data_path}/{folder_name}/{fname}"
                local_path = RAW_DIR / fname
                if local_path.exists():
                    downloaded.append(local_path)
                    count += 1
                    break

                print(f"  Downloading: {fname}")
                try:
                    urllib.request.urlretrieve(raw_url, str(local_path))
                    # Verify it's a valid C3D
                    ezc3d.c3d(str(local_path))
                    downloaded.append(local_path)
                    count += 1
                except Exception as e:
                    print(f"    Failed: {e}")
                    if local_path.exists():
                        local_path.unlink()
                break

    print(f"  Downloaded {len(downloaded)} C3D files for {mode}")
    return downloaded


def plot_correlation_matrix(df, mode, output_dir):
    """Plot correlation heatmap of skeleton features vs performance."""
    speed_key = "pitch_speed_mph" if mode == "pitching" else "exit_velocity_mph"
    feature_cols = [c for c in df.columns if c not in (
        "user_id", "session_id", "height_in", "weight_lb",
        "pitch_number", "pitch_type", "side", "swing_number",
        "filename", speed_key,
    )]

    if speed_key not in df.columns or df[speed_key].isna().all():
        print("  No speed data available for correlation matrix")
        return

    cols = [speed_key] + feature_cols
    full_corr = df[cols].dropna(axis=1, how="all").corr()

    # Keep only top 15 features most correlated with speed
    if speed_key in full_corr.columns:
        speed_corr = full_corr[speed_key].drop(speed_key, errors="ignore").abs().sort_values(ascending=False)
        top_features = speed_corr.head(15).index.tolist()
        keep_cols = [speed_key] + top_features
        corr_df = full_corr.loc[keep_cols, keep_cols]
    else:
        corr_df = full_corr

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_df, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_df.columns)))
    ax.set_yticks(range(len(corr_df.columns)))
    labels = [c.replace("_", " ") for c in corr_df.columns]
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=12)
    ax.set_yticklabels(labels, fontsize=12)

    # Add correlation values
    for i in range(len(corr_df)):
        for j in range(len(corr_df)):
            val = corr_df.iloc[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(val) > 0.5 else "black")

    plt.colorbar(im, ax=ax, label="Correlation", shrink=0.8)
    speed_label = "Pitch Speed" if mode == "pitching" else "Exit Velocity"
    ax.set_title(f"Top 15 Features × {speed_label}",
                 fontsize=18, fontweight="bold")
    plt.tight_layout()

    path = output_path("core", f"correlation_{mode}.png")
    fig.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Correlation matrix: {path}")

    # Save correlation CSV
    csv_path = output_path("core", f"correlation_{mode}.csv")
    corr_df.to_csv(str(csv_path))
    print(f"  Correlation CSV: {csv_path}")


def plot_scatter(df, mode, output_dir):
    """Plot scatter: key biomechanical features vs arm speed (elbow angular velocity).

    The strongest correlations are body mechanics → arm speed, not → pitch speed.
    """
    arm_speed_key = "peak_elbow_velocity"
    arm_label = "Peak Elbow Angular Velocity (deg/s)"

    if arm_speed_key not in df.columns or df[arm_speed_key].isna().all():
        print("  No elbow velocity data for scatter plots")
        return

    feature_pairs = [
        ("peak_knee_flexion", "Peak Knee Flexion (\u00b0)"),
        ("min_knee_flexion", "Min Knee Flexion (\u00b0)"),
        ("peak_shoulder_abduction", "Peak Shoulder Abduction (\u00b0)"),
        ("llb_stride_length_norm", "Stride Length / Height"),
        ("trunk_rotation_range", "Trunk Rotation Range (\u00b0)"),
    ]

    available = [(col, label) for col, label in feature_pairs if col in df.columns]
    if not available:
        print("  No feature columns available for scatter plots")
        return

    n_plots = len(available)
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    axes = np.array(axes).flatten()

    # Hide unused subplots
    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)

    for ax, (col, label) in zip(axes, available):
        valid = df[[arm_speed_key, col]].dropna()
        if len(valid) < 3:
            ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes, ha="center")
            ax.set_title(label)
            continue

        x = valid[col].values
        y = valid[arm_speed_key].values
        ax.scatter(x, y, alpha=0.7, edgecolors="black", linewidths=0.5, s=60,
                   color="#2980b9")

        # Trend line
        slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
        x_line = np.linspace(x.min(), x.max(), 50)
        ax.plot(x_line, slope * x_line + intercept, "r--", alpha=0.7, linewidth=2)

        ax.set_xlabel(label, fontsize=14)
        ax.set_ylabel(arm_label, fontsize=12)
        sig = "*" if p_val < 0.05 else ""
        ax.set_title(f"r={r_val:+.3f}{sig}  (n={len(valid)})", fontsize=14,
                     fontweight="bold")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Body Mechanics \u2192 Arm Speed (Driveline OBP)",
                 fontsize=18, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    path = output_path("core", f"scatter_{mode}.png")
    fig.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Scatter plots: {path}")


def plot_lead_leg_block_profile(df, mode, output_dir):
    """Hypothesis test: Lead Leg Block → Arm Speed.

    Left panel: what we expected (braking metrics → arm speed) — weak
    Right panel: what actually works (stride + timing → arm speed) — strong

    Tells the story: "we tested the hypothesis, found the real signal."
    """
    arm_key = "peak_elbow_velocity"
    arm_label = "Peak Elbow Angular Velocity (deg/s)"

    if arm_key not in df.columns or df[arm_key].isna().all():
        print("  No elbow velocity data for LLB profile")
        return

    # Left: braking hypothesis (weak correlations)
    # Right: what actually correlates (strong)
    panels = [
        # (x_col, x_label, color, panel_title)
        ("llb_knee_forward_vel_post", "Knee Forward Vel After Strike (mm/s)",
         "#e74c3c", "Hypothesis: Knee Braking"),
        ("llb_pelvis_decel", "Pelvis Deceleration (mm/s\u00b2)",
         "#e67e22", "Hypothesis: Pelvis Braking"),
        ("llb_stride_length_norm", "Stride Length / Height",
         "#2980b9", "Finding: Stride Length"),
        ("llb_time_fs_to_peak_trunk_vel", "Foot Strike \u2192 Peak Trunk Vel (s)",
         "#27ae60", "Finding: Trunk Rotation Timing"),
    ]

    available = [(xc, xl, c, t) for xc, xl, c, t in panels
                 if xc in df.columns
                 and df[[xc, arm_key]].dropna().shape[0] >= 5]
    if not available:
        print("  Not enough data for LLB profile")
        return

    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5.5))
    if n == 1:
        axes = [axes]

    for ax, (xc, xl, color, title) in zip(axes, available):
        valid = df[[xc, arm_key]].dropna()
        x, y = valid[xc].values, valid[arm_key].values

        ax.scatter(x, y, alpha=0.7, edgecolors="black", linewidths=0.5, s=70,
                   color=color)

        slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
        x_line = np.linspace(x.min(), x.max(), 50)
        ax.plot(x_line, slope * x_line + intercept, "--", color=color,
                alpha=0.8, linewidth=2)

        ax.set_xlabel(xl, fontsize=14, fontweight="bold")
        ax.set_ylabel(arm_label, fontsize=12)
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        ax.set_title(f"{title} (r={r_val:+.3f}{sig})",
                     fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Lead Leg Block \u2192 Arm Speed (Driveline OBP)",
                 fontsize=18, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    path = output_path("core", f"llb_profile_{mode}.png")
    fig.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  LLB profile: {path}")


def add_normalized_features(df):
    """Add height-normalized versions of position-based features.

    Taller pitchers have longer limbs → raw mm values are biased.
    Normalizing by height removes body-size confound.
    """
    if "height_in" not in df.columns:
        return df

    df = df.copy()
    height_m = df["height_in"] * 0.0254  # inches to meters (C3D unit)

    # Position features (m) → normalize by height
    pos_cols = [c for c in df.columns if c.startswith("llb_") and any(
        x in c for x in ["offset", "disp", "lean", "stride"]
    )]
    for col in pos_cols:
        df[f"{col}_norm"] = df[col] / height_m

    # Velocity features (m/s) → normalize by height
    vel_cols = [c for c in df.columns if c.startswith("llb_") and any(
        x in c for x in ["_vel_", "_decel", "pelvis_vel", "pelvis_decel"]
    )]
    for col in vel_cols:
        df[f"{col}_norm"] = df[col] / height_m

    # BMI
    if "weight_lb" in df.columns:
        height_m = df["height_in"] * 0.0254
        weight_kg = df["weight_lb"] * 0.4536
        df["bmi"] = weight_kg / (height_m ** 2)

    return df


def partial_corr(df, x, y, z):
    """Compute partial correlation of x and y controlling for z.

    Returns (r_partial, n) or (None, 0) if insufficient data.
    """
    valid = df[[x, y, z]].dropna()
    if len(valid) < 6:
        return None, 0

    r_xy, _ = stats.pearsonr(valid[x], valid[y])
    r_xz, _ = stats.pearsonr(valid[x], valid[z])
    r_yz, _ = stats.pearsonr(valid[y], valid[z])

    denom = np.sqrt((1 - r_xz**2) * (1 - r_yz**2))
    if denom < 1e-10:
        return None, 0

    r_partial = (r_xy - r_xz * r_yz) / denom
    return r_partial, len(valid)


def print_correlation_summary(df, mode):
    """Print a ranked summary of correlations for quick review.

    Shows correlations of ALL features against:
    - Pitch speed / exit velocity
    - Arm speed metrics (peak elbow/shoulder angular velocity)
    Also shows partial correlations controlling for height.
    """
    speed_key = "pitch_speed_mph" if mode == "pitching" else "exit_velocity_mph"
    target_cols = [speed_key, "peak_elbow_velocity", "peak_shoulder_velocity"]

    # Identify feature columns (everything except metadata)
    skip = {
        "user_id", "session_id",
        "pitch_number", "pitch_type", "side", "swing_number",
        "filename", "llb_foot_strike_frame", "llb_foot_strike_time_s",
    }
    feature_cols = [c for c in df.columns if c not in skip and c not in target_cols]

    # Body size summary
    print(f"\n  {'='*55}")
    print(f"  Body Size Summary")
    print(f"  {'='*55}")
    for col in ["height_in", "weight_lb", "bmi"]:
        if col in df.columns:
            valid = df[col].dropna()
            if len(valid) > 0:
                print(f"  {col}: mean={valid.mean():.1f}, "
                      f"std={valid.std():.1f}, "
                      f"range={valid.min():.1f}-{valid.max():.1f}")

    for target in target_cols:
        if target not in df.columns or df[target].isna().all():
            continue

        print(f"\n  {'='*55}")
        print(f"  Correlations with: {target}")
        print(f"  {'='*55}")

        results = []
        for feat in feature_cols:
            valid = df[[target, feat]].dropna()
            if len(valid) < 5:
                continue
            r, p = stats.pearsonr(valid[feat], valid[target])

            # Partial correlation controlling for height (skip if feat IS height)
            r_partial = None
            if "height_in" in df.columns and feat != "height_in":
                r_partial, _ = partial_corr(df, feat, target, "height_in")

            results.append((feat, r, p, len(valid), r_partial))

        # Sort by absolute correlation (strongest first)
        results.sort(key=lambda x: abs(x[1]), reverse=True)

        print(f"  {'Feature':<40} {'r':>7} {'p':>8} {'n':>4}  {'r|h':>6}")
        print(f"  {'-'*40} {'-'*7} {'-'*8} {'-'*4}  {'-'*6}")
        for feat, r, p, n, r_p in results:
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            r_p_str = f"{r_p:+.3f}" if r_p is not None else "  n/a"
            print(f"  {feat:<40} {r:+.3f} {p:8.4f} {n:4d}  {r_p_str} {sig}")


def main():
    parser = argparse.ArgumentParser(description="Skeleton features × Statcast correlation")
    parser.add_argument("--mode", choices=["pitching", "hitting", "both"], default="pitching")
    parser.add_argument("--download", type=int, default=60,
                        help="Number of additional C3D files to download for correlation")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    modes = ["pitching", "hitting"] if args.mode == "both" else [args.mode]

    for mode in modes:
        print(f"\n{'='*60}")
        print(f"  Correlation Analysis: {mode.upper()}")
        print(f"{'='*60}")

        # Download additional samples
        if args.download > 0:
            download_additional_samples(mode, args.download)

        # Process all C3D files
        df = process_multiple_files(mode)

        if df.empty:
            print(f"  No data available for {mode}")
            continue

        speed_key = "pitch_speed_mph" if mode == "pitching" else "exit_velocity_mph"
        print(f"\n  Samples: {len(df)}")
        if speed_key in df.columns:
            valid_speed = df[speed_key].dropna()
            if len(valid_speed) > 0:
                print(f"  Speed range: {valid_speed.min():.1f} - {valid_speed.max():.1f} mph")

        # Add height-normalized features + BMI
        df = add_normalized_features(df)

        # Save features
        csv_path = output_path("core", f"features_{mode}.csv")
        df.to_csv(str(csv_path), index=False)
        print(f"  Features CSV: {csv_path}")

        # Correlation summary (print to stdout for workflow review)
        print_correlation_summary(df, mode)

        # Correlation analysis
        plot_correlation_matrix(df, mode, OUTPUT_DIR)
        plot_scatter(df, mode, OUTPUT_DIR)
        plot_lead_leg_block_profile(df, mode, OUTPUT_DIR)

    print("\nDone!")


if __name__ == "__main__":
    main()
