"""One row per trial for speed_model.py: OBP's measured values plus seven values computed here.

All 100 pitchers (411 pitches) and 98 hitters (677 swings) of the OpenBiomechanics Project.
Taken as published by OBP: speeds, body size, joint angles and velocities, stride length and
ground reaction forces of pitchers, impact position. Computed here from OBP's full signals:
  pitching  arm_speed       peak speed of the throwing wrist joint centre, 150 ms before -> 20 ms after release (m/s)
            lead_grf_late   mean lead-leg force in the 80 ms before release (x body weight), without the landing impact
            lead_grf_push   peak lead-leg force from 50 ms after foot plant to release (x body weight)
            plate_lag       force-plate landing time minus the time the lead ankle stops (s); if its session median
                            is beyond 0.15 s, the two force values above are empty
            stride_check    distance between the ankles at foot plant / height (only to check the hitting stride)
  hitting   stride          distance between the ankles at foot plant / height
            lead_grf        peak lead-leg ground reaction force in the 300 ms before contact (x body weight)

Foot plant = OBP's fp_100_time. Where OBP has none, or it is not before release / contact, the stride is left empty
(the windows of the other values do not use it).
Not recorded (left empty): incoming pitch speed 0 and the impact position of those swings; an ankle distance under
30 % of height or a lead-leg peak under 0.5 body weights (force plate missed).
impact_x is mirrored for right-handed hitters, so + always means towards the hitter.

Usage:
    python body_efficiency/build_speed_features.py --cache <folder for the zips, ~155 MB>

Output: data/output/body_efficiency/speed_features_{pitching,hitting}.csv
Data: The OpenBiomechanics Project (Driveline Baseball), CC BY-NC-SA 4.0.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))  # shared paths
from paths import output_path  # noqa: E402

OBP_COMMIT = "331af0d"
RAW = f"https://raw.githubusercontent.com/drivelineresearch/openbiomechanics/{OBP_COMMIT}/baseball_{{}}/data/{{}}"
RELEASE = "https://github.com/drivelineresearch/openbiomechanics/releases/download/dataset-v1/{}.zip"
SHA256 = {  # OBP's scripts/release_checksums.sha256
    "pitching_landmarks": "efcc078d5d8e77ed1fbf0b9f6a78f750c57a624165f71f30e34142b74db7ec22",
    "pitching_force_plate": "f36a1722e23101be2387acc8f91ec38d2ee5d640388f688af7fd8fa52eef29ed",
    "hitting_landmarks": "9cc2bdc94f5f5a6c5d540f4abe459caae2c5164cd53f6a6fd23f4b2b7283bcb3",
    "hitting_force_plate": "b252e3c91cd6e668fd078af898a1a086bc95bd05352ed42debefaa226276aac1",
}
G = 9.80665
LB, INCH = 0.45359237, 0.0254


def release_csv(name, cache, columns):
    path = cache / f"{name}.zip"
    if not path.exists():
        print(f"downloading {name}.zip")
        urllib.request.urlretrieve(RELEASE.format(name), path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise ValueError(f"{path}: checksum differs from OBP's")
    return pd.read_csv(path, usecols=columns)


def peak_speed(time, xyz, start, end):
    """Largest speed (central differences) of a point between two times."""
    speed = np.linalg.norm(np.gradient(xyz, time, axis=0), axis=1)
    inside = (time >= start) & (time <= end)
    return speed[inside].max()


def ankle_distance(time, a, b, when, before):
    """Horizontal distance between the ankles at the frame nearest to `when` (NaN unless when < before)."""
    if not when < before:
        return np.nan
    i = np.argmin(np.abs(time - when))
    return np.linalg.norm(a[i, :2] - b[i, :2])


def landing_time(time, ankle, end):
    """When the lead ankle stops moving (below 1 m/s after its fastest moment) in the 0.6 s before `end`."""
    speed = np.linalg.norm(np.gradient(ankle, time, axis=0), axis=1)
    i = np.flatnonzero((time >= end - 0.6) & (time <= end))
    i = i[np.argmax(speed[i]):]
    slow = i[speed[i] < 1]
    return time[slow[0]] if len(slow) else np.nan


def at_least(x, low):
    """Values below `low` are recording failures: empty."""
    return x.where(x >= low)


def xyz(name):
    return [f"{name}_{c}" for c in "xyz"]


def pitching(cache):
    poi = pd.read_csv(RAW.format("pitching", "poi/poi_metrics.csv")).drop(columns="pitch_speed_mph")
    d = pd.read_csv(RAW.format("pitching", "metadata.csv")).merge(
        poi, on=["session_pitch", "session"], validate="1:1")
    lm = release_csv("pitching_landmarks", cache, ["session_pitch", "time", "fp_100_time", "BR_time"]
                     + xyz("wrist_jc") + xyz("lead_ankle_jc") + xyz("rear_ankle_jc"))
    rows = []
    for trial, g in lm.groupby("session_pitch", sort=False):
        t, fp, br = g.time.values, g.fp_100_time.iloc[0], g.BR_time.iloc[0]
        rows.append((trial, peak_speed(t, g[xyz("wrist_jc")].values, br - 0.15, br + 0.02),
                     ankle_distance(t, g[xyz("lead_ankle_jc")].values, g[xyz("rear_ankle_jc")].values, fp, br),
                     fp - landing_time(t, g[xyz("lead_ankle_jc")].values, br)))
    d = d.merge(pd.DataFrame(rows, columns=["session_pitch", "arm_speed", "ankles_m", "plate_lag"]),
                on="session_pitch", how="left", validate="1:1")
    fo = release_csv("pitching_force_plate", cache, ["session_pitch", "time", "fp_100_time", "BR_time"]
                     + xyz("lead_force"))
    fo["n"] = np.sqrt((fo[xyz("lead_force")] ** 2).sum(axis=1))
    fo = fo[fo.time <= fo.BR_time]
    late = fo[fo.time >= fo.BR_time - 0.08].groupby("session_pitch").n.mean().rename("late_n")
    push = fo[fo.time >= fo.fp_100_time + 0.05].groupby("session_pitch").n.max().rename("push_n")
    for x in (late, push):
        d = d.merge(x, left_on="session_pitch", right_index=True, how="left")
    # force plate and markers disagree about the landing in the whole session (two pitchers): the force at a
    # given time cannot be used there (the peak over the trial still can)
    off = d.plate_lag.abs().groupby(d.session).transform("median")
    d.loc[~(off <= 0.15), ["late_n", "push_n"]] = np.nan
    return pd.DataFrame({
        "user": d.user, "trial": d.session_pitch, "level": d.playing_level, "age": d.age_yrs,
        "side": d.p_throws, "height": d.session_height_m, "mass": d.session_mass_kg,
        "ball_speed": d.pitch_speed_mph, "arm_speed": d.arm_speed,
        "stride": d.stride_length, "stride_check": at_least(d.ankles_m / d.session_height_m, 0.3),
        "cog_speed": d.max_cog_velo_x, "lead_grf": at_least(d.lead_grf_mag_max / (d.session_mass_kg * G), 0.5),
        "lead_grf_late": at_least(d.late_n / (d.session_mass_kg * G), 0.5),
        "lead_grf_push": at_least(d.push_n / (d.session_mass_kg * G), 0.5), "plate_lag": d.plate_lag,
        "knee_extension": d.lead_knee_extension_from_fp_to_br,
        "pelvis_velo": d.max_pelvis_rotational_velo, "torso_velo": d.max_torso_rotational_velo,
        "separation": d.max_rotation_hip_shoulder_separation, "layback": d.max_shoulder_external_rotation,
    })


def hitting(cache):
    poi = pd.read_csv(RAW.format("hitting", "poi/poi_metrics.csv"))
    meta = pd.read_csv(RAW.format("hitting", "metadata.csv"))
    meta = meta[["session_swing", "user", "session_mass_lbs", "session_height_in", "athlete_age",
                 "highest_playing_level", "hitter_side"]]
    trax = pd.read_csv(RAW.format("hitting", "poi/hittrax.csv"))
    trax = trax[["session_swing", "pitch", "poi_x", "poi_y", "poi_z"]]
    d = meta.merge(poi, on="session_swing", validate="1:1").merge(
        trax, on="session_swing", how="left", validate="1:1")
    lm = release_csv("hitting_landmarks", cache, ["session_swing", "time", "fp_100_time", "contact_time"]
                     + xyz("lajc") + xyz("rajc"))
    rows = [(trial, ankle_distance(g.time.values, g[xyz("lajc")].values, g[xyz("rajc")].values,
                                   g.fp_100_time.iloc[0], g.contact_time.iloc[0]))
            for trial, g in lm.groupby("session_swing", sort=False)]
    d = d.merge(pd.DataFrame(rows, columns=["session_swing", "ankles_m"]), on="session_swing", how="left")
    fo = release_csv("hitting_force_plate", cache, ["session_swing", "time", "contact_time"]
                     + xyz("lead_force"))
    fo = fo[(fo.time >= fo.contact_time - 0.3) & (fo.time <= fo.contact_time)]
    peak = np.sqrt((fo[xyz("lead_force")] ** 2).sum(axis=1)).groupby(fo.session_swing).max()
    d = d.merge(peak.rename("grf_n"), left_on="session_swing", right_index=True, how="left")
    d.loc[d.pitch == 0, ["pitch", "poi_x", "poi_y", "poi_z"]] = np.nan
    d.loc[(d[["poi_x", "poi_y", "poi_z"]] == 0).all(axis=1), ["poi_x", "poi_y", "poi_z"]] = np.nan  # not recorded
    height, mass = d.session_height_in * INCH, d.session_mass_lbs * LB
    return pd.DataFrame({
        "user": d.user, "trial": d.session_swing, "level": d.highest_playing_level, "age": d.athlete_age,
        "side": d.hitter_side, "height": height, "mass": mass,
        "ball_speed": d.exit_velo_mph_x, "bat_speed": d.bat_speed_mph_contact_x,
        "hand_speed": d.hand_speed_blast_bat_mph_max_x, "pitch_in": d.pitch,
        "stride": at_least(d.ankles_m / height, 0.3), "cog_speed": d.max_cog_velo_x, "lead_grf": at_least(d.grf_n / (mass * G), 0.5),
        "pelvis_velo": d.pelvis_angular_velocity_seq_max_x, "torso_velo": d.torso_angular_velocity_seq_max_x,
        "separation": -d.torso_pelvis_launchpos_x,
        "attack_angle": d.attack_angle_contact_x, "impact_x": d.poi_x.where(d.hitter_side == "L", -d.poi_x), "impact_y": d.poi_y, "impact_z": d.poi_z,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, required=True)
    cache = parser.parse_args().cache
    cache.mkdir(parents=True, exist_ok=True)
    for mode, build in (("pitching", pitching), ("hitting", hitting)):
        df = build(cache)
        path = output_path("body_efficiency", f"speed_features_{mode}.csv")
        df.round(4).to_csv(path, index=False)
        print(f"{path}: {len(df)} trials, {df.user.nunique()} people")
