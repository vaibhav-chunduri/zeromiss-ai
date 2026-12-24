"""
Geometry and shot segmentation. Mirrors the logic in index.html exactly, so the
browser tool and the offline pipeline produce comparable numbers.

STATUS: tested. 29 tests pass on Python 3.9.6 / mediapipe 1.5.0. See README.
(/usr/bin/python3 was an Xcode stub), so none of this has ever executed. The
geometry and segmentation rules it implements were unit-tested in JavaScript
against known-answer cases and a synthetic shot -- see tests/test_formlib.py
for the same cases ported to Python. Run those first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

# BlazePose / MediaPipe Pose landmark indices
NOSE = 0
SHOULDER = {"left": 11, "right": 12}
ELBOW = {"left": 13, "right": 14}
WRIST = {"left": 15, "right": 16}
HIP = {"left": 23, "right": 24}
KNEE = {"left": 25, "right": 26}
ANKLE = {"left": 27, "right": 28}

BUFFER_SECONDS = 3.0
REFRACTORY_S = 1.2
MIN_VISIBILITY = 0.5


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def angle_at(bx, by, ax, ay, cx, cy):
    """Included angle at vertex B, degrees. 180 = limb straight."""
    v1x, v1y = ax - bx, ay - by
    v2x, v2y = cx - bx, cy - by
    m1 = math.hypot(v1x, v1y)
    m2 = math.hypot(v2x, v2y)
    if m1 == 0 or m2 == 0:
        return float("nan")
    c = (v1x * v2x + v1y * v2y) / (m1 * m2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def forearm_elevation(ex, ey, wx, wy):
    """Elevation of the elbow->wrist vector above horizontal. y grows downward.

    Mirrored in x deliberately (abs on dx) so left- and right-handed shooters
    yield the same sign.
    """
    return math.degrees(math.atan2(-(wy - ey), abs(wx - ex)))


@dataclass
class Frame:
    t: float
    ok: bool
    elbow: float
    knee: float
    hip: float
    forearm: float
    wrist_above_shoulder: float
    wrist_above_nose: float
    scale: float


def frame_from_landmarks(landmarks, t, width, height, hand="right"):
    """landmarks: sequence of objects with .x, .y (normalised) and .visibility.

    MediaPipe normalises x by width and y by height, so both must be scaled to
    pixels before any trigonometry or the angles are skewed by aspect ratio.
    """
    s = hand

    def px(i):
        lm = landmarks[i]
        # The MediaPipe Tasks API frequently leaves visibility unpopulated (None
        # or 0.0), unlike the legacy Solutions API. Treating that as "invisible"
        # would mark every frame unusable and silently detect zero shots, so an
        # absent or non-positive value is read as "unknown, assume visible".
        # Only a genuine positive score below MIN_VISIBILITY rejects a joint.
        vis = getattr(lm, "visibility", None)
        if vis is None or vis <= 0:
            vis = 1.0
        return (lm.x * width, lm.y * height, vis)

    nose_x, nose_y, nose_v = px(NOSE)
    sh_x, sh_y, sh_v = px(SHOULDER[s])
    el_x, el_y, el_v = px(ELBOW[s])
    wr_x, wr_y, wr_v = px(WRIST[s])
    hp_x, hp_y, hp_v = px(HIP[s])
    kn_x, kn_y, kn_v = px(KNEE[s])
    an_x, an_y, an_v = px(ANKLE[s])

    scale = math.hypot(sh_x - hp_x, sh_y - hp_y) or 1.0
    ok = min(sh_v, el_v, wr_v, hp_v, kn_v) > MIN_VISIBILITY

    return Frame(
        t=t,
        ok=ok,
        elbow=angle_at(el_x, el_y, sh_x, sh_y, wr_x, wr_y),
        knee=angle_at(kn_x, kn_y, hp_x, hp_y, an_x, an_y),
        hip=angle_at(hp_x, hp_y, sh_x, sh_y, kn_x, kn_y),
        forearm=forearm_elevation(el_x, el_y, wr_x, wr_y),
        wrist_above_shoulder=(sh_y - wr_y) / scale,
        wrist_above_nose=(nose_y - wr_y) / scale,
        scale=scale,
    )


# --------------------------------------------------------------------------
# shot segmentation
# --------------------------------------------------------------------------

@dataclass
class Shot:
    t_release: float
    elbow_set_point: float
    elbow_release: float
    knee_load: float
    load_to_release: float
    forearm_release: float
    release_height: float
    outcome: str | None = None  # label by hand; a single camera cannot see the ball


def find_releases(frames: list[Frame]) -> list[int]:
    """Indices where the shooting hand reaches the apex of its path.

    Criterion: wrist above the nose, elbow near extension, and vertical wrist
    velocity has just transitioned from rising to flat/falling.
    """
    out: list[int] = []
    last_t = -1e9
    for i in range(2, len(frames) - 2):
        f = frames[i]
        if not f.ok or f.t - last_t < REFRACTORY_S:
            continue
        if not (f.wrist_above_nose > 0.05 and f.elbow > 150):
            continue
        prev, nxt = frames[i - 2], frames[i + 2]
        if not (prev.ok and nxt.ok):
            continue
        v_before = (f.wrist_above_nose - prev.wrist_above_nose) / max(1e-3, f.t - prev.t)
        v_after = (nxt.wrist_above_nose - f.wrist_above_nose) / max(1e-3, nxt.t - f.t)
        if v_before > 0.25 and v_after <= 0.05:
            out.append(i)
            last_t = f.t
    return out


def analyze_shot(frames: list[Frame], release_idx: int) -> Shot:
    rel = frames[release_idx]

    # deepest knee flexion within the preceding 2.5 s
    load_idx, min_knee = release_idx, float("inf")
    for i in range(release_idx, -1, -1):
        f = frames[i]
        if not f.ok:
            continue
        if rel.t - f.t > 2.5:
            break
        if f.knee < min_knee:
            min_knee, load_idx = f.knee, i

    # set point = most-folded elbow between load and release
    set_idx, min_elbow = -1, float("inf")
    for i in range(load_idx, release_idx + 1):
        f = frames[i]
        if f.ok and f.elbow < min_elbow:
            min_elbow, set_idx = f.elbow, i

    return Shot(
        t_release=rel.t,
        elbow_set_point=frames[set_idx].elbow if set_idx >= 0 else float("nan"),
        elbow_release=rel.elbow,
        knee_load=min_knee if min_knee != float("inf") else float("nan"),
        load_to_release=rel.t - frames[load_idx].t,
        forearm_release=rel.forearm,
        release_height=rel.wrist_above_nose,
    )


def segment(frames: list[Frame]) -> list[Shot]:
    return [analyze_shot(frames, i) for i in find_releases(frames)]


# --------------------------------------------------------------------------
# reference comparison
# --------------------------------------------------------------------------

FEATURES = [
    "elbow_set_point",
    "elbow_release",
    "knee_load",
    "load_to_release",
    "forearm_release",
]


def load_profile(path="reference/curry_profile.json"):
    import json
    with open(path) as fh:
        return json.load(fh)


def deviations(shot: Shot, profile: dict) -> dict:
    """Signed deviation from each reference target, plus a tolerance band status."""
    key_map = {
        "elbow_set_point": "elbow_included_angle_at_set_point_deg",
        "elbow_release": "elbow_included_angle_at_release_deg",
        "knee_load": "knee_included_angle_at_deepest_load_deg",
        "load_to_release": "release_time_s",
        "forearm_release": "forearm_angle_at_release_deg",
    }
    out = {}
    d = asdict(shot)
    for feat, pkey in key_map.items():
        ref = profile["targets"].get(pkey)
        val = d.get(feat)
        if ref is None or val is None or not math.isfinite(val):
            out[feat] = {"measured": val, "deviation": None, "status": "na"}
            continue
        dev = val - ref["value"]
        tol = ref["tolerance"]
        status = "good" if abs(dev) <= tol else ("warn" if abs(dev) <= 2 * tol else "bad")
        out[feat] = {
            "measured": val,
            "reference": ref["value"],
            "deviation": dev,
            "status": status,
            "confidence": ref["confidence"],
            "is_proxy": ref["is_proxy"],
        }
    return out
