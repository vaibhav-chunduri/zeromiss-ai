"""
Geometry and shot segmentation. Mirrors index.html exactly, so the browser tool
and the offline pipeline produce directly comparable numbers.

Measures the six variables that Cabarkapa et al. (2022) measured with the same
method -- a single side-on camera. Three of them (elbow height, release angle,
hip angle) significantly separated made shots from missed ones across 580
attempts; the rest did not. See reference/shooting_reference.json.

Angle convention: included angle, 180 = limb straight. NOTE that neither source
paper states its convention explicitly; see the WARNING in the reference file.

STATUS: tested. Run `python -m pytest tests/ -v`.
Not yet validated on footage of a real person shooting.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict

# MediaPipe / BlazePose landmark indices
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

# The nose tip sits at roughly 93% of standing height. Used to recover stature
# in pixels, which both height ratios divide by. Carries a few percent of error.
NOSE_FRACTION_OF_STATURE = 0.93

SHOT_TYPES = ("free_throw", "two_point", "three_point")

# Variables that significantly differed between made and missed shots.
TIER1 = ("elbow_height", "release_angle", "hip_angle")
METRICS = ("elbow_height", "release_angle", "hip_angle",
           "knee_angle", "elbow_angle", "release_height")


# --------------------------------------------------------------------------
# geometry  (unchanged, known-answer tested)
# --------------------------------------------------------------------------

def angle_at(bx, by, ax, ay, cx, cy):
    """Included angle at vertex B, degrees. 180 = limb straight."""
    v1x, v1y = ax - bx, ay - by
    v2x, v2y = cx - bx, cy - by
    m1, m2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    if m1 == 0 or m2 == 0:
        return float("nan")
    c = (v1x * v2x + v1y * v2y) / (m1 * m2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def elevation(px_, py_, qx, qy):
    """Elevation of vector P->Q above horizontal. y grows downward.

    Mirrored in x (abs on dx) so a left-handed shooter reads the same sign as a
    right-handed one.
    """
    return math.degrees(math.atan2(-(qy - py_), abs(qx - px_)))


@dataclass
class Frame:
    t: float
    ok: bool
    knee_angle: float
    hip_angle: float
    elbow_angle: float
    shoulder: float
    release_angle: float
    wrist_over_nose: float
    elbow_y: float
    wrist_y: float
    nose_y: float
    ground_raw: float          # lowest foot in THIS frame; only the floor while standing
    stature_raw: float         # only valid when stood upright
    feet_in_frame: bool
    nose_in_frame: bool
    legs_in_frame: bool


@dataclass
class StandingReference:
    """The floor and the shooter's standing height, in pixels.

    Neither may be read from the frame being measured. At the deepest point of
    the dip the head is low, so a height taken there is too small and inflates
    every ratio computed from it. At release the shooter is airborne, so their
    feet are not on the floor. Both are sampled only from upright frames.
    """
    ground: float
    stature: float
    t: float


def standing_reference(frames, upright_knee_deg=170.0):
    """Floor and standing height, taken from the frame where the shooter stands
    TALLEST among qualifying frames.

    Taking the maximum is what makes this robust. During the dip the head drops
    much further than the feet, so apparent height shrinks; the largest
    apparent height is therefore the genuinely upright one. That frame also has
    the feet on the floor, unlike an airborne one. Taking merely the latest
    qualifying frame would accept the start of a dip, where the knee is still
    nearly straight but the head has already begun to drop.

    Returns None when nothing qualifies, rather than guessing.
    """
    best = None
    for f in frames:
        if not (f.feet_in_frame and f.nose_in_frame):
            continue
        if not math.isfinite(f.stature_raw) or f.stature_raw <= 60:
            continue
        if math.isfinite(f.knee_angle) and f.knee_angle < upright_knee_deg:
            continue
        if f.wrist_over_nose > -0.4:           # arms raised: mid-shot
            continue
        if best is None or f.stature_raw > best.stature:
            best = StandingReference(ground=f.ground_raw, stature=f.stature_raw, t=f.t)
    return best


def frame_from_landmarks(landmarks, t, width, height, hand="right"):
    """landmarks: sequence with .x, .y (normalised 0-1) and optionally .visibility.

    MediaPipe normalises x by width and y by height, so both are converted to
    pixels before any trigonometry; otherwise aspect ratio skews every angle.
    """
    s = hand

    def in_frame(lm):
        # MediaPipe extrapolates landmarks outside the picture. Those are
        # guesses, so anything past the edge counts as not observed.
        return -0.02 <= lm.x <= 1.02 and -0.02 <= lm.y <= 1.02

    def px(i):
        lm = landmarks[i]
        # The Tasks API frequently leaves visibility unset (None or 0.0), unlike
        # the legacy Solutions API. Reading that as "invisible" would discard
        # every frame and silently detect zero shots, so absent or non-positive
        # means "unknown, assume visible". A real low score still rejects.
        vis = getattr(lm, "visibility", None)
        if vis is None or vis <= 0:
            vis = 1.0
        return (lm.x * width, lm.y * height, vis)

    nose_x, nose_y, _ = px(NOSE)
    feet_seen = in_frame(landmarks[ANKLE["left"]]) or in_frame(landmarks[ANKLE["right"]])
    nose_seen = in_frame(landmarks[NOSE])
    arm_seen = all(in_frame(landmarks[i]) for i in (SHOULDER[s], ELBOW[s], WRIST[s]))
    legs_seen = all(in_frame(landmarks[i]) for i in (HIP[s], KNEE[s], ANKLE[s]))
    hips_seen = all(in_frame(landmarks[i]) for i in (SHOULDER[s], HIP[s], KNEE[s]))
    sh_x, sh_y, sh_v = px(SHOULDER[s])
    el_x, el_y, el_v = px(ELBOW[s])
    wr_x, wr_y, wr_v = px(WRIST[s])
    hp_x, hp_y, hp_v = px(HIP[s])
    kn_x, kn_y, kn_v = px(KNEE[s])
    an_x, an_y, _ = px(ANKLE[s])
    _, anl_y, _ = px(ANKLE["left"])
    _, anr_y, _ = px(ANKLE["right"])

    ground = max(anl_y, anr_y)                       # lowest foot = the floor
    stature = max(1.0, (ground - nose_y) / NOSE_FRACTION_OF_STATURE)
    torso = math.hypot(sh_x - hp_x, sh_y - hp_y) or 1.0

    nan = float("nan")
    return Frame(
        t=t,
        ok=min(sh_v, el_v, wr_v) > MIN_VISIBILITY and arm_seen,
        knee_angle=angle_at(kn_x, kn_y, hp_x, hp_y, an_x, an_y) if legs_seen else nan,
        hip_angle=angle_at(hp_x, hp_y, sh_x, sh_y, kn_x, kn_y) if hips_seen else nan,
        elbow_angle=angle_at(el_x, el_y, sh_x, sh_y, wr_x, wr_y) if arm_seen else nan,
        shoulder=angle_at(sh_x, sh_y, el_x, el_y, hp_x, hp_y) if hips_seen else nan,
        # The papers define release angle on the fully extended limb, so this
        # uses shoulder->wrist rather than the forearm alone.
        release_angle=elevation(sh_x, sh_y, wr_x, wr_y) if arm_seen else nan,
        wrist_over_nose=(nose_y - wr_y) / torso,
        elbow_y=el_y,
        wrist_y=wr_y,
        nose_y=nose_y,
        ground_raw=ground,
        stature_raw=stature,
        feet_in_frame=feet_seen,
        nose_in_frame=nose_seen,
        legs_in_frame=legs_seen,
    )


# --------------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------------

@dataclass
class Shot:
    t_release: float
    shot_type: str
    hand: str
    elbow_height: float
    release_angle: float
    hip_angle: float
    knee_angle: float
    elbow_angle: float
    release_height: float
    shoulder: float
    load_to_release: float
    outcome: str = None   # label by hand: make / short / long / left / right


def find_releases(frames):
    """Indices where the shooting hand reaches the apex of its path."""
    out, last_t = [], -1e9
    for i in range(2, len(frames) - 2):
        f = frames[i]
        if not f.ok or f.t - last_t < REFRACTORY_S:
            continue
        if not (f.wrist_over_nose > 0.05 and f.elbow_angle > 150):
            continue
        prev, nxt = frames[i - 2], frames[i + 2]
        if not (prev.ok and nxt.ok):
            continue
        v_before = (f.wrist_over_nose - prev.wrist_over_nose) / max(1e-3, f.t - prev.t)
        v_after = (nxt.wrist_over_nose - f.wrist_over_nose) / max(1e-3, nxt.t - f.t)
        if v_before > 0.25 and v_after <= 0.05:
            out.append(i)
            last_t = f.t
    return out


def analyze_shot(frames, release_idx, shot_type="free_throw", hand="right", ref=None):
    """Preparatory frame = deepest knee flexion, matching the papers' definition
    of 'the initial concentric motion while the shooter was still on the ground'."""
    rel = frames[release_idx]

    prep_idx, min_knee = release_idx, float("inf")
    for i in range(release_idx, -1, -1):
        f = frames[i]
        if not f.ok:
            continue
        if rel.t - f.t > 2.5:
            break
        if f.knee_angle < min_knee:
            min_knee, prep_idx = f.knee_angle, i
    prep = frames[prep_idx]

    # Heights come from the standing reference, never from these frames: the
    # preparatory frame is the bottom of the dip (head low -> stature too small
    # -> ratios inflated) and at release the shooter is off the ground.
    if ref is None:
        ref = standing_reference(frames[:release_idx + 1])
    nan = float("nan")
    ground = ref.ground if ref else nan
    stature = ref.stature if ref else nan

    return Shot(
        t_release=rel.t,
        shot_type=shot_type,
        hand=hand,
        elbow_height=(ground - prep.elbow_y) / stature if ref else nan,
        release_angle=rel.release_angle,
        hip_angle=prep.hip_angle,
        knee_angle=prep.knee_angle,
        elbow_angle=prep.elbow_angle,
        release_height=(ground - rel.wrist_y) / stature if ref else nan,
        shoulder=prep.shoulder,
        load_to_release=rel.t - prep.t,
    )


def segment(frames, shot_type="free_throw", hand="right"):
    ref = standing_reference(frames)
    return [analyze_shot(frames, i, shot_type, hand, ref) for i in find_releases(frames)]


# --------------------------------------------------------------------------
# scoring against the published reference
# --------------------------------------------------------------------------

def load_profile(path="reference/shooting_reference.json"):
    with open(path) as fh:
        return json.load(fh)


def _targets(profile, shot_type):
    """Flatten tier 1 and tier 2 into {metric: {target, sd, tier1}}."""
    out = {}
    for tier, flag in (("tier1_outcome_validated", True),
                       ("tier2_descriptive_only", False)):
        for key, spec in profile.get(tier, {}).items():
            if not isinstance(spec, dict) or "by_shot" not in spec:
                continue
            band = spec["by_shot"].get(shot_type)
            if not band:
                continue
            name = key.replace("_ratio", "")
            out[name] = {"target": band["target"], "sd": band["sd"],
                         "tier1": flag, "label": spec.get("label", name)}
    return out


def deviations(shot, profile, shot_type=None):
    """Signed deviation in standard deviations, with a status band.

    good  <= 1 SD    warn  1-2 SD    bad  > 2 SD
    Using the published SD means 'good' has a defined meaning: inside the range
    where roughly two thirds of measured players sit.
    """
    shot_type = shot_type or getattr(shot, "shot_type", "free_throw")
    targets = _targets(profile, shot_type)
    d = asdict(shot) if hasattr(shot, "__dataclass_fields__") else dict(shot)

    out = {}
    for name, spec in targets.items():
        val = d.get(name)
        if val is None or not math.isfinite(val):
            out[name] = {"measured": val, "z": None, "status": "na", "tier1": spec["tier1"]}
            continue
        z = (val - spec["target"]) / spec["sd"]
        status = "good" if abs(z) <= 1 else ("warn" if abs(z) <= 2 else "bad")
        out[name] = {"measured": val, "target": spec["target"], "sd": spec["sd"],
                     "z": z, "status": status, "tier1": spec["tier1"],
                     "label": spec["label"]}
    return out


def ranked_cues(shot, profile, shot_type=None, limit=4):
    """Problems worth fixing, outcome-linked metrics first, then by severity."""
    devs = deviations(shot, profile, shot_type)
    bad = [(k, v) for k, v in devs.items() if v["status"] in ("warn", "bad")]
    bad.sort(key=lambda kv: (not kv[1]["tier1"], -abs(kv[1]["z"])))
    return bad[:limit]
