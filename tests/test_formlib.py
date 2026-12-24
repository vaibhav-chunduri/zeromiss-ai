"""
Known-answer tests for the geometry and segmentation rules.

These are the SAME cases that were run and passed in JavaScript against the
browser implementation. They have NOT been run in Python -- no interpreter was
available on the machine where this was written. Run `python -m pytest tests/`
first thing; if anything fails, the Python port drifted from the verified JS.
"""
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from formlib import (  # noqa: E402
    angle_at, forearm_elevation, Frame, find_releases, analyze_shot,
)

TOL = 0.01


# --------------------------------------------------------------------------
# geometry — 9 cases, all verified passing in JS
# --------------------------------------------------------------------------

def test_straight_arm_is_180():
    assert abs(angle_at(0, 100, 0, 0, 0, 200) - 180) < TOL


def test_right_angle_elbow():
    assert abs(angle_at(0, 100, 0, 0, 100, 100) - 90) < TOL


def test_135_degree_elbow():
    assert abs(angle_at(0, 0, 0, -100, 100, 100) - 135) < TOL


def test_knee_135():
    assert abs(angle_at(0, 100, 0, 0, 70.7, 170.7) - 135) < TOL


def test_forearm_up_right_45():
    assert abs(forearm_elevation(0, 100, 100, 0) - 45) < TOL


def test_forearm_flat_is_zero():
    assert abs(forearm_elevation(0, 100, 100, 100) - 0) < TOL


def test_forearm_straight_up_90():
    assert abs(forearm_elevation(0, 100, 0, 0) - 90) < TOL


def test_forearm_down_is_negative():
    assert abs(forearm_elevation(0, 0, 100, 100) - -45) < TOL


def test_handedness_mirror_symmetry():
    """A left-handed shooter must read the same elevation as a right-handed one."""
    right = forearm_elevation(0, 100, 100, 0)
    left = forearm_elevation(0, 100, -100, 0)
    assert abs(right - left) < TOL


def test_degenerate_zero_length_is_nan():
    assert math.isnan(angle_at(0, 0, 0, 0, 10, 10))


# --------------------------------------------------------------------------
# segmentation — synthetic shot, verified in JS
# --------------------------------------------------------------------------

def _lerp(a, b, u):
    return a + (b - a) * max(0.0, min(1.0, u))


def _synthetic_frame(t):
    """Dip 0.00-0.40s, rise and extend 0.40-0.80s (release at 0.80), then descend."""
    if t < 0.40:
        u = t / 0.40
        knee, wn, ws, el = _lerp(175, 135, u), _lerp(-0.90, -0.70, u), _lerp(-0.55, -0.40, u), _lerp(95, 90, u)
    elif t < 0.80:
        u = (t - 0.40) / 0.40
        knee, wn, ws, el = _lerp(135, 175, u), _lerp(-0.70, 0.30, u), _lerp(-0.40, 0.95, u), _lerp(90, 168, u)
    else:
        u = (t - 0.80) / 0.50
        knee, wn, ws, el = 175, _lerp(0.30, -0.40, u), _lerp(0.95, 0.10, u), _lerp(168, 150, u)
    return Frame(t=t, ok=True, elbow=el, knee=knee, hip=170.0,
                 forearm=_lerp(20, 55, min(1.0, t / 0.8)),
                 wrist_above_shoulder=ws, wrist_above_nose=wn, scale=1.0)


def _synthetic_frames(n_shots=1, fps=60, gap=2.0):
    frames = []
    for k in range(n_shots):
        for i in range(91):
            f = _synthetic_frame(i / fps)
            f.t = k * gap + i / fps
            frames.append(f)
    return frames


def test_detects_exactly_one_release():
    assert len(find_releases(_synthetic_frames(1))) == 1


def test_refractory_prevents_double_fire():
    """Two shots 2 s apart must register as exactly two, not four."""
    assert len(find_releases(_synthetic_frames(2))) == 2


def test_release_lands_at_apex():
    frames = _synthetic_frames(1)
    idx = find_releases(frames)[0]
    assert abs(frames[idx].t - 0.80) < 0.06


def test_set_point_recovers_most_folded_elbow():
    """The regression this test exists for: an earlier rule used 'wrist passes
    shoulder height' and reported 116 deg instead of the true 90 deg."""
    frames = _synthetic_frames(1)
    shot = analyze_shot(frames, find_releases(frames)[0])
    assert abs(shot.elbow_set_point - 90) < 1.0


def test_knee_load_is_the_minimum():
    frames = _synthetic_frames(1)
    shot = analyze_shot(frames, find_releases(frames)[0])
    assert abs(shot.knee_load - 135) < 1.0


def test_load_to_release_duration():
    frames = _synthetic_frames(1)
    shot = analyze_shot(frames, find_releases(frames)[0])
    assert abs(shot.load_to_release - 0.40) < 0.03


def test_no_release_when_hand_stays_low():
    """A dribble or a pass must not be counted as a shot."""
    frames = [
        Frame(t=i / 60, ok=True, elbow=120, knee=170, hip=170, forearm=10,
              wrist_above_shoulder=-0.5, wrist_above_nose=-0.8, scale=1.0)
        for i in range(120)
    ]
    assert find_releases(frames) == []


def test_invisible_joints_are_skipped():
    frames = _synthetic_frames(1)
    for f in frames:
        f.ok = False
    assert find_releases(frames) == []


# --------------------------------------------------------------------------
# landmark -> Frame conversion (the path analyze_clip.py depends on)
# --------------------------------------------------------------------------

class _LM:
    """Stand-in for a MediaPipe NormalizedLandmark."""
    def __init__(self, x, y, visibility=1.0):
        self.x, self.y, self.visibility = x, y, visibility


def _pose(overrides=None):
    """33 landmarks, normalised coords, a plausible upright standing pose."""
    lms = [_LM(0.5, 0.5) for _ in range(33)]
    lms[0] = _LM(0.50, 0.10)    # nose
    lms[12] = _LM(0.50, 0.25)   # right shoulder
    lms[14] = _LM(0.50, 0.45)   # right elbow
    lms[16] = _LM(0.50, 0.65)   # right wrist  (arm hanging straight down)
    lms[24] = _LM(0.50, 0.55)   # right hip
    lms[26] = _LM(0.50, 0.75)   # right knee
    lms[28] = _LM(0.50, 0.95)   # right ankle
    lms[11] = _LM(0.50, 0.25)   # left shoulder
    lms[23] = _LM(0.50, 0.55)   # left hip
    for i, lm in (overrides or {}).items():
        lms[i] = lm
    return lms


def test_frame_from_landmarks_straight_limbs():
    from formlib import frame_from_landmarks
    f = frame_from_landmarks(_pose(), t=0.0, width=1920, height=1080, hand="right")
    assert f.ok
    assert abs(f.elbow - 180) < 0.5
    assert abs(f.knee - 180) < 0.5


def test_aspect_ratio_is_corrected():
    """A 90-degree elbow must read 90 regardless of frame aspect ratio.

    MediaPipe normalises x by width and y by height, so failing to convert to
    pixels before the trigonometry skews every angle. This is the regression
    guard for that.
    """
    from formlib import frame_from_landmarks
    # elbow at (0.5,0.45); wrist displaced purely horizontally by the SAME
    # number of pixels as the shoulder is displaced vertically, on a 16:9 frame.
    w, h = 1920, 1080
    dy_px = (0.45 - 0.25) * h           # shoulder above elbow, in pixels
    dx_norm = dy_px / w                 # same pixel distance, as an x fraction
    lms = _pose({16: _LM(0.5 + dx_norm, 0.45)})
    f = frame_from_landmarks(lms, t=0.0, width=w, height=h, hand="right")
    assert abs(f.elbow - 90) < 0.5, f"aspect ratio not corrected: got {f.elbow}"


def test_low_visibility_marks_frame_unusable():
    from formlib import frame_from_landmarks
    lms = _pose({16: _LM(0.5, 0.65, visibility=0.2)})   # wrist occluded
    f = frame_from_landmarks(lms, t=0.0, width=1920, height=1080, hand="right")
    assert not f.ok


def test_left_handed_reads_left_side():
    from formlib import frame_from_landmarks
    # bend ONLY the left arm; right-hand mode must not see it
    lms = _pose({13: _LM(0.50, 0.45), 15: _LM(0.62, 0.45)})
    right = frame_from_landmarks(lms, 0.0, 1920, 1080, hand="right")
    left = frame_from_landmarks(lms, 0.0, 1920, 1080, hand="left")
    assert abs(right.elbow - 180) < 0.5
    assert left.elbow < 150


def test_scale_normalisation_is_distance_invariant():
    """The same pose filmed at two apparent sizes must give the same
    scale-normalised wrist height."""
    from formlib import frame_from_landmarks
    near = _pose()
    far = _pose({
        0: _LM(0.50, 0.30), 12: _LM(0.50, 0.3750), 14: _LM(0.50, 0.4750),
        16: _LM(0.50, 0.5750), 24: _LM(0.50, 0.5250), 26: _LM(0.50, 0.6250),
        28: _LM(0.50, 0.7250), 11: _LM(0.50, 0.3750), 23: _LM(0.50, 0.5250),
    })
    a = frame_from_landmarks(near, 0.0, 1920, 1080, hand="right")
    b = frame_from_landmarks(far, 0.0, 1920, 1080, hand="right")
    assert abs(a.wrist_above_shoulder - b.wrist_above_shoulder) < 0.02


# --------------------------------------------------------------------------
# reference profile
# --------------------------------------------------------------------------

def test_profile_loads_and_every_target_is_well_formed():
    from formlib import load_profile
    import os
    root = os.path.join(os.path.dirname(__file__), "..")
    p = load_profile(os.path.join(root, "reference", "curry_profile.json"))
    assert p["targets"]
    for key, t in p["targets"].items():
        for field in ("value", "tolerance", "confidence", "is_proxy", "note"):
            assert field in t, f"{key} missing {field}"
        assert t["tolerance"] > 0, f"{key} has non-positive tolerance"


def test_deviation_status_bands():
    from formlib import Shot, deviations, load_profile
    import os
    root = os.path.join(os.path.dirname(__file__), "..")
    p = load_profile(os.path.join(root, "reference", "curry_profile.json"))
    # knee reference is 135 +/- 15
    assert deviations(Shot(1., 90., 165., 135., .40, 52., .3), p)["knee_load"]["status"] == "good"
    assert deviations(Shot(1., 90., 165., 155., .40, 52., .3), p)["knee_load"]["status"] == "warn"
    assert deviations(Shot(1., 90., 165., 180., .40, 52., .3), p)["knee_load"]["status"] == "bad"


def test_nan_measurement_is_na_not_a_crash():
    from formlib import Shot, deviations, load_profile
    import os
    root = os.path.join(os.path.dirname(__file__), "..")
    p = load_profile(os.path.join(root, "reference", "curry_profile.json"))
    d = deviations(Shot(1., float("nan"), 165., 135., .40, 52., .3), p)
    assert d["elbow_set_point"]["status"] == "na"


def test_release_time_is_flagged_as_a_proxy():
    """Curry's cited 0.40 s is catch->release; we measure load->release."""
    from formlib import load_profile
    import os
    root = os.path.join(os.path.dirname(__file__), "..")
    p = load_profile(os.path.join(root, "reference", "curry_profile.json"))
    assert p["targets"]["release_time_s"]["is_proxy"] is True


def test_unpopulated_visibility_does_not_kill_every_frame():
    """Regression: the MediaPipe Tasks API often returns visibility=0.0 or None.

    If that were read as "invisible", every frame would be unusable and the tool
    would silently detect zero shots forever.
    """
    from formlib import frame_from_landmarks
    zeros = _pose()
    for lm in zeros:
        lm.visibility = 0.0
    assert frame_from_landmarks(zeros, 0.0, 1920, 1080, hand="right").ok

    class _Bare:
        def __init__(self, x, y): self.x, self.y = x, y
    bare = [_Bare(lm.x, lm.y) for lm in _pose()]
    assert frame_from_landmarks(bare, 0.0, 1920, 1080, hand="right").ok


def test_genuine_low_visibility_still_rejects():
    """But a real positive score below threshold must still mark the frame bad."""
    from formlib import frame_from_landmarks
    lms = _pose({16: _LM(0.5, 0.65, visibility=0.2)})
    assert not frame_from_landmarks(lms, 0.0, 1920, 1080, hand="right").ok
