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
