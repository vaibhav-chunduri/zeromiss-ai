"""Known-answer tests for geometry, segmentation, landmark conversion and scoring.

Run:  python -m pytest tests/ -v
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from formlib import (  # noqa: E402
    angle_at, elevation, Frame, Shot, find_releases, analyze_shot,
    frame_from_landmarks, load_profile, deviations, ranked_cues,
    NOSE_FRACTION_OF_STATURE,
)

TOL = 0.01
ROOT = os.path.join(os.path.dirname(__file__), "..")
REF_PATH = os.path.join(ROOT, "reference", "shooting_reference.json")


# ==========================================================================
# geometry
# ==========================================================================

def test_straight_arm_is_180():
    assert abs(angle_at(0, 100, 0, 0, 0, 200) - 180) < TOL


def test_right_angle_elbow():
    assert abs(angle_at(0, 100, 0, 0, 100, 100) - 90) < TOL


def test_135_degree_elbow():
    assert abs(angle_at(0, 0, 0, -100, 100, 100) - 135) < TOL


def test_knee_135():
    assert abs(angle_at(0, 100, 0, 0, 70.7, 170.7) - 135) < TOL


def test_elevation_up_right_45():
    assert abs(elevation(0, 100, 100, 0) - 45) < TOL


def test_elevation_flat_is_zero():
    assert abs(elevation(0, 100, 100, 100) - 0) < TOL


def test_elevation_straight_up_90():
    assert abs(elevation(0, 100, 0, 0) - 90) < TOL


def test_elevation_downward_is_negative():
    assert abs(elevation(0, 0, 100, 100) + 45) < TOL


def test_elevation_handedness_mirror_symmetry():
    assert abs(elevation(0, 100, 100, 0) - elevation(0, 100, -100, 0)) < TOL


def test_degenerate_zero_length_is_nan():
    assert math.isnan(angle_at(0, 0, 0, 0, 10, 10))


# ==========================================================================
# landmark -> Frame
# ==========================================================================

class _LM:
    def __init__(self, x, y, visibility=1.0):
        self.x, self.y, self.visibility = x, y, visibility


def _pose(overrides=None):
    """33 landmarks, upright stance, arm hanging straight down, feet at y=0.95."""
    lms = [_LM(0.5, 0.5) for _ in range(33)]
    lms[0] = _LM(0.50, 0.10)    # nose
    lms[11] = _LM(0.50, 0.25)   # L shoulder
    lms[12] = _LM(0.50, 0.25)   # R shoulder
    lms[13] = _LM(0.50, 0.45)   # L elbow
    lms[14] = _LM(0.50, 0.45)   # R elbow
    lms[15] = _LM(0.50, 0.65)   # L wrist
    lms[16] = _LM(0.50, 0.65)   # R wrist
    lms[23] = _LM(0.50, 0.55)   # L hip
    lms[24] = _LM(0.50, 0.55)   # R hip
    lms[25] = _LM(0.50, 0.75)   # L knee
    lms[26] = _LM(0.50, 0.75)   # R knee
    lms[27] = _LM(0.50, 0.95)   # L ankle
    lms[28] = _LM(0.50, 0.95)   # R ankle
    for i, lm in (overrides or {}).items():
        lms[i] = lm
    return lms


def test_frame_straight_limbs_read_180():
    f = frame_from_landmarks(_pose(), 0.0, 1920, 1080, "right")
    assert f.ok
    assert abs(f.elbow_angle - 180) < 0.5
    assert abs(f.knee_angle - 180) < 0.5


def test_aspect_ratio_is_corrected():
    """A 90-degree elbow must read 90 on a 16:9 frame.

    MediaPipe normalises x by width and y by height; skipping the pixel
    conversion skews every angle. This is the guard for that.
    """
    w, h = 1920, 1080
    dx_norm = ((0.45 - 0.25) * h) / w          # same pixel distance, as an x fraction
    f = frame_from_landmarks(_pose({16: _LM(0.5 + dx_norm, 0.45)}), 0.0, w, h, "right")
    assert abs(f.elbow_angle - 90) < 0.5, f"aspect ratio not corrected: {f.elbow_angle}"


def test_stature_estimate_matches_nose_fraction():
    h = 1080
    f = frame_from_landmarks(_pose(), 0.0, 1920, h, "right")
    expected = ((0.95 - 0.10) * h) / NOSE_FRACTION_OF_STATURE
    assert abs(f.stature - expected) < 0.5


def test_elbow_height_is_a_ratio_of_stature():
    h = 1080
    f = frame_from_landmarks(_pose(), 0.0, 1920, h, "right")
    expected = ((0.95 - 0.45) * h) / f.stature
    assert abs(f.elbow_height - expected) < 1e-6
    assert 0.3 < f.elbow_height < 0.9      # sane range for a standing human


def test_height_ratios_are_scale_invariant():
    """Same pose filmed larger or smaller must give the same ratios."""
    near = frame_from_landmarks(_pose(), 0.0, 1920, 1080, "right")
    far = frame_from_landmarks(_pose({
        0: _LM(0.50, 0.30), 11: _LM(0.50, 0.375), 12: _LM(0.50, 0.375),
        13: _LM(0.50, 0.475), 14: _LM(0.50, 0.475),
        15: _LM(0.50, 0.575), 16: _LM(0.50, 0.575),
        23: _LM(0.50, 0.525), 24: _LM(0.50, 0.525),
        25: _LM(0.50, 0.625), 26: _LM(0.50, 0.625),
        27: _LM(0.50, 0.725), 28: _LM(0.50, 0.725),
    }), 0.0, 1920, 1080, "right")
    assert abs(near.elbow_height - far.elbow_height) < 0.02


def test_ground_uses_the_lower_foot():
    """One foot lifted must not move the floor upward."""
    f = frame_from_landmarks(_pose({27: _LM(0.50, 0.80)}), 0.0, 1920, 1080, "right")
    assert abs(f.ground - 0.95 * 1080) < 0.5


def test_unpopulated_visibility_does_not_kill_every_frame():
    """The Tasks API often returns visibility 0.0 or omits it entirely. Reading
    that as 'invisible' would silently detect zero shots forever."""
    zeros = _pose()
    for lm in zeros:
        lm.visibility = 0.0
    assert frame_from_landmarks(zeros, 0.0, 1920, 1080, "right").ok

    class _Bare:
        def __init__(self, x, y): self.x, self.y = x, y
    bare = [_Bare(lm.x, lm.y) for lm in _pose()]
    assert frame_from_landmarks(bare, 0.0, 1920, 1080, "right").ok


def test_genuine_low_visibility_still_rejects():
    f = frame_from_landmarks(_pose({16: _LM(0.5, 0.65, 0.2)}), 0.0, 1920, 1080, "right")
    assert not f.ok


def test_left_handed_reads_the_left_arm():
    lms = _pose({13: _LM(0.50, 0.45), 15: _LM(0.62, 0.45)})   # bend left arm only
    assert abs(frame_from_landmarks(lms, 0., 1920, 1080, "right").elbow_angle - 180) < 0.5
    assert frame_from_landmarks(lms, 0., 1920, 1080, "left").elbow_angle < 150


# ==========================================================================
# segmentation
# ==========================================================================

def _lerp(a, b, u):
    return a + (b - a) * max(0.0, min(1.0, u))


def _synthetic_frame(t):
    """Dip 0.00-0.40s (deepest knee at 0.40), rise and extend to release at 0.80."""
    if t < 0.40:
        u = t / 0.40
        knee, hip, elbow = _lerp(175, 116, u), _lerp(170, 141, u), _lerp(150, 58, u)
        won, eh, rel_a = _lerp(-0.90, -0.70, u), _lerp(0.85, 0.68, u), _lerp(-40, -20, u)
    elif t < 0.80:
        u = (t - 0.40) / 0.40
        knee, hip, elbow = _lerp(116, 175, u), _lerp(141, 172, u), _lerp(58, 168, u)
        won, eh, rel_a = _lerp(-0.70, 0.30, u), _lerp(0.68, 1.05, u), _lerp(-20, 59, u)
    else:
        u = (t - 0.80) / 0.50
        knee, hip, elbow = 175, 172, _lerp(168, 150, u)
        won, eh, rel_a = _lerp(0.30, -0.40, u), _lerp(1.05, 0.9, u), _lerp(59, 30, u)
    return Frame(t=t, ok=True, knee_angle=knee, hip_angle=hip, elbow_angle=elbow,
                 shoulder=80.0, elbow_height=eh, release_height=1.38,
                 release_angle=rel_a, wrist_over_nose=won,
                 ground=1000.0, stature=800.0,
                 elbow_y=1000.0 - eh * 800.0, wrist_y=1000.0 - 1.38 * 800.0)


def _frames(n_shots=1, fps=60, gap=2.0):
    out = []
    for k in range(n_shots):
        for i in range(91):
            f = _synthetic_frame(i / fps)
            f.t = k * gap + i / fps
            out.append(f)
    return out


def test_detects_exactly_one_release():
    assert len(find_releases(_frames(1))) == 1


def test_refractory_prevents_double_fire():
    assert len(find_releases(_frames(2))) == 2


def test_release_lands_at_the_apex():
    fr = _frames(1)
    assert abs(fr[find_releases(fr)[0]].t - 0.80) < 0.06


def test_preparatory_frame_is_deepest_knee_flexion():
    fr = _frames(1)
    shot = analyze_shot(fr, find_releases(fr)[0])
    assert abs(shot.knee_angle - 116) < 1.0
    assert abs(shot.hip_angle - 141) < 1.5
    assert abs(shot.elbow_angle - 58) < 1.5


def test_elbow_height_taken_from_preparatory_not_release():
    """Regression: elbow height is a preparatory-phase variable. Reading it at
    release would report ~1.05 instead of ~0.68 and invert the feedback."""
    fr = _frames(1)
    shot = analyze_shot(fr, find_releases(fr)[0])
    assert abs(shot.elbow_height - 0.68) < 0.02


def test_release_angle_taken_at_release():
    fr = _frames(1)
    shot = analyze_shot(fr, find_releases(fr)[0])
    assert abs(shot.release_angle - 59) < 2.0


def test_load_to_release_duration():
    fr = _frames(1)
    assert abs(analyze_shot(fr, find_releases(fr)[0]).load_to_release - 0.40) < 0.03


def test_dribbling_is_not_a_shot():
    fr = [Frame(t=i / 60, ok=True, knee_angle=170, hip_angle=170, elbow_angle=120,
                shoulder=40, elbow_height=0.6, release_height=0.7, release_angle=5,
                wrist_over_nose=-0.8, ground=1000., stature=800.,
                elbow_y=520., wrist_y=440.) for i in range(120)]
    assert find_releases(fr) == []


def test_invisible_joints_are_skipped():
    fr = _frames(1)
    for f in fr:
        f.ok = False
    assert find_releases(fr) == []


# ==========================================================================
# reference profile and scoring
# ==========================================================================

def test_profile_loads_with_both_tiers():
    p = load_profile(REF_PATH)
    assert p["tier1_outcome_validated"]
    assert p["tier2_descriptive_only"]


def test_every_target_is_well_formed_for_every_shot_type():
    p = load_profile(REF_PATH)
    for tier in ("tier1_outcome_validated", "tier2_descriptive_only"):
        for key, spec in p[tier].items():
            if not isinstance(spec, dict) or "by_shot" not in spec:
                continue
            for shot_type in ("free_throw", "two_point", "three_point"):
                band = spec["by_shot"][shot_type]
                assert "target" in band and "sd" in band, f"{key}/{shot_type}"
                assert band["sd"] > 0, f"{key}/{shot_type} has non-positive SD"


def _pro_shot(**over):
    """A shot sitting exactly on the free-throw professional means."""
    base = dict(t_release=1.0, shot_type="free_throw", hand="right",
                elbow_height=0.701, release_angle=60.8, hip_angle=143.9,
                knee_angle=121.5, elbow_angle=61.9, release_height=1.307,
                shoulder=78.9, load_to_release=0.4)
    base.update(over)
    return Shot(**base)


def test_on_target_shot_scores_all_good():
    devs = deviations(_pro_shot(), load_profile(REF_PATH))
    assert all(v["status"] == "good" for v in devs.values()), devs


def test_z_score_bands():
    p = load_profile(REF_PATH)
    # release_angle free throw: 60.8 +/- 6.3
    assert deviations(_pro_shot(release_angle=60.8 + 6.0), p)["release_angle"]["status"] == "good"
    assert deviations(_pro_shot(release_angle=60.8 + 9.0), p)["release_angle"]["status"] == "warn"
    assert deviations(_pro_shot(release_angle=60.8 + 20.0), p)["release_angle"]["status"] == "bad"


def test_z_sign_follows_direction():
    p = load_profile(REF_PATH)
    assert deviations(_pro_shot(elbow_height=0.50), p)["elbow_height"]["z"] < 0
    assert deviations(_pro_shot(elbow_height=0.90), p)["elbow_height"]["z"] > 0


def test_tier1_flag_is_set_correctly():
    devs = deviations(_pro_shot(), load_profile(REF_PATH))
    assert devs["elbow_height"]["tier1"] is True
    assert devs["release_angle"]["tier1"] is True
    assert devs["hip_angle"]["tier1"] is True
    assert devs["knee_angle"]["tier1"] is False
    assert devs["elbow_angle"]["tier1"] is False


def test_nan_measurement_is_na_not_a_crash():
    devs = deviations(_pro_shot(knee_angle=float("nan")), load_profile(REF_PATH))
    assert devs["knee_angle"]["status"] == "na"


def test_shot_type_changes_the_targets():
    p = load_profile(REF_PATH)
    ft = deviations(_pro_shot(shot_type="free_throw"), p)["knee_angle"]["target"]
    tp = deviations(_pro_shot(shot_type="three_point"), p, "three_point")["knee_angle"]["target"]
    assert ft != tp and abs(ft - 121.5) < 0.01 and abs(tp - 112.5) < 0.01


def test_cues_put_outcome_linked_metrics_first():
    """A shooter off on both knee angle (not predictive) and elbow height
    (strongest predictor) must be told about elbow height first."""
    p = load_profile(REF_PATH)
    shot = _pro_shot(knee_angle=121.5 + 30, elbow_height=0.701 - 0.13)
    cues = ranked_cues(shot, p)
    assert cues[0][0] == "elbow_height", [c[0] for c in cues]


def test_cues_empty_for_an_on_target_shot():
    assert ranked_cues(_pro_shot(), load_profile(REF_PATH)) == []
