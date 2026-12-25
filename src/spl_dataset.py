"""
Turn the SPL Open Data free-throw trials into the same features the browser
tool measures, so a model can be trained on real labelled shots.

DATA SOURCE
    MLSE / Sport Performance Lab, SPL Open Data
    https://github.com/mlsedigital/SPL-Open-Data
    583 free throws, 5 non-professional athletes, markerless motion capture,
    3D joint positions in feet plus ball tracking. Every trial carries a
    "result" field of "made" or "missed".

LICENCE
    The data is CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike).
    The repository's LICENSE file additionally states that commercial use
    requires a separate paid licence, and bars people associated with
    professional sports organisations or financial analysis firms. Academic and
    personal work is what the licence allows; do not use this commercially and
    do not redistribute the raw data without carrying the same licence.
    This script downloads the data rather than vendoring it for that reason.

COORDINATE SYSTEM (established empirically from the files, not documented)
    Z is vertical. The floor is z = 0: ankles sit at ~0.27 ft (~8 cm), which is
    anatomically correct for the lateral malleolus, and the ball peaks near
    10.7 ft against a 10 ft rim. X and Y are the court plane. Units are feet.

Usage:
    python src/spl_dataset.py /path/to/SPL-Open-Data/basketball/freethrow/data \\
        --out spl_shots.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

NOSE_FRACTION_OF_STATURE = 0.93       # nose tip height / standing height
UPRIGHT_KNEE_DEG = 170.0
BALL_SEPARATION_FT = 0.75             # ball still in hand within this distance


# --------------------------------------------------------------------------
# 3D geometry
# --------------------------------------------------------------------------

def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(v):
    return math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)


def angle_at(b, a, c):
    """Included angle at vertex b, in degrees. 180 = straight."""
    if b is None or a is None or c is None:
        return float("nan")
    v1, v2 = _sub(a, b), _sub(c, b)
    m1, m2 = _norm(v1), _norm(v2)
    if m1 == 0 or m2 == 0:
        return float("nan")
    dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / (m1 * m2)))))


def elevation(p, q):
    """Elevation of p->q above the horizontal plane, degrees."""
    if p is None or q is None:
        return float("nan")
    d = _sub(q, p)
    horiz = math.hypot(d[0], d[1])
    return math.degrees(math.atan2(d[2], horiz))


def _ok(v):
    return v is not None and not any(
        x is None or (isinstance(x, float) and math.isnan(x)) for x in v
    )


# --------------------------------------------------------------------------
# trial parsing
# --------------------------------------------------------------------------

def load_trial(path):
    with open(path) as fh:
        return json.load(fh)          # Python's json accepts the bare NaN token


def _joint(frame, name):
    v = frame["data"]["player"].get(name)
    return tuple(v) if _ok(v) else None


def _ball(frame):
    v = frame["data"]["ball"]
    return tuple(v) if _ok(v) else None


def ball_apex_index(trial):
    """Frame where the ball is highest.

    A free throw is the only time the ball goes near the 10 ft rim, so the
    global maximum of ball height identifies the shot and rules out dribbles
    during the setup -- which an earlier version of this loader mistook for the
    release, producing a release height of 0.77 (hip level) instead of ~1.3.
    """
    best_i, best_z = None, -1e9
    for i, fr in enumerate(trial["tracking"]):
        b = _ball(fr)
        if b and b[2] > best_z:
            best_z, best_i = b[2], i
    if best_i is None or best_z < 9.0:
        return None
    return best_i


def shooting_hand(trial, apex_i=None):
    """The wrist nearer the ball in the moments before the shot leaves."""
    apex_i = ball_apex_index(trial) if apex_i is None else apex_i
    if apex_i is None:
        return "right"
    lo = max(0, apex_i - int(1.5 * trial["sampling_rate"]))
    score = {"left": 0.0, "right": 0.0}
    for fr in trial["tracking"][lo:apex_i + 1]:
        b = _ball(fr)
        if not b:
            continue
        for side in ("left", "right"):
            w = _joint(fr, f"{side.upper()}_WRIST")
            if w and _norm(_sub(b, w)) < 1.5:
                score[side] += 1
    if score["left"] == score["right"]:
        peak = {}
        for side in ("left", "right"):
            zs = [_joint(fr, f"{side.upper()}_WRIST")[2]
                  for fr in trial["tracking"][lo:apex_i + 1]
                  if _joint(fr, f"{side.upper()}_WRIST")]
            peak[side] = max(zs) if zs else -1e9
        return "left" if peak["left"] > peak["right"] else "right"
    return "left" if score["left"] > score["right"] else "right"


def release_index(trial, hand, apex_i=None):
    """Last frame the ball was still in the shooting hand before the shot.

    Walks back from the ball's apex, so dribbles cannot be mistaken for the
    release. The ball is tracked here, which makes this the true release rather
    than the wrist-apex proxy the single-camera tool has to rely on.
    """
    apex_i = ball_apex_index(trial) if apex_i is None else apex_i
    if apex_i is None:
        return None
    W = f"{hand.upper()}_WRIST"
    tr = trial["tracking"]
    for i in range(apex_i, -1, -1):
        b, w = _ball(tr[i]), _joint(tr[i], W)
        if b and w and _norm(_sub(b, w)) < BALL_SEPARATION_FT:
            return i
    return None


def preparatory_index(trial, hand, rel_i):
    """Deepest knee flexion in the 1.5 s before release, matching the papers'
    definition of the preparatory phase."""
    K, H, A = f"{hand.upper()}_KNEE", f"{hand.upper()}_HIP", f"{hand.upper()}_ANKLE"
    best, best_i = float("inf"), None
    lo = max(0, rel_i - int(1.5 * trial["sampling_rate"]))
    for i in range(lo, rel_i + 1):
        fr = trial["tracking"][i]
        a = angle_at(_joint(fr, K), _joint(fr, H), _joint(fr, A))
        if math.isfinite(a) and a < best:
            best, best_i = a, i
    return best_i


def stature_ft(trial):
    """Standing height, from upright frames only.

    Taken as the median nose height among frames where the knee is nearly
    straight, divided by the nose fraction of stature. Measuring this during
    the dip would under-read height and inflate every height ratio.
    """
    vals = []
    for fr in trial["tracking"]:
        for side in ("LEFT", "RIGHT"):
            k = angle_at(_joint(fr, f"{side}_KNEE"), _joint(fr, f"{side}_HIP"),
                         _joint(fr, f"{side}_ANKLE"))
            if math.isfinite(k) and k > UPRIGHT_KNEE_DEG:
                n = _joint(fr, "NOSE")
                if n:
                    vals.append(n[2])
                break
    if not vals:
        return float("nan")
    vals.sort()
    return vals[len(vals) // 2] / NOSE_FRACTION_OF_STATURE


def features(trial):
    """The same six variables the browser tool measures, plus the label."""
    apex_i = ball_apex_index(trial)
    if apex_i is None:
        return None
    hand = shooting_hand(trial, apex_i)
    rel_i = release_index(trial, hand, apex_i)
    if rel_i is None:
        return None
    prep_i = preparatory_index(trial, hand, rel_i)
    if prep_i is None:
        return None
    st = stature_ft(trial)
    if not math.isfinite(st) or st <= 0:
        return None

    U = hand.upper()
    prep, rel = trial["tracking"][prep_i], trial["tracking"][rel_i]
    sh_p, el_p, wr_p = (_joint(prep, f"{U}_SHOULDER"), _joint(prep, f"{U}_ELBOW"),
                        _joint(prep, f"{U}_WRIST"))
    hp_p, kn_p, an_p = (_joint(prep, f"{U}_HIP"), _joint(prep, f"{U}_KNEE"),
                        _joint(prep, f"{U}_ANKLE"))
    sh_r, wr_r = _joint(rel, f"{U}_SHOULDER"), _joint(rel, f"{U}_WRIST")
    if not all([sh_p, el_p, wr_p, hp_p, kn_p, an_p, sh_r, wr_r]):
        return None

    return {
        "participant": trial["participant_id"],
        "trial": trial["trial_id"],
        "session": trial["trial_date"],
        "hand": hand,
        "outcome": "make" if trial["result"] == "made" else trial["result"],
        "entry_angle": trial.get("entry_angle"),
        "stature_ft": st,
        # floor is z = 0 in this coordinate system
        "elbow_height": el_p[2] / st,
        "release_angle": elevation(sh_r, wr_r),
        "hip_angle": angle_at(hp_p, sh_p, kn_p),
        "knee_angle": angle_at(kn_p, hp_p, an_p),
        "elbow_angle": angle_at(el_p, sh_p, wr_p),
        "release_height": wr_r[2] / st,
        "load_to_release": (rel["time"] - prep["time"]) / 1000.0,
    }


# --------------------------------------------------------------------------

def build(root, limit=None, verbose=True):
    paths = []
    for dirpath, _, names in os.walk(root):
        for nm in sorted(names):
            if nm.endswith(".json"):
                paths.append(os.path.join(dirpath, nm))
    paths.sort()
    if limit:
        paths = paths[:limit]

    rows, skipped = [], []
    for i, p in enumerate(paths, 1):
        try:
            row = features(load_trial(p))
        except Exception as e:                    # noqa: BLE001
            skipped.append((os.path.basename(p), f"{type(e).__name__}: {e}"))
            continue
        if row is None:
            skipped.append((os.path.basename(p), "no release detected"))
        else:
            rows.append(row)
        if verbose and i % 50 == 0:
            print(f"  {i}/{len(paths)} processed, {len(rows)} usable", file=sys.stderr)
    return rows, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="basketball/freethrow/data directory")
    ap.add_argument("--out", default="spl_shots.json")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows, skipped = build(args.root, args.limit)
    made = sum(1 for r in rows if r["outcome"] == "make")

    print(f"\nusable trials : {len(rows)}")
    print(f"skipped       : {len(skipped)}")
    if rows:
        print(f"made          : {made} ({made/len(rows):.1%})")
        print(f"participants  : {sorted({r['participant'] for r in rows})}")
    for nm, why in skipped[:10]:
        print(f"  skip {nm}: {why}")
    if len(skipped) > 10:
        print(f"  ... and {len(skipped)-10} more")

    with open(args.out, "w") as fh:
        json.dump({
            "source": "MLSE / Sport Performance Lab SPL Open Data (CC BY-NC-SA 4.0)",
            "url": "https://github.com/mlsedigital/SPL-Open-Data",
            "note": "Features recomputed from 3D markerless motion capture to match "
                    "the variables the ZeroMiss AI browser tool measures from 2D video.",
            "shots": rows,
        }, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
