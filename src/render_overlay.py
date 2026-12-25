"""
Render a single annotated still from a clip: skeleton, joint dots coloured by
how far each measurement sits from the published reference, and a caption.

This is what produces the illustration on the site. It uses exactly the same
grading as the live tool -- formlib.deviations against
reference/shooting_reference.json -- so the colours in the picture mean the same
thing as the colours on screen rather than being drawn by hand.

Joints take the worst status of the measurements anchored at them, matching
jointStatus() in index.html:

    elbow     elbow_angle, elbow_height
    knee      knee_angle
    hip       hip_angle
    wrist     release_angle, release_height
    shoulder  unscored (neither source paper defines its zero)

Usage:
    python src/render_overlay.py clip.MOV shots.json --shot 5 --out docs/hero.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from formlib import deviations, load_profile  # noqa: E402

# BGR, matching the site's palette
GOOD = (58, 128, 21)
WARN = (9, 100, 180)
BAD = (42, 26, 209)
NEUTRAL = (150, 130, 120)
BONE = (235, 235, 235)

L = {"nose": 0, "sh": {"left": 11, "right": 12}, "el": {"left": 13, "right": 14},
     "wr": {"left": 15, "right": 16}, "hip": {"left": 23, "right": 24},
     "kn": {"left": 25, "right": 26}, "an": {"left": 27, "right": 28}}

WORST = {"bad": 3, "warn": 2, "good": 1, "na": 0}


def worst(devs, *keys):
    best = "na"
    for k in keys:
        s = devs.get(k, {}).get("status", "na")
        if WORST[s] > WORST[best]:
            best = s
    return best


def colour(status):
    return {"good": GOOD, "warn": WARN, "bad": BAD}.get(status, NEUTRAL)


def render(video, shots_path, shot_index, out_path, model_path,
           pad=0.10, height_out=1080, aspect=0.62):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    blob = json.load(open(shots_path))
    shots = blob["shots"] if isinstance(blob, dict) else blob
    shot = shots[shot_index]
    hand = shot.get("hand", "right")
    devs = deviations(shot, load_profile(), shot.get("shot_type", "free_throw"))

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(shot["t_release"] * fps)))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        sys.exit("could not read the release frame")
    h, w = bgr.shape[:2]

    landmarker = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.IMAGE, num_poses=1))
    res = landmarker.detect(mp.Image(
        image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    if not res.pose_landmarks:
        sys.exit("no pose found in that frame")
    lms = res.pose_landmarks[0]

    def pt(i):
        return int(lms[i].x * w), int(lms[i].y * h)

    sh, el, wr = pt(L["sh"][hand]), pt(L["el"][hand]), pt(L["wr"][hand])
    hip, kn, an = pt(L["hip"][hand]), pt(L["kn"][hand]), pt(L["an"][hand])
    osh, ohip = pt(L["sh"]["left" if hand == "right" else "right"]), \
        pt(L["hip"]["left" if hand == "right" else "right"])
    okn, oan = pt(L["kn"]["left" if hand == "right" else "right"]), \
        pt(L["an"]["left" if hand == "right" else "right"])

    overlay = bgr.copy()
    for a, b in [(sh, el), (el, wr), (sh, hip), (hip, kn), (kn, an),
                 (osh, ohip), (ohip, okn), (okn, oan), (sh, osh), (hip, ohip)]:
        cv2.line(overlay, a, b, BONE, 7, cv2.LINE_AA)
    cv2.addWeighted(overlay, .85, bgr, .15, 0, bgr)

    joints = [
        (el, worst(devs, "elbow_angle", "elbow_height")),
        (kn, worst(devs, "knee_angle")),
        (hip, worst(devs, "hip_angle")),
        (wr, worst(devs, "release_angle", "release_height")),
        (sh, "na"), (osh, "na"), (ohip, "na"), (okn, "na"), (an, "na"), (oan, "na"),
    ]
    for (x, y), status in joints:
        r = 17 if status != "na" else 11
        cv2.circle(bgr, (x, y), r + 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(bgr, (x, y), r, colour(status), -1, cv2.LINE_AA)

    # bounding box over the drawn joints, the ball included via the wrist reach
    xs = [p[0] for p, _ in joints] + [pt(L["nose"])[0]]
    ys = [p[1] for p, _ in joints] + [pt(L["nose"])[1]]
    y0, y1 = max(0, min(ys) - 140), min(h, max(ys) + 60)
    cx = (min(xs) + max(xs)) // 2

    # widen to the requested aspect so the figure is not a 1:3 sliver, then
    # slide the window back inside the frame rather than letting it clip
    want_w = int((y1 - y0) * aspect)
    x0, x1 = cx - want_w // 2, cx - want_w // 2 + want_w
    if x0 < 0:
        x0, x1 = 0, min(w, want_w)
    if x1 > w:
        x0, x1 = max(0, w - want_w), w
    crop = bgr[y0:y1, x0:x1]

    scale = height_out / crop.shape[0]
    crop = cv2.resize(crop, (int(crop.shape[1] * scale), height_out),
                      interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_path, crop, [cv2.IMWRITE_PNG_COMPRESSION, 9])

    print(f"wrote {out_path}  ({crop.shape[1]}x{crop.shape[0]})")
    for k, v in devs.items():
        if v.get("z") is not None:
            print(f"  {k:15} {v['measured']:8.3f}  z={v['z']:+5.2f}  {v['status']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("shots")
    ap.add_argument("--shot", type=int, default=0, help="index into the shots list")
    ap.add_argument("--out", default="docs/hero.png")
    ap.add_argument("--model", default="models/pose_landmarker_full.task")
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--aspect", type=float, default=0.62, help="width / height")
    args = ap.parse_args()
    render(args.video, args.shots, args.shot, args.out, args.model,
           height_out=args.height, aspect=args.aspect)


if __name__ == "__main__":
    main()
