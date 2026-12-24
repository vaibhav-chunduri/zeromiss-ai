"""
Offline pipeline: a video file of someone shooting -> per-shot measurements.

Use this on footage you have the right to use: video you recorded yourself.
Do not point it at scraped broadcast footage. Beyond the copyright problem,
broadcast video is bad input -- moving cameras, zoom changes, defenders
occluding the shooter, and heavy compression all wreck 2D pose estimation.

STATUS: runs end to end (Python 3.9.6, mediapipe 1.5.0, opencv 5.1.0) -- frame
reading, pose inference, the no-pose path, overlay video and JSON export are all
exercised. Not yet run on footage of a real person.

Usage:
    python src/analyze_clip.py clip.mp4 --hand right --out shots.json
    python src/analyze_clip.py clip.mp4 --overlay annotated.mp4
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from formlib import (  # noqa: E402
    frame_from_landmarks, segment, deviations, ranked_cues, load_profile,
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)


def _require(mod, pip_name=None):
    try:
        return __import__(mod)
    except ImportError:
        sys.exit(
            f"Missing dependency '{mod}'. Install with:\n"
            f"    pip install -r requirements.txt\n"
            f"(needs {pip_name or mod})"
        )


def analyze(video_path, hand="right", model_path="models/pose_landmarker_full.task",
            overlay_path=None, shot_type="free_throw"):
    cv2 = _require("cv2", "opencv-python")
    _require("mediapipe")
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    if not os.path.exists(model_path):
        sys.exit(
            f"Pose model not found at {model_path}\n"
            f"Download it once with:\n"
            f"    mkdir -p models && curl -L -o {model_path} {MODEL_URL}"
        )

    landmarker = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
        )
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps < 50:
        print(
            f"WARNING: {fps:.0f} fps. A release lasts a few hundred milliseconds, so "
            f"below ~50 fps the release frame is coarsely localised and load_to_release "
            f"carries roughly +/-{1000 / fps:.0f} ms of quantisation error alone.",
            file=sys.stderr,
        )

    writer = None
    if overlay_path:
        writer = cv2.VideoWriter(
            overlay_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )

    frames, n_raw, n_dropped = [], 0, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = n_raw / fps
        n_raw += 1

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int(t * 1000))

        if not result.pose_landmarks:
            n_dropped += 1
            if writer:
                writer.write(bgr)
            continue

        lms = result.pose_landmarks[0]
        frames.append(frame_from_landmarks(lms, t, width, height, hand=hand))

        if writer:
            for lm in lms:
                cv2.circle(bgr, (int(lm.x * width), int(lm.y * height)), 3, (255, 200, 90), -1)
            writer.write(bgr)

    cap.release()
    if writer:
        writer.release()

    shots, rejected = segment(frames, shot_type=shot_type, hand=hand)
    return {
        "video": os.path.basename(video_path),
        "fps": fps,
        "frames_read": n_raw,
        "frames_with_pose": len(frames),
        "frames_pose_dropped": n_dropped,
        "hand": hand,
        "shot_type": shot_type,
        "shots": [dataclasses.asdict(s) for s in shots],
        "rejected": [{"t": t, "reasons": r} for t, r in rejected],
    }, shots


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--hand", choices=["left", "right"], default="right")
    ap.add_argument("--model", default="models/pose_landmarker_full.task")
    ap.add_argument("--out", default=None, help="write shots to this JSON file")
    ap.add_argument("--overlay", default=None, help="write an annotated video here")
    ap.add_argument("--profile", default="reference/shooting_reference.json")
    ap.add_argument("--shot-type", choices=["free_throw","two_point","three_point"],
                    default="free_throw", help="selects which reference values to score against")
    args = ap.parse_args()

    report, shots = analyze(args.video, args.hand, args.model, args.overlay, args.shot_type)

    pose_rate = report["frames_with_pose"] / max(1, report["frames_read"])
    print(f"\n{report['video']}  {report['fps']:.0f} fps  "
          f"pose found in {pose_rate:.0%} of frames")
    if pose_rate < 0.85:
        print("WARNING: pose dropped on >15% of frames. Measurements are unreliable. "
              "Check lighting, framing, and that the whole body is visible.")
    print(f"{len(shots)} shot(s) detected"
          + (f", {len(report['rejected'])} rejected as anatomically implausible"
             if report["rejected"] else "") + "\n")
    for r in report["rejected"]:
        print(f"  rejected t={r['t']:.1f}s: {r['reasons'][0]}")

    profile = load_profile(args.profile)
    print("  [*] = significantly separated made from missed shots (n=580 attempts)\n")
    for i, shot in enumerate(shots, 1):
        print(f"--- shot {i}  (t={shot.t_release:.2f}s, {shot.shot_type}) ---")
        devs = deviations(shot, profile)
        # outcome-linked variables first, then the merely descriptive ones
        for feat in sorted(devs, key=lambda k: (not devs[k]["tier1"], k)):
            d = devs[feat]
            star = " *" if d["tier1"] else "  "
            if d["status"] == "na":
                print(f"     {feat:<16}{star}      --")
                continue
            flag = {"good": "ok  ", "warn": "~~  ", "bad": "!!  "}[d["status"]]
            print(f"  {flag}{feat:<16}{star} {d['measured']:8.3f}  "
                  f"ref {d['target']:7.3f} +/-{d['sd']:.3f}  z={d['z']:+5.2f}")
        cues = ranked_cues(shot, profile)
        if cues:
            print("     → fix first: " + ", ".join(k for k, _ in cues[:2]))
        print()

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"wrote {args.out}")
        print("Add an \"outcome\" to each shot by hand (make/short/long/left/right) "
              "to turn this into a supervised dataset.")


if __name__ == "__main__":
    main()
