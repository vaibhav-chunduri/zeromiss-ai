"""
Cut a clip into one short frame sequence per detected shot, ready for labelling
in label.html.

Frames rather than video clips on purpose. iPhone .MOV files are HEVC, which
Safari plays and Chrome often will not, and transcoding needs tooling that may
not be installed. A folder of JPEGs plays everywhere, loads instantly, and the
page can scrub it frame by frame.

Each sequence starts shortly before release and runs long enough for the ball
to reach the rim, so the outcome is visible.

Usage:
    python src/analyze_clip.py clip.MOV --out shots.json
    python src/make_label_set.py clip.MOV shots.json --out labelset
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

PRE_S = 0.4          # start this far before release
POST_S = 1.8         # and run this far after, to catch the ball at the rim
STEP = 3             # keep every Nth frame -> 10 fps from 30 fps source
SCALE = 0.42
QUALITY = 72
CROP_TOP = 0.22      # portrait phone video is mostly empty sky up top


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("shots", help="JSON from analyze_clip.py")
    ap.add_argument("--out", default="labelset")
    ap.add_argument("--pre", type=float, default=PRE_S)
    ap.add_argument("--post", type=float, default=POST_S)
    ap.add_argument("--step", type=int, default=STEP)
    ap.add_argument("--scale", type=float, default=SCALE)
    ap.add_argument("--crop-top", type=float, default=CROP_TOP,
                    help="fraction of the frame height to trim off the top")
    args = ap.parse_args()

    try:
        import cv2
    except ImportError:
        sys.exit("Needs opencv-python. pip install -r requirements.txt")

    with open(args.shots) as fh:
        blob = json.load(fh)
    shots = blob.get("shots", [])
    if not shots:
        sys.exit(f"No shots in {args.shots}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out)

    manifest = []
    for n, shot in enumerate(shots, 1):
        t = shot.get("t_release")
        if t is None:
            continue
        lo = max(0, int((t - args.pre) * fps))
        hi = min(total - 1, int((t + args.post) * fps))
        folder = f"shot_{n:04d}"
        os.makedirs(os.path.join(args.out, folder), exist_ok=True)

        names, k = [], 0
        for fi in range(lo, hi + 1, args.step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                continue
            if args.crop_top > 0:
                frame = frame[int(frame.shape[0] * args.crop_top):, :]
            small = cv2.resize(frame, (int(frame.shape[1] * args.scale),
                                       int(frame.shape[0] * args.scale)))
            name = f"f{k:02d}.jpg"
            cv2.imwrite(os.path.join(args.out, folder, name), small,
                        [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
            names.append(f"{folder}/{name}")
            k += 1

        # index of the frame nearest the actual release, for the marker
        rel_k = min(range(len(names)),
                    key=lambda j: abs((lo + j * args.step) / fps - t)) if names else 0
        manifest.append({
            "n": n,
            "t_release": t,
            "release_frame": rel_k,
            "frames": names,
            "measurements": {k2: shot.get(k2) for k2 in
                             ("elbow_height", "release_angle", "hip_angle",
                              "knee_angle", "elbow_angle", "release_height")},
            "outcome": shot.get("outcome"),
        })
        print(f"  shot {n:>3}  t={t:6.2f}s  {len(names)} frames", file=sys.stderr)

    cap.release()

    with open(os.path.join(args.out, "shots.json"), "w") as fh:
        json.dump({
            "video": os.path.basename(args.video),
            "fps": fps,
            "play_fps": round(fps / args.step, 1),
            "source_shots": os.path.basename(args.shots),
            "shots": manifest,
        }, fh, indent=2)

    n_img = sum(len(m["frames"]) for m in manifest)
    size = sum(os.path.getsize(os.path.join(args.out, f))
               for m in manifest for f in m["frames"])
    print(f"\n{len(manifest)} shots, {n_img} frames, {size/1e6:.1f} MB -> {args.out}/")
    print(f"Now open label.html and point it at {args.out}/shots.json")


if __name__ == "__main__":
    main()
