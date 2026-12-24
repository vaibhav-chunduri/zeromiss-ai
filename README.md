# Shooting Form Analyzer

Point a camera at yourself, shoot, and get your joint angles measured frame by frame and
compared against a reference profile built from published figures on Stephen Curry's shot.

Runs entirely in the browser. No install, no server, no upload — the video never leaves
your machine.

```
open index.html
```

That's the whole setup. Stand side-on to the camera, shooting shoulder nearest the lens,
whole body in frame, and shoot.

---

## What this actually does, stated honestly

It measures five things per shot and reports how far each sits from a reference value:

| Metric | How it is found |
|---|---|
| Elbow angle at set point | Most-folded elbow between load and release |
| Elbow angle at release | Elbow angle at the apex of the hand path |
| Knee angle at deepest load | Minimum knee angle in the 2.5 s before release |
| Load → release time | Deepest knee flexion to release |
| Forearm angle at release | Elbow→wrist vector against horizontal |

**What it does not do, and cannot:**

- **It cannot see the ball.** There is no make/miss detection, no arc measurement, no
  entry angle. "Forearm angle at release" is a *proxy* for launch angle and is not the
  same quantity.
- **It cannot tell you whether a shot was good.** Being within tolerance of the reference
  profile means you match a set of published numbers. It does not mean the shot goes in.
  Nothing in this repo validates that matching Curry improves anyone's shooting, because
  no such evidence exists.
- **It is 2D.** One camera cannot see shoulder rotation, hand position on the ball, or
  anything out of the camera plane. Turn 20° away from side-on and the angles degrade.
- **It is not coaching advice and not medical advice.**

## The uncomfortable finding at the centre of this project

The project's premise is "match Curry's form." Delivering that requires knowing what
Curry's form *is*, numerically. It turns out nobody has rigorously published it.

- The famous **0.4-second release** traces to a 2014 ESPN *Sport Science* television
  segment. No methodology, no frame rate, no definition of catch or release, no error bars.
  Sources repeating it cannot even agree on the NBA baseline (0.54 s vs ~0.60 s).
- The **50–55° release angle** is cited to sources ("Highnessfsk 2013", "Science 2011")
  that do not resolve to locatable papers. A separate tool quotes 45–48° as the NBA norm,
  contradicting it.
- The one academic case study reports a **90° elbow "at release"** — mechanically
  implausible, since the arm is extending into release. This repo reinterprets it as the
  set point, which may be wrong — and a **"45° knee angle"** that is ambiguous between 45°
  of flexion and a 45° included angle. **That is a 90-degree unresolved ambiguity in a
  core reference value.**
- The elbow-at-release target of 165° **was not measured by anyone.** It is a mechanical
  guess, labelled as such in the profile.

Every number and its confidence level is in [`PROVENANCE.md`](PROVENANCE.md).

There is also published evidence cutting against the premise itself:

1. A 2021 study of 12 skilled shooters measured release-angle variability of 1.2–1.3° and
   found **no relationship to performance**.
2. Multiple studies conclude optimal release conditions are **shooter-specific**, depending
   on release height and distance. A 6'7" player copying a 6'2" player's set point has no
   evidentiary support.
3. A 2023 markerless motion-capture study found proficient shooters moved with *lower*
   angular velocities — a smoothness finding, not a joint-angle-template finding.

**This is the most interesting thing in the repo.** If you present this project, lead with
it. "I tried to build a Curry-matching tool and discovered the reference data doesn't
rigorously exist" is a better conversation with a researcher than any accuracy number.

---

## Repo layout

```
index.html                     The tool. Open it. Needs nothing installed.
reference/curry_profile.json   Reference values, each tagged with its source and confidence
PROVENANCE.md                  Where every number came from, and why to distrust it
src/formlib.py                 Geometry + shot segmentation (mirrors index.html)
src/analyze_clip.py            Recorded video file -> per-shot measurements
train/train_outcome_model.py   The experiment: does form predict outcome?
tests/test_formlib.py          Known-answer tests for the geometry and segmentation
```

### Verification status

The geometry and segmentation rules were tested against known-answer cases and a synthetic
shot — 9 geometry cases and 8 segmentation cases, all passing in the JavaScript
implementation. **One real bug was caught this way:** the set point was originally defined
as "the frame where the wrist passes shoulder height," which reads the elbow mid-extension
and reported 116° where the true set point was 90°. It is now defined as the most-folded
elbow between load and release.

**The Python files have never been executed.** The machine they were written on had no
working interpreter (`/usr/bin/python3` was an Xcode stub). The test suite is a port of the
verified JavaScript cases. Run it first:

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

If anything fails, the Python port drifted from the verified JS — trust the tests, not the
library.

---

## Processing recorded video

```bash
mkdir -p models
curl -L -o models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task

python src/analyze_clip.py yourclip.mp4 --hand right --out shots.json --overlay annotated.mp4
```

Use footage you recorded yourself. Do not point this at scraped broadcast footage: beyond
the copyright problem, broadcast video is the worst possible input for 2D pose — moving
cameras, zoom changes, defenders occluding the shooter, and compression artifacts.

Shoot at **60 fps or higher**. At 30 fps the release frame is localised to ±33 ms, which is
8% of the entire 0.4 s reference window.

## The experiment

The tool compares you to a profile. Nothing validates that the profile matters. That is
what `train/train_outcome_model.py` is for:

```bash
python train/train_outcome_model.py shots.json
```

Export shots from the browser tool, label each `outcome` by hand
(`make` / `short` / `long` / `left` / `right`), then run it. It fits a majority-class
baseline, logistic regression, and gradient boosting under stratified cross-validation,
then runs a 1,000-shuffle permutation test.

It is written to return an honest null. Below n=100 it prints an underpowered warning
before any result, and if p > 0.05 it says so plainly rather than hunting for a flattering
slice. **A well-measured null is a real result here** — and given the individualization
literature, it is the likely one.

Label miss *direction*, not just make/miss. Binary outcome is extremely noisy — a
mechanically fine shot misses all the time — whereas "my misses are short" is both more
informative statistically and more actionable.

## What would make this real research

The tool as it stands is a measurement instrument. To make it a study:

1. **Measure Curry's release yourself.** Frame-count a sample of his attempts at a known
   frame rate with a stated release criterion, and publish the methodology. Nobody appears
   to have done this. It is small, tractable, and would replace the weakest part of this
   repo with a real number.
2. **Resolve the 90° knee ambiguity** by obtaining the full text of the case study.
3. **Collect 300+ labelled shots** across several shooters and test whether deviation from
   the reference profile predicts outcome at all.
4. **Test the camera-angle sensitivity** — film the same shots from two angles and quantify
   how much the measurements move. This is the main threat to every number the tool prints.
5. **Test cross-subject transfer.** If a model trained on four shooters fails on a fifth,
   that is direct evidence against universal form templates, and the most interesting
   result available from this setup.

## Privacy and consent

Everything runs locally; there is no upload path. If you record anyone else, get their
consent, and keep footage out of git — `data/`, `*.mp4`, and `*.mov` are already ignored.

## Sources

See [`PROVENANCE.md`](PROVENANCE.md) for the full register with per-number confidence
ratings. Pose estimation uses Google's pretrained
[MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker);
that model is infrastructure here, not a contribution of this project.
