<img src="docs/logo.svg" width="64" alt="" />

# ZeroMiss AI

Measures basketball shooting mechanics from a single side-on camera and scores them against
values published in peer-reviewed biomechanics research. Joints turn green, amber or red in
real time, and the panel tells you which thing to fix first.

Runs entirely in your browser. No upload, no server, no account — the video never leaves the
machine.

**[Try it live](https://vaibhav-chunduri.github.io/zeromiss-ai/)** — needs a webcam; nothing is uploaded.

![The interface: live measurements against published reference values, and a ranked list of
what to change](docs/interface.png)

---

## Run it

Browsers only allow camera access over `https` or `localhost`, so opening the file directly
will not work. Two commands:

```bash
cd shot-lab
python3 -m http.server 8000
```

Then open **http://localhost:8000** and click *Start camera*.

Stand side-on with your shooting shoulder nearest the lens, **whole body in frame — head and
feet both visible**. Stand upright for a moment before your first shot: that fixes the floor
and your standing height, which elbow height is measured against. Then shoot.

After each shot a bar appears asking where the ball went — **Made / Short / Long / Left /
Right / Rimmed out**. One tap. Those labels are the entire dataset for the model below; an
unlabelled shot cannot be trained on. Hit **Export** when you are done to download them.

---

## What it measures, and which measurements actually matter

Six variables, taken from two studies that used **the same method this tool uses** — a single
2D camera placed side-on.

| Variable | When | Predicts whether the shot goes in? |
|---|---|---|
| **Elbow height** | deepest dip | **Yes** — p = 0.008 (2pt), p = 0.011 (3pt) |
| **Release angle** | release | **Yes** — p = 0.002 (3pt) |
| **Hip angle** | deepest dip | **Yes** — p = 0.037 (3pt) |
| Knee angle | deepest dip | No — p = 0.57 |
| Elbow angle | deepest dip | No — p = 0.60 |
| Release height | release | Not tested |

That table is the point of the project.

A study of **580 shot attempts** compared the mechanics of made shots against missed ones.
The variables coaches spend the most time on — *knee bend*, *elbow angle* — showed **no
significant difference between makes and misses.** How high the elbow sat at the start of the
shot did, and it was the strongest discriminator measured.

So the tool separates the two. Outcome-linked variables are flagged `PREDICTS OUTCOME` and
are always listed first in the feedback. The others are shown in grey: matching them makes
you resemble a professional in that measurement, which is not the same as making the shot.

A second finding worth knowing: the professionals in these studies shoot with an elbow angle
near **60°**, not the 90° that is universally coached.

## Scoring

Green / amber / red are not arbitrary thresholds. Each variable is scored as a z-score against
the published standard deviation for professional players:

- **green** — within 1 SD of the reference (where roughly two thirds of measured players sit)
- **amber** — 1 to 2 SD away
- **red** — more than 2 SD away

Targets come from the **free throw**, the most standardised shot in the literature: fixed
distance, no defender, no movement into the shot. (`reference/shooting_reference.json` also
carries two- and three-point values, and `src/formlib.py` still accepts a `--shot-type`
argument, but the browser tool deliberately exposes one reference so the feedback stays
simple.)

---

## What this tool can't tell you

Reported here because leaving it out would be dishonest.

- **Matching these numbers has never been shown to improve anyone's shooting.** The studies
  behind the reference values are cross-sectional: they describe what measured players look
  like, not what happens if you change your form toward them.
- **Release-angle consistency may not matter.** A 2021 study of 12 skilled shooters measured
  release-angle variability of 1.2–1.3°, found it did not increase with distance, and found
  no relationship to performance. The tool reports your shot-to-shot spread as a descriptive
  statistic, not a validated driver of accuracy.
- **Optimal mechanics are individual.** Several papers conclude release conditions should be
  individualised, because the optimum depends on release height and shooting distance.
  Copying another player's geometry has no evidentiary support.
- **Proficiency may be control rather than geometry.** A 2023 markerless motion-capture study
  found proficient shooters moved with *lower* knee and centre-of-mass angular velocities —
  a smoothness finding, not a joint-angle-template one.
- **The angle convention in the source papers is unresolved.** Neither states whether its
  angles are included angles (180° = straight) or flexion. This tool assumes included; if
  that is wrong, the elbow and knee comparisons invert. Flagged in
  `reference/shooting_reference.json`.
- **A webcam is a noisier instrument** than the calibrated 120 fps cameras used in the source
  studies. Treat small differences as noise.

The honest framing is *"how far is this motion from a set of published reference figures, and
how repeatable is it?"* — not *"here is how to shoot better."*

---

## Repo layout

```
index.html                        The tool. Serve on localhost, open, shoot.
reference/shooting_reference.json Reference values; every number tagged with source + tier
src/formlib.py                    Geometry, segmentation, scoring (mirrors index.html)
src/analyze_clip.py               Recorded video file → per-shot measurements
src/spl_dataset.py                Loads the MLSE SPL open dataset into the same features
src/compare_to_dataset.py         Your shots vs the 580, plus a personal model
src/make_label_set.py             Cuts a clip into per-shot frame sequences
label.html                        Replays each shot so you can label it
train/train_outcome_model.py      The experiment: does form predict make/miss?
tests/test_formlib.py             48 known-answer tests
RESULTS.md                        The experiment and what it found
```

## Verification

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -v        # 48 passed
```

Tested on Python 3.9.6 / mediapipe 1.5.0 / scikit-learn 1.6.1.

Beyond unit tests: `analyze_clip.py` runs end to end on a real video file, and
`train_outcome_model.py` was checked against a **null control** (random labels → AUC 0.52,
p = 0.38, correctly reports no signal) and a **positive control** (outcome generated from
elbow height → correctly recovers `elbow_height` as the dominant coefficient at +1.73).

**Not verified: no footage of a real person shooting has been through this pipeline.**
Everything downstream of pose estimation is tested with mock landmarks and a synthetic shot,
but whether the release detector fires reliably on human motion is unproven, and its
thresholds are untuned guesses.

### Bugs the testing caught

1. **The height reference collapsed on real footage.** `standing_reference` took the
   *maximum* apparent height among upright frames, on the reasoning that the tallest frame
   must be the most upright. True in principle, catastrophic in practice: maximum is the
   most outlier-sensitive statistic available, and MediaPipe extrapolates joints that leave
   the picture. On a real clip with the feet near the bottom edge it chose 1631 px for a
   shooter who measured 641 px, so every height ratio came out 2.5x too small — release
   height read 0.45, hip level, instead of ~1.17. Now the median of qualifying frames.
   Only running real video exposed this; every synthetic test passed.
2. **Two shots close together shared a preparatory frame.** The 2.5 s lookback reached back
   past the previous release, so shots 1.8 s apart reported byte-identical knee, hip and
   elbow values. The window is now bounded by the prior release.
3. **No anatomical sanity check.** A detection where the shooter was half out of frame
   reported an elbow *above the head* at the set (0.70 is normal; it read 1.55). Shots
   outside anatomical bounds are now rejected with the reason stated, rather than entering
   the dataset.
4. **Standing height was being measured mid-crouch.** Elbow height is defined against the
   floor and the shooter's standing height. Both were read from the preparatory frame — the
   bottom of the dip, where the head is low. That under-measures height and therefore
   *inflates* every height ratio, including elbow height, the strongest predictor in the
   study. On the synthetic shot it reported 0.80 where the truth was 0.701, over a full
   standard deviation of error. The floor and height are now sampled only from frames where
   the shooter stands upright with head and feet visible, and the *tallest* such frame is
   used, since apparent height shrinks as soon as a dip begins.
5. **Visibility gate would have disabled the tool entirely.** MediaPipe's Tasks API often
   leaves `visibility` unpopulated at `0.0`, unlike the legacy Solutions API. A
   `visibility > 0.5` gate then marks every frame unusable, so the tool detects zero shots
   forever and reports no error. Absent or non-positive visibility now reads as "unknown,
   assume visible".
6. **Set point was wrong by ~25°** in an earlier design — defined as "wrist passes shoulder
   height", which reads the elbow mid-extension.
7. **Aspect-ratio skew.** MediaPipe normalises x by width and y by height, so angles must be
   computed in pixel space. `test_aspect_ratio_is_corrected` guards it.
8. **Camera silently unavailable on `file://`.** Now detected up front with the fix shown
   in the UI instead of a null-reference error.

---

## The experiment — and its result

**Already run, on 580 labelled shots.** See [`RESULTS.md`](RESULTS.md) for the full write-up.

Using the [MLSE / Sport Performance Lab open dataset](https://github.com/mlsedigital/SPL-Open-Data)
(580 free throws, 5 shooters, 3D motion capture, every shot labelled made or missed), a model
was trained to predict the outcome from the same six variables this tool measures:

| Evaluation | AUC | p |
|---|---|---|
| 5-fold random CV | 0.668 | 0.003 |
| **Leave-one-shooter-out** | **0.492** | **0.56** |
| Within one shooter (n=210) | 0.592 | 0.060 |

Random folds say the form features predict outcome at p = 0.003. **That result is an
artifact.** Random folds put the same shooter in both training and test sets, so the model
learns *who is shooting* — people have characteristic elbow heights, and the five shooters
have different hit rates. Hold out an entire shooter and the signal disappears: AUC 0.492,
marginally worse than a coin flip.

The only configuration pointing anywhere is within a single shooter (0.592, p = 0.060, not
significant). That is the argument for a tool that compares you to **yourself** rather than
to a universal template, and it is consistent with the biomechanics literature's finding
that optimal release conditions are individual.

### Labelling a recorded clip

The browser tool labels shots live, one tap each. For footage already recorded, `label.html`
replays each detected shot so you can label it afterwards:

```bash
python src/analyze_clip.py yourclip.MOV --out my_shots.json
python src/make_label_set.py yourclip.MOV my_shots.json --out labelset
python3 -m http.server 8000      # then open http://localhost:8000/label.html
```

Each shot plays as a short loop starting just before release and running long enough for the
ball to reach the rim. Number keys 1–6 label it and advance; `0` skips. Download
`labelled_shots.json` when done.

It uses extracted JPEG frames rather than the video itself, deliberately: iPhone `.MOV` is
HEVC, which Safari plays and Chrome often will not, and transcoding needs tooling that may
not be installed. Frames play everywhere and load instantly.

### Comparing your own shots against it

Once you have exported shots from the tool:

```bash
# one-off: build the reference dataset
git clone --depth 1 https://github.com/mlsedigital/SPL-Open-Data.git
python src/spl_dataset.py SPL-Open-Data/basketball/freethrow/data --out spl_shots.json

# then, for each export
python src/compare_to_dataset.py ~/Downloads/shots_*.json --dataset spl_shots.json --out me.md
```

It reports where you sit against all 580 shots and the professional means, how repeatable
you are next to each of the five shooters, and — once you have 40+ labelled shots — whether
*your* form predicts *your* makes. Below that threshold it declines to fit a model and says
why, rather than producing a number that cannot mean anything.

To run the raw experiment on your own shots:

```bash
.venv/bin/python train/train_outcome_model.py shots.json
```

Label each shot in the tool as you go, hit Export, then run this on the downloaded file. It fits a majority-class baseline, logistic regression and
gradient boosting under stratified cross-validation, then runs a 1,000-shuffle permutation
test.

It is written to return an honest null. Below n = 100 it prints an underpowered warning
before any result, and if p > 0.05 it says so plainly. **A well-measured null is a real
result**, and given the individualization literature it is a likely one.

Label miss *direction*, not just make/miss — binary outcome is very noisy, and "my misses are
short" is both more informative and more actionable.

## Limits

- **The angle convention is inferred, not quoted.** Neither source paper states whether its
  angles are included angles (180° = straight) or flexion. "Internal angle" conventionally
  means included, but if that reading is wrong, every elbow and knee comparison inverts.
  Resolving this with the authors is the single highest-value fix available.
- **The instrument is worse than the reference instrument.** The published values come from a
  calibrated camera at 120 fps, 10 m away, perpendicular to the shooting plane. A webcam a few
  metres away at 30–60 fps is substantially noisier, and no error budget comparing the two has
  been established.
- **Populations are blended.** Paper 1's shooters were professionals, Paper 2's were
  recreational. Mixing their numbers is a real weakness.
- **2D only.** One camera cannot see shoulder rotation, hand placement, or anything out of the
  camera plane. Turning ~20° off side-on degrades every angle.
- **No causal claim is available.** Every finding here is cross-sectional. No study has shown
  that *changing* your form toward these values improves your shooting.
- Not coaching advice. Not medical advice.

## Sources

- Cabarkapa et al. (2022). *Impact of Distance and Proficiency on Shooting Kinematics in
  Professional Male Basketball Players.* J Funct Morphol Kinesiol 7(4):78.
  [doi:10.3390/jfmk7040078](https://doi.org/10.3390/jfmk7040078) — 10 professionals, 150
  attempts, 2D sagittal video at 120 fps.
- Cabarkapa et al. (2022). *Differences in Biomechanical Characteristics between Made and
  Missed Jump Shots in Male Basketball Players.* Biomechanics 2(3):352–360.
  [doi:10.3390/biomechanics2030028](https://doi.org/10.3390/biomechanics2030028) — 29 players,
  580 attempts, made-vs-missed.

Full per-number provenance, including every caveat and the unresolved angle convention, is in
[`reference/shooting_reference.json`](reference/shooting_reference.json).

Pose estimation uses Google's pretrained
[MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).
That model is infrastructure, not a contribution of this project.

Built with assistance from Claude (Anthropic). All reference values were traced to their
original sources and checked by hand; the limitations above are stated because they are real,
not as boilerplate.

## License

Code: [MIT](LICENSE). The SPL Open Data (CC BY-NC-SA 4.0, with additional commercial
restrictions) and the MediaPipe model weights (Apache 2.0) are third-party material and are
not redistributed here — see [`LICENSE`](LICENSE) for the full breakdown.
