# Does shooting form predict whether the ball goes in?

An experiment on 580 labelled free throws from the
[MLSE / Sport Performance Lab SPL Open Data](https://github.com/mlsedigital/SPL-Open-Data)
release (CC BY-NC-SA 4.0): 5 non-professional shooters, markerless 3D motion capture with
ball tracking.

Reproduce with:

```bash
python src/spl_dataset.py <SPL>/basketball/freethrow/data --out spl_shots.json
python train/train_outcome_model.py spl_shots.json                 # random folds
python train/train_outcome_model.py spl_shots.json --by-shooter    # honest
```

---

## Headline

The same data gives opposite answers depending on how you cross validate it, and the
flattering answer is the wrong one.

| Evaluation | AUC | p | What it means |
|---|---|---|---|
| 5-fold random CV | 0.668 | 0.003 | Looks like a real finding |
| Leave-one-shooter-out | 0.492 | 0.56 | Exactly chance |
| Within one shooter (n=210) | 0.592 | 0.060 | Borderline |

Random folds scatter one shooter's attempts across both the training and test sets. The
model can then identify *who is shooting*, since each person has a characteristic elbow
height and release angle, and because the five shooters have different hit rates, guessing
the shooter predicts the outcome without knowing anything about shooting.

Hold out an entire shooter and the effect vanishes completely. An AUC of 0.492 is very
slightly worse than a coin flip.

The naive number would have been reported as a significant result at p = 0.003. It is an
artifact of the validation scheme.

## What this says about the published findings

Cabarkapa et al. (2022) found elbow height significantly higher on made shots (0.71 vs 0.66,
p = 0.008) across 580 attempts by 29 shooters. This experiment does not contradict that. A
population level difference in means can be real while being useless for predicting an
individual attempt. Those are different claims, and conflating them is easy.

What the leave-one-shooter-out result does say is that a fixed form template does not
transfer between shooters, which is consistent with the biomechanics literature's conclusion
that optimal release conditions are individual and depend on height and limb length.

The within shooter result (AUC 0.592, p = 0.060, n = 210) is the interesting one. It is not
significant, but it is the only configuration that points anywhere, and it points at
personalised models. Predicting *your* makes from *your* form may work where a universal
model cannot.

This is the argument for the tool comparing you against yourself rather than against a
population average.

## Feature extraction cross-check

Features were recomputed from 3D joint positions to match what the browser tool measures
from 2D video. As an independent check, the values land close to the published professional
free throw means:

| Variable | This dataset (P0001 sample) | Published professionals |
|---|---|---|
| Elbow height | 0.70 to 0.73 | 0.701 ± 0.085 |
| Release angle | 55 to 60° | 60.8 ± 6.3° |
| Knee angle | 114 to 116° | 121.5 ± 8.8° |
| Elbow angle | 74 to 81° | 61.9 ± 13.7° |
| Release height | 1.05 to 1.08 | 1.307 ± 0.067 |

Four of five agree within roughly one standard deviation, from a completely different
capture system and population. Release height does not, and the gap is large. The most
likely explanation is a definitional difference, where the paper may measure the ball rather
than the wrist, but this is unresolved and the number should not be trusted until it is.

## Bugs this experiment caught

1. Dribbles were being detected as the shot. The first release detector looked for the
   ball separating from the hand above a low height threshold, which a setup dribble
   satisfies. It reported release heights around 0.77, which is hip level, and a load to
   release time of exactly 0.0 s, because the preparatory and release frames collapsed onto
   the same frame. The detector now finds the ball's global height maximum, since a free
   throw is the only time the ball approaches the 10 ft rim, and walks back from there.
2. The vertical axis is undocumented. The dataset README states units (feet) and that
   the origin is court centre, but never which axis is up. I determined it empirically: Z,
   with the floor at 0. Ankles sit at about 0.27 ft (roughly 8 cm), which is anatomically
   correct for the lateral malleolus, and the ball peaks at 10.7 ft against a 10 ft rim.

## Caveats

- Five shooters is few. Leave-one-shooter-out over 5 groups gives a noisy estimate, with an
  SD of 0.076 across folds.
- P0001 appears in both capture sessions (2024-08-28 at 30 fps, 2025-12-18 at 60 fps).
  Whether that is the same person a year apart is not documented. The within shooter result
  pools both and may carry a session effect.
- All shooters are non-professional, so this says nothing about elite shooting.
- Three trials were dropped because no release could be detected.
- The make rate is 66.6%, so the classes are imbalanced. AUC is used rather than accuracy
  for that reason.
- No causal claim is available from any of this. It is entirely observational.

## Attribution

Data: MLSE / Sport Performance Lab, SPL Open Data,
<https://github.com/mlsedigital/SPL-Open-Data>, licensed CC BY-NC-SA 4.0. Not affiliated
with, or endorsed by, MLSE. The raw data is not redistributed in this repository, and the
loader downloads it.
