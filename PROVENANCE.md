# Provenance of every reference number

This file exists because the headline claim of this project — "match Stephen Curry's
shooting form" — rests entirely on knowing what Curry's shooting form actually *is*,
in numbers. That turns out to be much weaker ground than it sounds.

**Summary finding: there is no peer-reviewed laboratory measurement of Stephen Curry's
release kinematics in the public literature.** The numbers everyone repeats come from a
2014 television segment whose methodology was never published.

If you present this project to a researcher, lead with this. Knowing the limits of your
own ground truth is the most defensible thing in the repo.

---

## Source register

### `espn_sport_science` — release time, 0.4 s
- **Claim used:** catch-to-release time of approximately 0.40 seconds.
- **Origin:** ESPN *Sport Science* segment, 2014.
- **Confidence:** LOW.
- **Why:** No published methodology, no frame rate stated, no definition of when the
  "catch" starts or the "release" ends, no sample size, no error bars. Secondary sources
  repeating it disagree on the NBA baseline it is compared against (0.54 s vs ~0.60 s),
  which indicates nobody repeating the figure has checked it.
- **What would fix it:** Frame-count a sample of his catch-and-shoot attempts yourself at
  a known frame rate, with a stated release criterion. That is a real, small,
  publishable-shaped measurement contribution and nobody appears to have done it.

### `researchgate_case_study` — elbow 90°, knee 45°
- **Claim used:** elbow ~90° "at shot release"; knee ~45° "during the propulsion phase".
- **Origin:** "Biomechanical Movement Analysis Of Shooting In Basketball In Professional
  Athletes Golden State Warriors: A Case Study Of Stephen Curry" (ResearchGate).
- **Confidence:** LOW–MEDIUM, and **unverified**.
- **Why:** Read from the abstract snippet only. Authors, institution, methods, sample
  size, camera setup, and peer-review status were not verified. Two further problems:
  1. A 90° elbow *at release* is mechanically implausible — the arm is extending into
     release. This most likely describes the **set point**, and the profile encodes it
     that way. That reinterpretation could be wrong.
  2. "Knee angle of approximately 45 degrees" is ambiguous between 45° of **flexion**
     (included angle 135°) and a 45° **included angle** (a very deep squat). The profile
     assumes flexion. **This is a 90-degree unresolved ambiguity in a core reference
     value.**
- **What would fix it:** Obtain and read the full text. Resolve the angle convention.

### `release_angle_secondary` — release angle, 50–55°
- **Claim used:** 52° (profile value).
- **Origin:** Several blogs and coaching sites. One cites "Highnessfsk (2013)" and
  "NBA (2016)"; another reports mean release angles of 48° for Ray Allen and 53° for
  Curry, citing "Science 2011 and 2013". None of these citations resolve to a locatable
  paper.
- **Confidence:** LOW.
- **Why:** Untraceable citations. A separate shot-simulator app quotes 45–48° as the
  standard NBA range, contradicting the 50–55° figure.
- **Cross-check that is NOT corroboration:** Tran & Silverberg (2008) derive ~52° as the
  *physically optimal* free-throw launch angle. The profile uses 52. That two weak,
  unrelated sources landed on the same number is a coincidence, not independent
  confirmation, and must not be reported as agreement.

### Physics anchors (used for context, not as Curry values)
- **Tran & Silverberg (2008):** ~52° launch angle, up to 3 Hz backspin, release from the
  highest practical point. Simulation, not measurement.
- **Hamilton & Reinschmidt (1997):** optimal trajectory near 60° at 7.3 m/s. Theoretical
  model accounting for spin and shooter variability.
- **Note:** These are *ball launch* angles. A side-view camera measures forearm
  orientation, which is a different quantity. Do not conflate them.

---

## Evidence that argues against this project's premise

Reported here because leaving it out would be dishonest.

1. **Release-angle consistency may not matter.** A 2021 study of 12 skilled male shooters
   measured release-angle variability of 1.2–1.3°, found it did not increase with
   distance, and found **no relationship to performance**. The app still reports your
   shot-to-shot variance, but as a descriptive statistic, not a validated driver of
   accuracy.

2. **Optimal mechanics are individual.** Multiple studies conclude release conditions
   should be individualized, because the optimum depends on release height and distance.
   A 6'7" player copying a 6'2" player's set point has no evidentiary support.

3. **Proficiency may look like control, not geometry.** A 2023 markerless motion-capture
   study found proficient shooters moved with *lower* knee and centre-of-mass angular
   velocities — a smoothness finding, not a joint-angle-template finding.

**What this means for the project:** the honest framing is *"how far is this motion from
a set of published reference figures, and how repeatable is it?"* — not *"here is how to
shoot better."* The README states this and the app's UI states it too.

---

## Sources

- [Biomechanical Movement Analysis Of Shooting In Basketball... A Case Study Of Stephen Curry](https://www.researchgate.net/publication/388583656_Biomechanical_Movement_Analysis_Of_Shooting_In_Basketball_In_Professional_Athletes_Golden_State_Warriors_A_Case_Study_Of_Stephen_Curry)
- [Stephen Curry's shot a thing of scientific beauty — SF Chronicle](https://www.sfchronicle.com/warriors/article/Stephen-Curry-s-shot-a-thing-of-scientific-6858446.php)
- [Stephen Curry's shot release: what makes it so fast](https://journal.viton13.com/stephen-curry-shot-release-speed)
- [Stephen Curry Shooting Form: 10-Step Breakdown](https://basketballgem.com/stephen-curry-shooting-form/)
- [Biomechanics of the Basketball Jump Shot](https://hlpe3531biomechanicsbasketball.blogspot.com/)
- [Optimal trajectory for the basketball free throw (Hamilton & Reinschmidt, 1997)](https://pubmed.ncbi.nlm.nih.gov/9386207)
- [Optimal release conditions for the free throw (arXiv physics/0601149)](https://arxiv.org/pdf/physics/0601149)
- [Markerless motion capture of basketball shooting proficiency — Frontiers in Sports and Active Living (2023)](https://frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2023.1208915/pdf)
- [Release variability in skilled shooters — PMC8256521](https://pmc.ncbi.nlm.nih.gov/articles/PMC8256521/)
- [Ball path curvature and in-game free throw shooting proficiency in the NBA (arXiv 2506.13779)](https://arxiv.org/pdf/2506.13779)
