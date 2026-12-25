"""
Put your own shots next to 580 labelled free throws and the published
professional means.

Takes an export from the browser tool (or output from analyze_clip.py) and
answers four questions:

  1. Where do you sit, per variable, against 580 real shots and against the
     professional reference? Reported as a percentile, not a verdict.
  2. How repeatable are you, compared with the five shooters in the dataset?
     This is a fair comparison because their spread is measured the same way.
  3. Which variables differ between your makes and your misses, and does each
     one also drift across the recording? A single session confounds fatigue
     with form, so the drift is reported next to the difference.
  4. Does YOUR form predict YOUR makes? The leave-one-shooter-out experiment in
     RESULTS.md showed a universal model does not transfer between shooters,
     and that the only configuration with any signal was within a single
     shooter. This is that test, run on you.

It is written to refuse to overclaim. Below the sample size needed for a
meaningful answer it says so and declines to fit a model.

Usage:
    python src/compare_to_dataset.py shots_1735000000.json --dataset spl_shots.json
    python src/compare_to_dataset.py my.json --dataset spl_shots.json --out report.md
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as stats
import sys

FEATURES = ["elbow_height", "release_angle", "hip_angle",
            "knee_angle", "elbow_angle", "release_height"]
TIER1 = {"elbow_height", "release_angle", "hip_angle"}

LABEL = {
    "elbow_height": "Elbow height",
    "release_angle": "Release angle",
    "hip_angle": "Hip angle",
    "knee_angle": "Knee angle",
    "elbow_angle": "Elbow angle",
    "release_height": "Release height",
}
UNIT = {"elbow_height": "", "release_height": "", "release_angle": "deg",
        "hip_angle": "deg", "knee_angle": "deg", "elbow_angle": "deg"}

# Cabarkapa et al. 2022 (JFMK), free throw, 10 professionals, mean +/- SD.
PUBLISHED = {
    "elbow_height": (0.701, 0.085),
    "release_angle": (60.8, 6.3),
    "hip_angle": (143.9, 8.4),
    "knee_angle": (121.5, 8.8),
    "elbow_angle": (61.9, 13.7),
    "release_height": (1.307, 0.067),
}

MIN_FOR_MODEL = 40          # below this, a within-shooter model is meaningless


def load_shots(path):
    with open(path) as fh:
        blob = json.load(fh)
    rows = blob.get("shots", blob if isinstance(blob, list) else [])
    out = []
    for r in rows:
        keep = {f: r.get(f) for f in FEATURES}
        keep["outcome"] = r.get("outcome")
        keep["participant"] = r.get("participant")
        # Kept so the make/miss section can test for drift across a session.
        keep["t_release"] = r.get("t_release")
        out.append(keep)
    return out


def finite(rows, feat):
    return [r[feat] for r in rows
            if isinstance(r.get(feat), (int, float)) and math.isfinite(r[feat])]


def percentile_of(value, population):
    if not population:
        return None
    below = sum(1 for v in population if v < value)
    return 100.0 * below / len(population)


def ordinal(n):
    n = int(round(n))
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def fmt(v, feat, dp=None):
    if v is None or not math.isfinite(v):
        return "--"
    dp = dp if dp is not None else (3 if UNIT[feat] == "" else 1)
    return f"{v:.{dp}f}"


# --------------------------------------------------------------------------

def section_position(mine, data, lines):
    lines.append("## Where you sit\n")
    lines.append("| Variable | You (mean ± SD) | 580 shots | Professionals | Your percentile |")
    lines.append("|---|---|---|---|---|")
    for f in FEATURES:
        mv = finite(mine, f)
        dv = finite(data, f)
        if not mv:
            lines.append(f"| {LABEL[f]}{' *' if f in TIER1 else ''} | not measured | | | |")
            continue
        m = stats.mean(mv)
        sd = stats.stdev(mv) if len(mv) > 1 else float("nan")
        pub_m, pub_sd = PUBLISHED[f]
        pct = percentile_of(m, dv)
        d_m = stats.mean(dv) if dv else float("nan")
        d_sd = stats.stdev(dv) if len(dv) > 1 else float("nan")
        lines.append(
            f"| {LABEL[f]}{' *' if f in TIER1 else ''} "
            f"| {fmt(m,f)} ± {fmt(sd,f)} "
            f"| {fmt(d_m,f)} ± {fmt(d_sd,f)} "
            f"| {fmt(pub_m,f)} ± {fmt(pub_sd,f)} "
            f"| {'--' if pct is None else ordinal(pct)} |")
    lines.append("\n`*` = significantly separated made from missed shots in "
                 "Cabarkapa et al. 2022. The others did not.\n")
    lines.append("A percentile is a position, not a grade. The leave-one-shooter-out "
                 "experiment found that matching the population does not predict whether "
                 "*your* shot goes in.\n")


def section_consistency(mine, data, lines):
    lines.append("## How repeatable you are\n")
    by_person = {}
    for r in data:
        by_person.setdefault(r.get("participant") or "?", []).append(r)
    if len(by_person) < 2:
        lines.append("_Dataset has no per-shooter grouping; skipping._\n")
        return
    lines.append("Shot-to-shot standard deviation. Lower means you repeat yourself more "
                 "closely. Measured the same way for everyone.\n")
    people = sorted(by_person)
    lines.append("| Variable | You | " + " | ".join(people) + " |")
    lines.append("|---" * (len(people) + 2) + "|")
    for f in FEATURES:
        mv = finite(mine, f)
        if len(mv) < 3:
            continue
        cells = []
        for p in people:
            pv = finite(by_person[p], f)
            cells.append(fmt(stats.stdev(pv), f) if len(pv) > 1 else "--")
        lines.append(f"| {LABEL[f]} | **{fmt(stats.stdev(mv), f)}** | " + " | ".join(cells) + " |")
    lines.append("\nNote: a 2021 study of skilled shooters found release-angle variability "
                 "had **no** relationship to shooting performance. Low spread here is "
                 "descriptive, not proof of anything.\n")


def _pearson(xs, ys):
    """Correlation coefficient. Stdlib only, so this runs without scipy."""
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = stats.mean(xs), stats.mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def _perm_p(a, b, n_perm, seed):
    """Two-sided permutation test on the difference of means.

    No distributional assumption, which matters at n ~ 20: it asks how often a
    random relabelling of the same numbers produces a gap this big.
    """
    import random
    obs = abs(stats.mean(a) - stats.mean(b))
    pool = list(a) + list(b)
    k = len(a)
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if abs(stats.mean(pool[:k]) - stats.mean(pool[k:])) >= obs:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def section_makes_vs_misses(mine, lines, seed=0, permutations=10000):
    """Per-variable make-vs-miss comparison, with the session-drift confound.

    Deliberately separate from the model section: this is descriptive and runs
    at any sample size, where the model refuses below MIN_FOR_MODEL. It reports
    six comparisons, so a single p = 0.04 among them is roughly what chance
    produces; the drift column is there because a single recording session
    confounds fatigue with form.
    """
    lines.append("## What separates your makes from your misses\n")
    labelled = [r for r in mine if r.get("outcome")]
    makes = [r for r in labelled if r["outcome"] == "make"]
    misses = [r for r in labelled if r["outcome"] != "make"]
    if len(makes) < 3 or len(misses) < 3:
        lines.append(f"_Need at least 3 of each; have {len(makes)} made and "
                     f"{len(misses)} missed._\n")
        return

    kinds = {}
    for r in misses:
        kinds[r["outcome"]] = kinds.get(r["outcome"], 0) + 1
    if kinds:
        spread = ", ".join(f"{v} {k}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]))
        lines.append(f"Made **{len(makes)}** of **{len(labelled)}**. Misses: {spread}.\n")
        if len(kinds) == 1:
            lines.append(f"Every miss went the same way (**{next(iter(kinds))}**). One "
                         "failure mode is easier to diagnose than a scatter, and it tells "
                         "you which direction to look in below.\n")

    times = [r.get("t_release") for r in labelled]
    have_t = all(isinstance(t, (int, float)) and math.isfinite(t) for t in times)

    lines.append("| Variable | Made | Missed | Difference | p (permutation) | Drifts over session |")
    lines.append("|---|---|---|---|---|---|")
    for f in FEATURES:
        a = finite(makes, f)
        b = finite(misses, f)
        if len(a) < 3 or len(b) < 3:
            continue
        p = _perm_p(a, b, permutations, seed)
        drift = "--"
        if have_t:
            pairs = [(r["t_release"], r[f]) for r in labelled
                     if isinstance(r.get(f), (int, float)) and math.isfinite(r[f])]
            rho = _pearson([p[0] for p in pairs], [p[1] for p in pairs])
            if math.isfinite(rho):
                drift = f"**r = {rho:+.2f}**" if abs(rho) > 0.5 else f"r = {rho:+.2f}"
        lines.append(
            f"| {LABEL[f]}{' *' if f in TIER1 else ''} "
            f"| {fmt(stats.mean(a), f)} ± {fmt(stats.stdev(a), f)} "
            f"| {fmt(stats.mean(b), f)} ± {fmt(stats.stdev(b), f)} "
            f"| {stats.mean(a) - stats.mean(b):+.3f} "
            f"| {p:.4f} "
            f"| {drift} |")

    lines.append(f"\nSix comparisons on {len(labelled)} shots. At that count one p below "
                 "0.05 is roughly what chance alone produces, so treat a single small "
                 "number as a lead to re-test, not a finding.\n")
    if have_t:
        lines.append("The last column is how strongly a variable drifts across the "
                     "recording. If a variable drifts **and** your make rate drifts, the "
                     "make/miss gap may be fatigue rather than form — bolded whenever "
                     "|r| > 0.5. The fix is to record across separate sessions.\n")
        half = len(labelled) // 2
        order = sorted(labelled, key=lambda r: r["t_release"])
        early = sum(1 for r in order[:half] if r["outcome"] == "make") / half
        late = sum(1 for r in order[half:] if r["outcome"] == "make") / (len(order) - half)
        lines.append(f"Your make rate: **{early:.0%}** over the first half of the "
                     f"recording, **{late:.0%}** over the second.\n")


def section_personal_model(mine, lines, seed=0, permutations=1000):
    lines.append("## Does your form predict your makes?\n")
    labelled = [r for r in mine if r.get("outcome")]
    usable = [r for r in labelled
              if all(isinstance(r.get(f), (int, float)) and math.isfinite(r[f])
                     for f in FEATURES)]
    makes = sum(1 for r in usable if r["outcome"] == "make")

    lines.append(f"Labelled shots: **{len(labelled)}**  ·  "
                 f"complete measurements: **{len(usable)}**  ·  made: **{makes}**\n")

    if len(usable) < MIN_FOR_MODEL:
        lines.append(
            f"> **Not enough data to answer.** A within-shooter model needs at least "
            f"{MIN_FOR_MODEL} fully measured, labelled shots before the result means "
            f"anything, and really wants 150+. You have {len(usable)}.\n>\n"
            f"> For scale: on 210 shots from one shooter in the public dataset the result "
            f"was AUC 0.592 at p = 0.060 — suggestive and still not significant. Below "
            f"{MIN_FOR_MODEL} the confidence interval is wider than the effect.\n")
        return
    if makes < 5 or len(usable) - makes < 5:
        lines.append("> **Too lopsided to answer.** Need at least 5 makes and 5 misses.\n")
        return

    try:
        import numpy as np
        from sklearn.dummy import DummyClassifier
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score, permutation_test_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        lines.append("_scikit-learn not installed; skipping. `pip install -r requirements.txt`_\n")
        return

    X = np.array([[r[f] for f in FEATURES] for r in usable], dtype=float)
    y = np.array([1 if r["outcome"] == "make" else 0 for r in usable])
    folds = min(5, makes, len(y) - makes)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    lines.append(f"{folds}-fold cross-validation on your shots, metric = ROC AUC "
                 "(0.5 = coin flip).\n")
    lines.append("| Model | AUC |")
    lines.append("|---|---|")
    for name, model in [
        ("baseline (always guess the common one)", DummyClassifier(strategy="prior")),
        ("logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        ("gradient boosting", GradientBoostingClassifier(random_state=seed)),
    ]:
        sc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
        lines.append(f"| {name} | {sc.mean():.3f} ± {sc.std():.3f} |")

    score, _, p = permutation_test_score(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        X, y, cv=cv, scoring="roc_auc", n_permutations=permutations, random_state=seed)
    lines.append(f"\nPermutation test ({permutations} shuffles): observed **{score:.3f}**, "
                 f"p = **{p:.4f}**\n")

    if p > 0.05:
        lines.append("**No detectable link between your form and your makes.** That is a "
                     "real result, and the expected one — hold out a whole shooter in the "
                     "public data and the signal disappears entirely (AUC 0.492). Report "
                     "it as a null, not as a failure.\n")
    else:
        lines.append("**Your form does predict your makes above chance.** Before believing "
                     "it: were the shots collected in one session? Streaks and fatigue "
                     "create signal that has nothing to do with form. Re-run with a "
                     "held-out session before making the claim.\n")

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
    lines.append("\nStandardised coefficients (full fit, not cross-validated — unstable at "
                 "this sample size, do not read a causal story into the signs):\n")
    for f, c in sorted(zip(FEATURES, clf[-1].coef_[0]), key=lambda kv: -abs(kv[1])):
        lines.append(f"- `{f}`{' *' if f in TIER1 else ''}: {c:+.3f}")
    lines.append("")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shots", help="your export from the browser tool")
    ap.add_argument("--dataset", default="spl_shots.json",
                    help="output of src/spl_dataset.py")
    ap.add_argument("--out", default=None, help="write the report to this markdown file")
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    mine = load_shots(args.shots)
    if not mine:
        sys.exit(f"No shots found in {args.shots}")
    try:
        data = load_shots(args.dataset)
    except FileNotFoundError:
        sys.exit(f"Dataset not found: {args.dataset}\n"
                 f"Build it first:\n"
                 f"  python src/spl_dataset.py <SPL>/basketball/freethrow/data "
                 f"--out {args.dataset}")

    lines = [f"# Your shots vs 580 labelled free throws\n",
             f"Your shots: **{len(mine)}**  ·  reference dataset: **{len(data)}** "
             f"(MLSE SPL Open Data, CC BY-NC-SA 4.0)\n"]

    no_height = len(finite(mine, "elbow_height")) == 0
    if no_height:
        lines.append("> **Warning: no elbow height recorded.** The tool never got a "
                     "standing height reference, so the strongest variable is missing. "
                     "Stand upright with head and feet both in frame before shooting.\n")

    section_position(mine, data, lines)
    section_consistency(mine, data, lines)
    section_makes_vs_misses(mine, lines, args.seed, max(args.permutations, 10000))
    section_personal_model(mine, lines, args.seed, args.permutations)

    lines.append("---\n")
    lines.append("Reference data: MLSE / Sport Performance Lab SPL Open Data, "
                 "<https://github.com/mlsedigital/SPL-Open-Data>, CC BY-NC-SA 4.0. "
                 "Published means: Cabarkapa et al. (2022), *J Funct Morphol Kinesiol* "
                 "7(4):78. See RESULTS.md for the leave-one-shooter-out experiment.\n")

    report = "\n".join(lines)
    print(report)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(report)
        print(f"\nwrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
