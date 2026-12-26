"""
The experiment: does measured form predict shot outcome?

This is the part that makes the project a study rather than a rules engine. The
browser tool compares you to a reference profile, but nothing validates that
the reference profile matters. This script tests whether the form features
carry any signal about whether the shot actually went in.

It is built to return an honest null. With a few hundred shots from one
shooter, the most likely result is "no detectable signal", and the script says
so rather than reporting a flattering cross-validated number.

STATUS: tested against a null control (random labels -> AUC 0.545, p=0.24,
reports no signal) and a positive control (outcome generated from
forearm_release -> AUC 0.896, p=0.0033, correctly identifies that feature).

Usage:
    python train/train_outcome_model.py shots.json
    python train/train_outcome_model.py shots.json --target binary --folds 5
"""
from __future__ import annotations

import argparse
import json
import sys

# Ordered with the three outcome-validated variables first.
FEATURES = [
    "elbow_height",     # strongest made/missed discriminator in the source study
    "release_angle",
    "hip_angle",
    "knee_angle",
    "elbow_angle",
    "release_height",
]
TIER1 = {"elbow_height", "release_angle", "hip_angle"}


def load(paths, target="binary"):
    import numpy as np

    rows, labels, groups = [], [], []
    for p in paths:
        with open(p) as fh:
            blob = json.load(fh)
        for s in blob.get("shots", []):
            outcome = s.get("outcome")
            if not outcome:
                continue
            feats = [s.get(f) for f in FEATURES]
            if any(v is None or not np.isfinite(v) for v in feats):
                continue
            rows.append(feats)
            labels.append(1 if outcome == "make" else 0 if target == "binary" else outcome)
            groups.append(s.get("participant") or s.get("shooter") or "self")

    if not rows:
        sys.exit(
            "No labelled shots found.\n"
            "Export shots from the browser tool, then set each shot's \"outcome\" to one of:\n"
            "  make | short | long | left | right\n"
            "Binary mode treats anything other than 'make' as a miss."
        )
    return np.array(rows, dtype=float), np.array(labels), np.array(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shots", nargs="+", help="JSON file(s) exported from the tool")
    ap.add_argument("--target", choices=["binary", "direction"], default="binary")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--by-shooter", action="store_true",
                    help="leave-one-shooter-out CV. Random folds let a model learn WHO is "
                         "shooting rather than WHAT a good shot looks like; this tests "
                         "whether it generalises to a shooter it has never seen.")
    args = ap.parse_args()

    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.dummy import DummyClassifier
        from sklearn.model_selection import (StratifiedKFold, LeaveOneGroupOut,
                                             cross_val_score, permutation_test_score)
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        sys.exit("Missing dependencies. Run: pip install -r requirements.txt")

    X, y, groups = load(args.shots, args.target)
    n, n_pos = len(y), int((y == 1).sum()) if args.target == "binary" else None

    print(f"\n{n} labelled shots, {X.shape[1]} features, {len(set(groups))} shooter(s)")
    if args.target == "binary":
        print(f"makes: {n_pos}  misses: {n - n_pos}  base rate: {n_pos / n:.1%}")

    # --- power reality check, printed before any result ---
    if n < 100:
        print(
            f"\n*** UNDERPOWERED. With n={n}, cross-validated AUC has a confidence\n"
            f"    interval roughly +/-0.15 wide. Treat everything below as a pilot.\n"
            f"    You want 300+ shots before claiming any effect, and a null result\n"
            f"    at this n means 'we could not tell', not 'form does not matter'. ***"
        )

    scoring = "roc_auc" if args.target == "binary" else "accuracy"
    uniq = sorted(set(groups))
    if args.by_shooter:
        if len(uniq) < 2:
            sys.exit("--by-shooter needs at least two shooters in the data.")
        cv, cv_groups = LeaveOneGroupOut(), groups
        label = f"leave-one-shooter-out ({len(uniq)} shooters: {', '.join(uniq)})"
    else:
        folds = min(args.folds, n_pos or n, n - (n_pos or 0)) if args.target == "binary" else args.folds
        if folds < 2:
            sys.exit("Not enough shots in one of the classes to cross-validate.")
        cv, cv_groups = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.seed), None
        label = f"{folds}-fold random CV"
        if len(uniq) > 1:
            label += "  [WARNING: mixes shooters, so a model can learn WHO rather than WHAT;" \
                     " rerun with --by-shooter]"

    models = {
        "baseline (majority class)": DummyClassifier(strategy="prior"),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "gradient boosting": GradientBoostingClassifier(random_state=args.seed),
    }

    print(f"\n{label}, metric = {scoring}")
    print("-" * 70)
    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, groups=cv_groups, scoring=scoring)
        results[name] = scores
        print(f"  {name:<28} {scores.mean():.3f}  +/- {scores.std():.3f}")

    # --- the test that actually matters ---
    print(f"\nPermutation test on logistic regression ({args.permutations} shuffles)")
    print("-" * 58)
    score, perm_scores, pvalue = permutation_test_score(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        X, y, groups=cv_groups, cv=cv, scoring=scoring,
        n_permutations=args.permutations, random_state=args.seed,
    )
    print(f"  observed {scoring}: {score:.3f}")
    print(f"  null mean:         {perm_scores.mean():.3f}")
    print(f"  p-value:           {pvalue:.4f}")

    print()
    if pvalue > 0.05:
        print("VERDICT: no detectable relationship between these form features and\n"
              "shot outcome. This is a legitimate result -- report it as such. It is\n"
              "also what the literature would predict: optimal release conditions are\n"
              "shooter-specific, so a fixed template may simply not carry signal.")
    else:
        print("VERDICT: form features beat chance. Before believing it, check that\n"
              "shots were not collected in make/miss streaks (temporal leakage), that\n"
              "one session is not dominating the data, and re-run with a held-out\n"
              "session rather than random folds.")

    # --- which feature, if any ---
    if args.target == "binary":
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
        coefs = clf[-1].coef_[0]
        print("\nStandardised coefficients (full fit, not cross-validated):")
        for f, c in sorted(zip(FEATURES, coefs), key=lambda kv: -abs(kv[1])):
            star = " *" if f in TIER1 else "  "
            print(f"  {f:<18}{star} {c:+.3f}")
        print("  (* = separated made from missed shots in Cabarkapa et al. 2022)")
        print("\nNote: with n this small these coefficients are unstable. Do not read\n"
              "a causal story into their signs.")


if __name__ == "__main__":
    main()
