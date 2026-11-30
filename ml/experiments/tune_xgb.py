"""
CargoSense | experiments/tune_xgb.py
Purpose: a small, honest XGBoost tuning study for the offline late-delivery model.
Input: data/train.csv and data/test.csv, split exactly as in model_training.py (pooled, grouped by Order Id).
Output: a printed comparison table and models/tuning_study.json. With --save, the monotone candidate is also written
to models/tuned_xgb_model.json. It never overwrites final_xgb_model.json or metrics.json.
Notes:
  * Hyperparameters are chosen by grouped cross-validation on the TRAIN part only. The validation part is used for
    early stopping, the decision threshold and the isotonic calibration. The test part is read once, at the end.
  * The search is run twice, with and without a monotone constraint (risk can only fall as scheduled days rise), so
    "does the constraint cost accuracy" is answered by two separate searches, not one set of parameters reused.
  * The search starts from the current setup (depth 5, lr 0.1) as trial 0, so it cannot score below it in CV.
  * Search is cheap, final fit is thorough. During the search every fit uses lr >= 0.05, at most 500 trees, patience 20,
    max_bin 64, and a subset of the train Order Ids (--search-frac). A trial that is clearly behind the best full trial
    after its first fold is stopped early. The final arms always use ALL train rows, up to 2000 trees and max_bin 256,
    so the test table is not degraded by the cheap search. Use --final-lr-scale 0.5 for a slower, finer final fit.
  * Arms compared on the same test rows: baseline (model_training.fit_xgb), tuned, tuned + monotone, tuned + monotone
    with native categorical handling, and the monotone model with isotonic calibration and a tuned threshold.
  * Gains of a few thousandths of AUC are inside split noise (CV std is about 0.001), so a paired bootstrap over
    Order Ids gives a confidence interval for the AUC difference against the baseline.
  * A what-if probe sweeps scheduled days 0 to 8 for every shipping mode and checks that risk never rises.
  * Optuna is used when installed (pip install optuna); otherwise a plain random search runs.
Run from the repo root: python -m ml.experiments.tune_xgb            (add --quick for a smoke run)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from ml import feature_data as fd
from ml import model_training as mt
from ml.inference import MODE_TRAINED_DAYS

try:
    import optuna
except ImportError:  # random search fallback
    optuna = None

DAYS = "Days for shipment (scheduled)"
MONOTONE = {DAYS: -1}  # later scheduled days can only lower the late risk
BASELINE_PARAMS = {"learning_rate": 0.1, "max_depth": 5, "n_estimators": 300, "early_stopping_rounds": 30}
SEARCH_START = {  # the current setup written in search-space terms, enqueued as trial 0
    "learning_rate": 0.1, "max_depth": 5, "min_child_weight": 1.0, "subsample": 1.0,
    "colsample_bytree": 1.0, "gamma": 0.0, "reg_alpha": 1e-8, "reg_lambda": 1.0,
}
THRESHOLD_GRID = np.arange(0.20, 0.801, 0.01)
PROBE_DAYS = list(range(0, 9))
PROBE_HOUR = 10  # used for Same Day rows, which are the only ones that read the hour

SEARCH_TREES, SEARCH_PATIENCE, SEARCH_MAX_BIN = 500, 20, 64  # cheap settings, search only
FINAL_TREES, FINAL_PATIENCE, FINAL_MAX_BIN = 2000, 50, 256   # thorough settings, final arms
PRUNE_MARGIN = 0.003  # stop a trial after fold 1 if its AUC is this far below the best full trial
DEVICE = None  # set from --device (for example "cuda"); None lets xgboost decide


# ----------------------------------------------------------------------------- data

class Data:
    """Encoded matrices for the one-hot and native-categorical views of the same split."""

    def __init__(self):
        pooled = mt.load_pooled()
        train_df, val_df, test_df = mt.split_pooled(pooled)
        raw = {name: fd.select_features(part) for name, part in (("train", train_df), ("val", val_df), ("test", test_df))}
        self.raw = raw
        self.y = {"train": fd.get_target(train_df), "val": fd.get_target(val_df), "test": fd.get_target(test_df)}
        self.groups = {"train": train_df[fd.GROUP_COLUMN].to_numpy(), "test": test_df[fd.GROUP_COLUMN].to_numpy()}
        onehot_train, self.columns = fd.encode_train(raw["train"])
        self.onehot = {
            "train": onehot_train,
            "val": fd.encode_inference(raw["val"], self.columns),
            "test": fd.encode_inference(raw["test"], self.columns),
        }
        self.categories = {c: sorted(raw["train"][c].unique()) for c in fd.CATEGORICAL_FEATURES}
        self.native = {name: self.to_native(raw[name]) for name in raw}
        self.defaults = fd.compute_defaults(raw["train"])
        self.ceiling = mt.accuracy_ceiling(pooled)

    def to_native(self, X):
        X = X.copy()
        for column in fd.CATEGORICAL_FEATURES:
            X[column] = pd.Categorical(X[column], categories=self.categories[column])
        return X

    def to_onehot(self, X):
        return fd.encode_inference(X, self.columns)


# ----------------------------------------------------------------------------- search

class RandomTrial:
    """Just enough of optuna's Trial API for the random-search fallback."""

    def __init__(self, rng):
        self.rng = rng

    def suggest_float(self, name, low, high, log=False):
        if log:
            return float(np.exp(self.rng.uniform(np.log(low), np.log(high))))
        return float(self.rng.uniform(low, high))

    def suggest_int(self, name, low, high):
        return int(self.rng.integers(low, high + 1))


def sample_params(trial, tune_spw):
    params = {
        # lr below 0.05 is not searched: rankings at 0.05 to 0.3 carry over to the final fit, and a tiny lr is the
        # single biggest cost (1000+ trees per fit). --final-lr-scale lowers it for the final fit only.
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
    }
    if tune_spw:
        params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 0.5, 3.0)
    return params


def make_model(params, monotone, seed, native=False, search=False):
    settings = dict(
        n_estimators=SEARCH_TREES if search else FINAL_TREES,
        early_stopping_rounds=SEARCH_PATIENCE if search else FINAL_PATIENCE,
        eval_metric="logloss", tree_method="hist",
        max_bin=SEARCH_MAX_BIN if search else FINAL_MAX_BIN,
        random_state=seed, n_jobs=-1,
    )
    if DEVICE:
        settings["device"] = DEVICE
    settings.update(params)  # BASELINE_PARAMS overrides trees and patience on purpose
    if monotone:
        settings["monotone_constraints"] = MONOTONE
    if native:
        settings["enable_categorical"] = True
    return XGBClassifier(**settings)


def make_search_folds(data, args):
    """Grouped folds over a random subset of train Order Ids. Built once and shared by both arms."""
    groups = data.groups["train"]
    ids = np.unique(groups)
    n_keep = min(len(ids), max(int(len(ids) * args.search_frac), 500))
    rng = np.random.default_rng(mt.RANDOM_STATE)
    keep = rng.choice(ids, n_keep, replace=False)
    sub = np.where(np.isin(groups, keep))[0]
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=mt.RANDOM_STATE)
    folds = [(sub[a], sub[b]) for a, b in splitter.split(
        data.onehot["train"].iloc[sub], data.y["train"].iloc[sub], groups[sub])]
    return folds, len(sub)


def cv_score(data, folds, params, monotone, bar=None):
    """Mean grouped-CV AUC. If bar is given and the running mean is clearly below it, stop early (pruned)."""
    X, y = data.onehot["train"], data.y["train"]
    aucs, iterations = [], []
    pruned = False
    for fit_idx, hold_idx in folds:
        model = make_model(params, monotone, mt.RANDOM_STATE, search=True)
        model.fit(X.iloc[fit_idx], y.iloc[fit_idx], eval_set=[(X.iloc[hold_idx], y.iloc[hold_idx])], verbose=False)
        proba = model.predict_proba(X.iloc[hold_idx])[:, 1]
        aucs.append(roc_auc_score(y.iloc[hold_idx], proba))
        iterations.append(model.best_iteration + 1)
        if bar is not None and len(aucs) < len(folds) and np.mean(aucs) < bar - PRUNE_MARGIN:
            pruned = True  # clearly behind the best so far, skip the remaining folds
            break
    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(iterations)), pruned


def run_search(data, monotone, folds, args):
    label = "monotone" if monotone else "free"
    history = []

    def evaluate(params, note=""):
        started = time.time()
        full = [h["cv_auc"] for h in history if not h["pruned"]]  # pruned means are partial, never used as the bar
        bar = max(full) if full else None
        mean, std, iterations, pruned = cv_score(data, folds, params, monotone, bar)
        history.append({"params": params, "cv_auc": mean, "cv_std": std, "mean_trees": iterations, "pruned": pruned})
        print(f"  [{label}] trial {len(history):>3}  cv auc {mean:.4f} +/- {std:.4f}  trees {iterations:5.0f}  "
              f"{time.time() - started:5.1f}s {'pruned ' if pruned else ''}{note}")
        return mean

    baseline_cv = cv_score(data, folds, BASELINE_PARAMS, monotone)  # same cheap settings and rows as the search
    print(f"  [{label}] current setup under the same CV: auc {baseline_cv[0]:.4f} +/- {baseline_cv[1]:.4f}")

    if optuna is not None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=mt.RANDOM_STATE))
        start = dict(SEARCH_START)
        if args.search_spw:
            start["scale_pos_weight"] = 1.0
        study.enqueue_trial(start)
        study.optimize(lambda trial: evaluate(sample_params(trial, args.search_spw)), n_trials=args.trials)
    else:
        rng = np.random.default_rng(mt.RANDOM_STATE)
        evaluate(dict(SEARCH_START), note="(start = current setup)")
        for _ in range(args.trials - 1):
            evaluate(sample_params(RandomTrial(rng), args.search_spw))

    best = max((h for h in history if not h["pruned"]), key=lambda h: h["cv_auc"])
    return {"arm": label, "baseline_cv_auc": baseline_cv[0], "baseline_cv_std": baseline_cv[1],
            "pruned_trials": sum(h["pruned"] for h in history), "best": best, "history": history}


# ----------------------------------------------------------------------------- evaluation helpers

def expected_calibration_error(y, proba, bins=10):
    index = np.minimum((proba * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            total += mask.sum() * abs(y[mask].mean() - proba[mask].mean())
    return float(total / len(y))


def score(y, proba, threshold=mt.THRESHOLD):
    y = np.asarray(y)
    proba = np.clip(proba, 1e-6, 1 - 1e-6)
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "logloss": float(log_loss(y, proba)),
        "brier": float(brier_score_loss(y, proba)),
        "ece": expected_calibration_error(y, proba),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def pick_threshold(y, proba, beta):
    """Threshold on VALIDATION that maximises F-beta (beta 1 = F1, beta 2 weights recall more)."""
    y = np.asarray(y)
    b2 = beta ** 2
    best_value, best_threshold = -1.0, mt.THRESHOLD
    for threshold in THRESHOLD_GRID:
        pred = proba >= threshold
        tp = float((pred & (y == 1)).sum())
        precision = tp / max(pred.sum(), 1)
        recall = tp / max((y == 1).sum(), 1)
        value = (1 + b2) * precision * recall / max(b2 * precision + recall, 1e-12)
        if value > best_value + 1e-12:
            best_value, best_threshold = value, float(threshold)
    return best_threshold


def paired_bootstrap_auc(y, proba_a, proba_b, groups, reps, seed):
    """AUC(b) - AUC(a) with Order Ids resampled as units. Returns mean difference and a 95% interval.

    Resampling Order Ids with replacement is the same as giving every row a weight equal to how many times its order
    was drawn, so the AUCs use sample_weight instead of building a new row index in a Python loop (much faster).
    """
    y = np.asarray(y)
    codes, uniques = pd.factorize(groups)
    n = len(uniques)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        weights = np.bincount(rng.integers(0, n, n), minlength=n)[codes]
        diffs.append(roc_auc_score(y, proba_b, sample_weight=weights) - roc_auc_score(y, proba_a, sample_weight=weights))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"mean": float(np.mean(diffs)), "ci95_low": float(low), "ci95_high": float(high),
            "reps": reps, "interval_excludes_zero": bool(low > 0 or high < 0)}


def monotone_probe(arm, data):
    """Sweep scheduled days for every mode, other inputs fixed. Risk should never rise as days rise."""
    result = {}
    for mode in MODE_TRAINED_DAYS:
        probs = []
        for days in PROBE_DAYS:
            values = {DAYS: days, "Shipping Mode": mode}
            if mode == "Same Day":
                values["order_hour"] = PROBE_HOUR
            row = fd.row_to_features(values, data.defaults)
            probs.append(float(arm["model"].predict_proba(arm["encode"](row))[0, 1]))
        rises = [round(b - a, 4) for a, b in zip(probs, probs[1:]) if b - a > 1e-7]
        result[mode] = {"probs": [round(p, 4) for p in probs], "never_rises": not rises, "largest_rise": max(rises, default=0.0)}
    return result


# ----------------------------------------------------------------------------- arms

def fit_arm(name, data, params, monotone, native=False, baseline=False, lr_scale=1.0):
    view = data.native if native else data.onehot
    if baseline:
        model = mt.fit_xgb(view["train"], data.y["train"], view["val"], data.y["val"])
    else:
        params = dict(params)
        params["learning_rate"] = params["learning_rate"] * lr_scale  # 1.0 = as found; 0.5 = finer final fit
        model = make_model(params, monotone, mt.RANDOM_STATE, native)
        model.fit(view["train"], data.y["train"], eval_set=[(view["val"], data.y["val"])], verbose=False)
    encode = data.to_native if native else data.to_onehot
    return {
        "name": name, "model": model, "encode": encode, "monotone": monotone, "native": native,
        "trees": int(model.best_iteration) + 1,
        "p_val": model.predict_proba(view["val"])[:, 1],
        "p_test": model.predict_proba(view["test"])[:, 1],
    }


def main():
    global DEVICE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=20, help="search trials per arm (default 20)")
    parser.add_argument("--folds", type=int, default=2, help="grouped CV folds on the search subset (default 2)")
    parser.add_argument("--search-frac", type=float, default=0.4, help="share of train Order Ids used during the search")
    parser.add_argument("--final-lr-scale", type=float, default=1.0,
                        help="multiply the found learning rate by this in the final fit only (0.5 = slower, finer)")
    parser.add_argument("--beta", type=float, default=1.0, help="F-beta for the threshold choice; 2 favours recall")
    parser.add_argument("--bootstrap", type=int, default=100, help="bootstrap repetitions for the AUC difference")
    parser.add_argument("--device", default=None, help='xgboost device, for example "cuda" if you have a GPU')
    parser.add_argument("--search-spw", action="store_true", help="also search scale_pos_weight (distorts calibration)")
    parser.add_argument("--save", action="store_true", help="write the monotone candidate to models/tuned_xgb_model.json")
    parser.add_argument("--quick", action="store_true", help="5 trials, 2 folds, 50 bootstrap reps (smoke test)")
    args = parser.parse_args()
    if args.quick:
        args.trials, args.folds, args.bootstrap = 5, 2, 50
    DEVICE = args.device

    print(f"search backend: {'optuna (TPE)' if optuna else 'random search (pip install optuna for TPE)'}")
    data = Data()
    print(f"rows: train {len(data.y['train'])}, validation {len(data.y['val'])}, test {len(data.y['test'])}; "
          f"accuracy ceiling for this data: {data.ceiling:.4f}")
    folds, search_rows = make_search_folds(data, args)
    print(f"search uses {search_rows} train rows ({args.search_frac:.0%} of Order Ids), {args.folds} folds; "
          f"final arms use all {len(data.y['train'])}\n")

    print("searching (grouped CV on a subset of the train part only)")
    searches = {arm: run_search(data, monotone, folds, args) for arm, monotone in (("free", False), ("monotone", True))}
    best = {arm: s["best"]["params"] for arm, s in searches.items()}

    print("\nfitting final arms on all train rows (early stopping on validation) and scoring the test part once")
    scale = args.final_lr_scale
    arms = [
        fit_arm("baseline (current setup)", data, None, False, baseline=True),
        fit_arm("tuned, no constraint", data, best["free"], False, lr_scale=scale),
        fit_arm("tuned + monotone days", data, best["monotone"], True, lr_scale=scale),
        fit_arm("tuned + monotone + native categorical", data, best["monotone"], True, native=True, lr_scale=scale),
    ]
    candidate = arms[2]

    # isotonic calibration and a tuned threshold, both fitted on validation only
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(candidate["p_val"], data.y["val"])
    calibrated_val, calibrated_test = iso.predict(candidate["p_val"]), iso.predict(candidate["p_test"])
    threshold = pick_threshold(data.y["val"], calibrated_val, args.beta)

    y_test = data.y["test"].to_numpy()
    rows = []
    for arm in arms:
        rows.append({"arm": arm["name"], "trees": arm["trees"], **score(y_test, arm["p_test"])})
    rows.append({"arm": "monotone + isotonic calibration", "trees": candidate["trees"], **score(y_test, calibrated_test)})
    rows.append({"arm": f"  ... at tuned threshold (F{args.beta:g} on validation)", "trees": candidate["trees"],
                 **score(y_test, calibrated_test, threshold)})
    table = pd.DataFrame(rows).set_index("arm")
    show = ["trees", "roc_auc", "logloss", "brier", "ece", "threshold", "accuracy", "precision", "recall", "f1"]
    print("\ntest results (same rows for every arm):")
    print(table[show].round(4).to_string())
    print(f"\naccuracy ceiling for this data: {data.ceiling:.4f}")

    print("\nCV on the search subset (mean AUC over folds): current setup vs best found")
    for arm, s in searches.items():
        print(f"  {arm:<9} current {s['baseline_cv_auc']:.4f}  best {s['best']['cv_auc']:.4f}  "
              f"(+{s['best']['cv_auc'] - s['baseline_cv_auc']:.4f}, fold std {s['best']['cv_std']:.4f}, "
              f"{s['pruned_trials']} of {len(s['history'])} trials pruned)")
        print(f"            params: { {k: round(v, 5) if isinstance(v, float) else v for k, v in s['best']['params'].items()} }")

    print(f"\npaired bootstrap over Order Ids ({args.bootstrap} reps): test AUC gain vs baseline")
    bootstrap = {}
    for arm in arms[1:]:
        bootstrap[arm["name"]] = paired_bootstrap_auc(
            y_test, arms[0]["p_test"], arm["p_test"], data.groups["test"], args.bootstrap, mt.RANDOM_STATE)
        b = bootstrap[arm["name"]]
        verdict = "real" if b["interval_excludes_zero"] else "within noise"
        print(f"  {arm['name']:<42} {b['mean']:+.4f}  [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}]  {verdict}")

    probes = {arm["name"]: monotone_probe(arm, data) for arm in (arms[0], arms[1], candidate)}
    print("\nwhat-if probe: does risk ever rise as scheduled days go 0 to 8 (other inputs fixed)?")
    for name, probe in probes.items():
        broken = [m for m, r in probe.items() if not r["never_rises"]]
        print(f"  {name:<42} {'never rises in any mode' if not broken else 'RISES in: ' + ', '.join(broken)}")
    print("  candidate curves:")
    for mode, r in probes[candidate["name"]].items():
        print(f"    {mode:<15} {r['probs']}")

    out = {
        "split": "same as model_training.py", "search_backend": "optuna_tpe" if optuna else "random",
        "settings": {k: v for k, v in vars(args).items()},
        "search_rows": search_rows,
        "accuracy_ceiling": data.ceiling,
        "searches": {arm: {k: v for k, v in s.items() if k != "history"} for arm, s in searches.items()},
        "search_history": {arm: s["history"] for arm, s in searches.items()},
        "test_results": rows,
        "tuned_threshold_on_validation": threshold,
        "bootstrap_auc_gain_vs_baseline": bootstrap,
        "monotone_probe": probes,
    }
    mt.MODELS_DIR.mkdir(exist_ok=True)
    (mt.MODELS_DIR / "tuning_study.json").write_text(json.dumps(out, indent=2, default=float))
    print("\nsaved models/tuning_study.json")
    if args.save:
        candidate["model"].save_model(mt.MODELS_DIR / "tuned_xgb_model.json")
        print("saved models/tuned_xgb_model.json (columns are the same one-hot columns as the live pipeline)")


if __name__ == "__main__":
    main()
