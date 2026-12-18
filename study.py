import json
import math
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from study_data import load_cohort, make_splits, PAGE_FEATURES, RESULTS, ROOT, SEED, URL_FEATURES

BUDGET = .01
BOOTSTRAPS = 1000
OPTIONS = {"Logistic regression": (.1, 1.), "Linear SVM": (.1, 1.), "Boosted trees": (15, 31)}
METRICS = ["precision", "recall", "fpr"]


def estimator(family, setting):
    if family == "Boosted trees":
        return HistGradientBoostingClassifier(max_leaf_nodes=int(setting), learning_rate=.08,
                                              max_iter=100, early_stopping=False, random_state=SEED)
    if family == "Logistic regression":
        linear = LogisticRegression(C=setting, solver="lbfgs", max_iter=1000, tol=1e-6)
    else:
        linear = LinearSVC(C=setting, dual=False, max_iter=5000, tol=1e-5, random_state=SEED)
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), linear)


def tune(x, data, train, regime):
    y, groups = data.y[train], data.groups[train]
    if regime == "grouped":
        cv = GroupKFold(3, shuffle=True, random_state=SEED)
    else:
        cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    folds = list(cv.split(train, y, groups if regime == "grouped" else None))
    rows, winners = [], {}
    for family, options in OPTIONS.items():
        for setting in options:
            scores = []
            for fold, (fit_ids, valid_ids) in enumerate(folds, start=1):
                if regime == "grouped" and set(groups[fit_ids]) & set(groups[valid_ids]):
                    raise ValueError("A domain crosses a tuning fold")
                model = estimator(family, setting)
                t0 = perf_counter()
                model.fit(x[train[fit_ids]], y[fit_ids])
                elapsed = perf_counter() - t0
                raw = model.decision_function(x[train[valid_ids]])
                pauc = roc_auc_score(y[valid_ids], raw, max_fpr=BUDGET)
                rows.append(dict(split=regime, model=family, setting=setting, fold=fold,
                                 fit_seconds=elapsed, partial_auc=pauc))
                scores.append(pauc)
            mean = float(np.mean(scores))
            if family not in winners or mean > winners[family][1]:
                winners[family] = (setting, mean)
    return winners, rows


def rates(counts):
    tn, fp, fn, tp = np.moveaxis(np.asarray(counts, dtype=float), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack((tp / (tp + fp), tp / (tp + fn), fp / (fp + tn)), axis=-1)


def evaluate(y, predicted, raw):
    counts = np.bincount(2 * y + predicted.astype(np.int8), minlength=4)
    tn, fp, fn, tp = map(int, counts)
    precision, recall, fpr = rates(counts)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=precision, recall=recall, fpr=fpr,
                accuracy=(tp + tn) / len(y), f1=2 * tp / (2 * tp + fp + fn),
                average_precision=average_precision_score(y, raw))


def validation_threshold(y, raw):
    fpr, recall, threshold = roc_curve(y, raw, drop_intermediate=False)
    negatives = int((y == 0).sum())
    eligible = np.flatnonzero(np.rint(fpr * negatives) <= math.floor(BUDGET * negatives))
    # ROC points run from high to low thresholds. On a recall tie, keep the first.
    return float(threshold[eligible[np.argmax(recall[eligible])]])


def run_models(data, splits):
    metrics, tuning, winners, predictions = [], [], [], {}
    x = data.features[URL_FEATURES].to_numpy(dtype=float)
    both = data.features[URL_FEATURES + PAGE_FEATURES].to_numpy(dtype=float)
    for regime in ("grouped", "random"):
        train, val, test = splits[regime]
        best, trials = tune(x, data, train, regime)
        tuning.extend(trials)
        chosen = max(best, key=lambda key: best[key][1])
        winners.append(dict(split=regime, family=chosen, setting=best[chosen][0],
                            mean_partial_auc=best[chosen][1]))
        methods = [("Blocklist", "domain", None)]
        methods.extend((name, "URL", best[name][0]) for name in OPTIONS)
        methods.append((chosen, "URL + page", best[chosen][0]))
        for name, inputs, setting in methods:
            if name == "Blocklist":
                start = perf_counter()
                listed = np.unique(data.groups[train][data.y[train] == 1])
                fit_seconds = perf_counter() - start
                raw_val, raw_test = [np.isin(data.groups[idx], listed).astype(float) for idx in (val, test)]
                threshold = 1.
            else:
                matrix = both if inputs == "URL + page" else x
                model = estimator(name, setting)
                start = perf_counter()
                model.fit(matrix[train], data.y[train])
                fit_seconds = perf_counter() - start
                raw_val, raw_test = [model.decision_function(matrix[idx]) for idx in (val, test)]
                threshold = validation_threshold(data.y[val], raw_val)
                if regime == "grouped" and inputs == "URL" and name == chosen:
                    model_dir = ROOT / "model"
                    model_dir.mkdir(exist_ok=True)
                    joblib.dump({"classifier": model, "threshold": threshold, "features": URL_FEATURES},
                                model_dir / "url_screen.joblib", compress=3)
            for part, idx, raw in [("validation", val, raw_val), ("test", test, raw_test)]:
                pred = (raw >= threshold).astype(np.int8)
                metrics.append(dict(split=regime, partition=part, model=name, inputs=inputs,
                                    setting=setting, threshold=threshold, fit_seconds=fit_seconds,
                                    **evaluate(data.y[idx], pred, raw)))
                if part == "test":
                    predictions[regime, name, inputs] = pred
        print(f"{regime.capitalize()} split finished. Training folds selected {chosen}.", flush=True)
    return pd.DataFrame(metrics), pd.DataFrame(tuning), pd.DataFrame(winners), predictions


def uncertainty(data, splits, predictions):
    keys = list(predictions)
    seen_groups = np.union1d(*(data.groups[splits[s][2]] for s in ("grouped", "random")))
    totals = np.zeros((len(seen_groups), len(keys), 4), dtype=np.int32)
    for col, (regime, name, inputs) in enumerate(keys):
        idx = splits[regime][2]
        group = np.searchsorted(seen_groups, data.groups[idx])
        outcome = data.y[idx] * 2 + predictions[regime, name, inputs]
        totals[:, col, :] = np.bincount(4 * group + outcome, minlength=len(seen_groups) * 4).reshape(-1, 4)
    counts = totals.reshape(len(seen_groups), -1).astype(float)
    rng = np.random.default_rng(SEED)
    all_rates = np.empty((BOOTSTRAPS, len(keys), len(METRICS)))
    for draw in range(BOOTSTRAPS):
        w = np.bincount(rng.integers(len(seen_groups), size=len(seen_groups)), minlength=len(seen_groups))
        all_rates[draw] = rates((w @ counts).reshape(len(keys), 4))
    point = rates(totals.sum(axis=0))
    def summarize(series, observed):
        finite = series[np.isfinite(series)]
        lower, upper = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
        return dict(estimate=observed, lower=lower, upper=upper, defined_draws=len(finite))
    rows, contrasts = [], []
    for k, (regime, name, inputs) in enumerate(keys):
        for j, metric in enumerate(METRICS):
            rows.append(dict(split=regime, model=name, inputs=inputs, metric=metric,
                             **summarize(all_rates[:, k, j], point[k, j])))
        base = None
        if regime == "random" and ("grouped", name, inputs) in keys:
            base = ("grouped", name, inputs)
            effect = "random minus grouped"
        if base is not None:
            h = keys.index(base)
            for j, metric in enumerate(METRICS):
                contrasts.append(dict(comparison=effect, split="both", model=name, inputs=inputs,
                                      metric=metric, **summarize(all_rates[:, k, j] - all_rates[:, h, j],
                                                                 point[k, j] - point[h, j])))
        if inputs == "URL + page":
            h = keys.index((regime, name, "URL"))
            for j, metric in enumerate(METRICS):
                contrasts.append(dict(comparison="page addition", split=regime, model=name, inputs=inputs,
                                      metric=metric, **summarize(all_rates[:, k, j] - all_rates[:, h, j],
                                                                 point[k, j] - point[h, j])))
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def error_analysis(data, splits, predictions, winners):
    slices, changes = [], []
    for regime in ("grouped", "random"):
        name = winners.set_index("split").at[regime, "family"]
        train, _, test = splits[regime]
        y, groups = data.y[test], data.groups[test]
        familiar = np.isin(groups, np.unique(data.groups[train]))
        sizes = np.bincount(groups)[groups]
        url, page = [predictions[regime, name, inputs] for inputs in ("URL", "URL + page")]
        for label, mask in [("familiar in training", familiar), ("unfamiliar in training", ~familiar),
                            ("single URL in test domain", sizes == 1), ("multiple URLs in test domain", sizes > 1)]:
            for inputs, pred in [("URL", url), ("URL + page", page)]:
                counts = np.bincount(2 * y[mask] + pred[mask], minlength=4)
                slices.append(dict(split=regime, model=name, inputs=inputs, slice=label,
                                   n=int(mask.sum()), **dict(zip(["tn", "fp", "fn", "tp"], counts)),
                                   **dict(zip(METRICS, rates(counts)))))
        for target, class_name in ((0, "legitimate"), (1, "phishing")):
            for before in (0, 1):
                for after in (0, 1):
                    changes.append(dict(split=regime, actual=class_name, url_alert=before,
                                        page_alert=after, count=int(((y == target) & (url == before) &
                                                                     (page == after)).sum())))
    return pd.DataFrame(slices), pd.DataFrame(changes)


def execute():
    RESULTS.mkdir(exist_ok=True)
    data = load_cohort()
    splits, manifest, cohorts = make_splits(data)
    (RESULTS / "audit.json").write_text(json.dumps(data.audit, indent=2) + "\n", encoding="utf-8")
    manifest.to_csv(RESULTS / "split_assignments.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    cohorts.to_csv(RESULTS / "cohorts.csv", index=False)
    train = splits["grouped"][0]
    eda = data.features.iloc[train].assign(actual=np.where(data.y[train], "phishing", "legitimate"))
    eda = eda.groupby("actual")[URL_FEATURES + PAGE_FEATURES].quantile([.25, .5, .75])
    eda.rename_axis(["actual","quantile"]).to_csv(RESULTS / "training_quartiles.csv")
    with threadpool_limits(limits=2):
        metrics, tuning, winners, pred = run_models(data, splits)
    with threadpool_limits(limits=1):
        intervals, differences = uncertainty(data, splits, pred)
    slices, changes = error_analysis(data, splits, pred, winners)
    tables = dict(metrics=metrics, tuning=tuning, selected_models=winners,
                  intervals=intervals, contrasts=differences, error_slices=slices, decision_changes=changes)
    for stem, table in tables.items():
        table.to_csv(RESULTS / f"{stem}.csv", index=False)
    from study_figures import make_figures
    make_figures(RESULTS)
    print(f"Saved {len(metrics)} evaluation rows and {len(tuning)} tuning fits. "
          f"Bootstrap samples: {BOOTSTRAPS}.", flush=True)


if __name__ == "__main__":
    execute()
