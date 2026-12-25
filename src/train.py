"""Train CPU models and atomically promote a complete serving bundle."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.evaluation import evaluate, histogram, margin, probabilities
from src.explain import global_importance
from src.features import FIELDS, FinancialFeatures

SEED = 42
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
TARGET = "default payment next month"


def dataset():
    path = Path("data/uci350.zip")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen(URL, timeout=60) as response:
            content = response.read()
        with ZipFile(io.BytesIO(content)) as archive:
            if archive.testzip():
                raise ValueError("Dataset download is corrupt")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
    with ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.lower().endswith(".xls"))
        frame = pd.read_excel(io.BytesIO(archive.read(member)), header=1)
    if len(frame) != 30000 or set(frame[TARGET]) != {0, 1}:
        raise ValueError("Unexpected UCI dataset shape or labels")
    return frame, hashlib.sha256(path.read_bytes()).hexdigest()


def pipeline(name, trial):
    if name == "Logistic Regression":
        model = LogisticRegression(C=trial.suggest_float("C", .005, 10, log=True),
                                   class_weight="balanced", max_iter=2000, random_state=SEED)
        return make_pipeline(FinancialFeatures(), StandardScaler().set_output(transform="pandas"), model)
    depth = trial.suggest_int("depth", 3, 8)
    count = trial.suggest_int("trees", 70, 180)
    common = dict(n_estimators=count, max_depth=depth, random_state=SEED, n_jobs=2)
    if name == "Random Forest":
        model = RandomForestClassifier(**common, class_weight="balanced_subsample",
                                       min_samples_leaf=trial.suggest_int("leaf", 3, 24))
    else:
        rate = trial.suggest_float("rate", .025, .2, log=True)
        if name == "XGBoost":
            model = XGBClassifier(**common, learning_rate=rate, tree_method="hist",
                                  scale_pos_weight=trial.suggest_float("positive_weight", 1.5, 4.5))
        else:
            model = LGBMClassifier(**common, learning_rate=rate, class_weight="balanced", verbosity=-1)
    return make_pipeline(FinancialFeatures(), model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    frame, digest = dataset()
    train, holdout = train_test_split(frame, test_size=.4, stratify=frame[TARGET], random_state=SEED)
    validation, test = train_test_split(holdout, test_size=.5, stratify=holdout[TARGET], random_state=SEED)
    calibration, selection = train_test_split(validation, test_size=.5, stratify=validation[TARGET], random_state=SEED)
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    default_tracking = "sqlite:///mlflow.db"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", default_tracking))
    mlflow.set_experiment("creditlens-uci350")
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    metrics, bundles = {}, {}
    with mlflow.start_run(run_name="UCI 350 model comparison") as parent:
        version = parent.info.run_id
        mlflow.log_params(dict(seed=SEED, trials=args.trials, dataset_sha256=digest))
        for name in ("Logistic Regression", "Random Forest", "XGBoost", "LightGBM"):
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
            study.optimize(lambda trial: cross_val_score(
                pipeline(name, trial), train[FIELDS], train[TARGET], cv=folds,
                scoring="average_precision", error_score="raise").mean(), n_trials=args.trials)
            fitted = pipeline(name, study.best_trial).fit(train[FIELDS], train[TARGET])
            calibrator = LogisticRegression(C=1e4).fit(margin(fitted, calibration[FIELDS]), calibration[TARGET])
            bundle = dict(pipeline=fitted, calibrator=calibrator, version=version,
                          background=train[FIELDS].sample(64, random_state=SEED))
            p = probabilities(bundle, selection[FIELDS])
            threshold = float(max(np.linspace(.05,.8,151), key=lambda t: f1_score(selection[TARGET], p >= t)))
            bundle["threshold"] = threshold
            validation_ap = evaluate(selection[TARGET], p, threshold)["pr_auc"]
            metrics[name] = dict(validation_pr_auc=validation_ap, cv_pr_auc=study.best_value, threshold=threshold)
            bundles[name] = bundle
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params(study.best_params)
                mlflow.log_metrics(dict(validation_pr_auc=validation_ap, cv_pr_auc=study.best_value, threshold=threshold))
        winner = max(metrics, key=lambda name: metrics[name]["validation_pr_auc"])
        for name, bundle in bundles.items():
            metrics[name].update(evaluate(test[TARGET], probabilities(bundle, test[FIELDS]), bundle["threshold"]))
        bundle = bundles[winner]
        p = probabilities(bundle, test[FIELDS])
        demographic_groups = {"recorded_sex": test.SEX.map({1:"Male", 2:"Female"}),
                              "age_band": pd.cut(test.AGE, [0,29,49,120], labels=["29 or younger","30 to 49","50 or older"])}
        fairness = {}
        for attribute, groups in demographic_groups.items():
            fairness[attribute] = {}
            for group in groups.dropna().unique():
                mask = groups == group
                y, pred = test.loc[mask, TARGET], p[mask.to_numpy()]
                record = evaluate(y, pred, bundle["threshold"])
                (tn, fp), _ = record["confusion"]
                fairness[attribute][str(group)] = dict(n=len(y), prevalence=float(y.mean()), recall=record["recall"],
                    false_positive_rate=fp/max(1, tn+fp), brier=record["brier"])
        reference = {}
        for field in FIELDS:
            values = train[field].dropna()
            cuts = np.unique(values.quantile([.1,.25,.5,.75,.9]))
            reference[field] = dict(cuts=cuts.tolist(), counts=histogram(values,np.r_[-np.inf,cuts,np.inf]))
        bundle.update(name=winner, reference=reference, probability_reference=histogram(probabilities(bundle,train[FIELDS])))
        report = dict(version=version, champion=winner, models=metrics, fairness=fairness,
                      distribution=histogram(p), global_shap=global_importance(bundle,test[FIELDS].sample(240,random_state=SEED)),
                      eda=dict(records=len(frame), model_features=len(FIELDS), development_records=len(train),
                               missing_train=train.isna().sum().to_dict(), train_default_rate=float(train[TARGET].mean()),
                               train_statistics=train[FIELDS].describe().to_dict(), dataset_sha256=digest,
                               split_sizes=dict(train=len(train), calibration=len(calibration), validation=len(selection),test=len(test))))
        bundle["report"] = report
        path = Path("models") / f"{version}.joblib"
        joblib.dump(bundle, path, compress=3)
        mlflow.log_artifact(str(path), artifact_path="bundles")
        mlflow.log_dict(report,"evaluation.json")
        mlflow.set_tag("champion", winner)
        pointer = Path("models/active.tmp")
        pointer.write_text(path.name, encoding="utf-8")
        pointer.replace("models/active.txt")
        Path("reports/evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({name: {key: row[key] for key in ("roc_auc","pr_auc","precision","recall","f1","brier")} for name,row in metrics.items()}, indent=2))


if __name__ == "__main__":
    main()
