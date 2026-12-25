import numpy as np
from scipy.special import logit
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)

BINS = np.linspace(0, 1, 11)


def margin(model, x):
    return logit(np.clip(model.predict_proba(x)[:, 1], 1e-7, 1 - 1e-7)).reshape(-1, 1)


def probabilities(bundle, x):
    return bundle["calibrator"].predict_proba(margin(bundle["pipeline"], x))[:, 1]


def histogram(values, edges=BINS):
    return np.histogram(np.asarray(values), bins=edges)[0].tolist()


def evaluate(y, p, threshold):
    pred = p >= threshold
    out = dict(n=len(y), brier=brier_score_loss(y, p),
               precision=precision_score(y, pred, zero_division=0),
               recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
               confusion=confusion_matrix(y, pred, labels=[0, 1]).tolist())
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, p)
        idx = np.linspace(0, len(fpr)-1, min(180, len(fpr)), dtype=int)
        observed, predicted = calibration_curve(y, p, n_bins=10)
        out.update(roc_auc=roc_auc_score(y,p), pr_auc=average_precision_score(y,p),
                   roc=[dict(fpr=float(fpr[i]),tpr=float(tpr[i])) for i in idx],
                   calibration=[dict(predicted=float(a),observed=float(b)) for a,b in zip(predicted,observed)])
    return out


def psi(reference, observed):
    a, b = np.asarray(reference, float)+.5, np.asarray(observed, float)+.5
    a, b = a/a.sum(), b/b.sum()
    return float(np.sum((b-a)*np.log(b/a)))
