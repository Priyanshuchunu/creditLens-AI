import numpy as np
import shap
from src.features import NAMES


def explain(pipeline, background, frame, calibration):
    transform, model = pipeline[:-1], pipeline[-1]
    bg, rows = transform.transform(background), transform.transform(frame)
    if model.__class__.__name__ == "LogisticRegression":
        result = shap.LinearExplainer(model, bg)(rows)
        slope = float(calibration.coef_[0, 0])
        return result.values * slope, result.base_values * slope + calibration.intercept_[0], "calibrated log-odds"
    result = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional",
                                model_output="raw")(rows, check_additivity=False)
    values, base = result.values, result.base_values
    if values.ndim == 3:
        return values[:, :, 1], base[:, 1], "uncalibrated probability"
    return values, base, "uncalibrated log-odds"


def global_importance(bundle, frame):
    values, _, units = explain(bundle["pipeline"], bundle["background"], frame, bundle["calibrator"])
    features = sorted(zip(NAMES, np.abs(values).mean(axis=0)), key=lambda pair: -pair[1])
    return dict(units=units, features=[dict(feature=k, value=float(v)) for k,v in features])
