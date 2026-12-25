# Model card

CreditLens AI estimates next-month default for credit card profiles shaped like UCI 350. It is an educational decision-support prototype. Reviewers should treat the estimate and review flag as inputs to human interpretation. The 0–100 score is the estimated probability multiplied by 100 and rounded to one decimal.

Candidate models are logistic regression, random forest, XGBoost and LightGBM. Training selects the model by validation average precision after calibration. The immutable run bundle contains the classifier, preprocessor, calibration model, threshold, drift reference and evaluation report. See [evaluation.json](../reports/evaluation.json) for the selected model, per-model outcomes, cohort counts and source hash.

The default review threshold maximizes validation F1. This is a classification tradeoff and has no economic or underwriting validation. Tier boundaries are independent of the review threshold. Settings changes affect future predictions. Monitoring computes label-based metrics at the fixed model threshold for comparability across policy changes.

Model input excludes demographics. Behavioral features may still act as proxies. The held-out audit compares recall, false-positive rate and Brier score across recorded sex and age bands. Historical binary sex categories reflect only the dataset's encoding. The audit does not establish parity, legal suitability or statistical significance. No confidence intervals, causal analysis, or prospective validation are provided.

SHAP uses a sample of training rows and explains transformed features. Tree outputs are explained before sigmoid calibration. Logistic regression explanations are propagated through the fitted affine calibration at the log-odds scale. What-if outputs hold other history fixed, and payment candidates are a small enumerated sensitivity search. They should never be interpreted as actions that will reduce real-world risk.

Local storage holds opaque prediction IDs, timestamps, score, tier, active policy threshold, coarse input bins, model version and optional ground-truth label. Profiles are not stored. Bins can still reveal ranges and require access control. Logged labels may be selected or delayed and can distort observed performance. PSI is a distribution flag with heuristically chosen thresholds.
