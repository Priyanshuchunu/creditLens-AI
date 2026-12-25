# CreditLens AI interview preparation

A React dashboard sends validated profiles to FastAPI. Both training and serving call the same financial feature code. Training creates a promoted bundle and an MLflow run. Serving stores scores, coarse monitoring bins and optional outcomes in SQLite or PostgreSQL. An independent held-out evaluation supports the comparison dashboard.

| Question | Answer |
|---|---|
| 1. What problem does it solve? | It estimates next-month UCI credit card default and provides a model-based signal for human review. |
| 2. Why this dataset? | The UCI data has a clear binary payment outcome and six months of recent behavior at a size suitable for CPU experiments. |
| 3. Can it assess a mortgage applicant? | It was evaluated for a 2005 credit card cohort. Mortgage products need a separate target, data and validation. |
| 4. What is the split? | Sixty percent training, ten percent calibration, ten percent selection and twenty percent test, with stratification. |
| 5. What prevents preprocessing leakage? | Every CV fold fits its own transformer on fold-training rows. The chosen model is refitted on the development split only. |
| 6. How would you validate future use? | Collect newer cohorts and use rolling time splits with label maturity and out-of-time tests. |
| 7. Which features were engineered? | Recent and average utilization, months behind, maximum delay, payment-to-bill ratio and normalized bill change. |
| 8. How are outliers handled? | Training-fold empirical percentile clipping limits extreme influence. Preprocessing preserves negative bill values where valid. |
| 9. How do you handle demographics? | The original sex and age values support an offline audit. Neither is in the serving contract. |
| 10. How do you handle imbalance? | Candidate estimators use balanced class weights or tuned positive-class weighting. Calibrators see the natural class distribution. |
| 11. Why four candidates? | Logistic regression supplies a linear baseline, random forest a bagged-tree baseline, and both boosting libraries test nonlinear alternatives. |
| 12. How do you tune? | Seeded Optuna TPE proposes parameters and scores stratified train-only three-fold average precision. |
| 13. Why average precision? | It summarizes ranking quality for the minority class. I compare it with observed prevalence and inspect ROC-AUC for broader ranking performance. |
| 14. How did you select the model? | Promote the highest validation average precision before computing the independent test comparison. |
| 15. How does calibration work? | A sigmoid maps uncalibrated logit probabilities to observed default frequencies on separate calibration rows. |
| 16. How do you evaluate calibration? | Brier measures overall probability error. The calibration curve compares binned predictions with observed events. |
| 17. How is the review threshold picked? | A predetermined grid search maximizes F1 on the selection split. Business deployment would require costs and review capacity. |
| 18. What does the confusion matrix show? | Counts of true negatives, false positives, false negatives and true positives at the chosen threshold. |
| 19. What does SHAP explain? | Feature-level allocations of the difference between the model baseline and output for a given profile and reference sample. |
| 20. Which output does the waterfall use? | It labels the output space explicitly. Boosted trees use raw log-odds and random forest uses uncalibrated probability. |
| 21. Are contributions causal? | They depend on the estimator, inputs and background distribution. Correlated inputs can share attribution. |
| 22. How does the simulator work? | Score a baseline and an edited profile, then enumerate larger recent payments and display lower-scoring alternatives where found. |
| 23. How are requests validated? | Pydantic requires all 19 supported fields, validates ranges, rejects extra fields and limits batches to 500 profiles. |
| 24. What is persisted? | Derived scores and monitoring bins with version and outcome metadata. Raw input profiles are excluded. |
| 25. How do you reproduce a model? | Use the dataset hash, package versions, seeded splits, study configuration and MLflow run metadata. |
| 26. How is a model promoted? | Write the full versioned bundle, log it and atomically switch a text pointer. Restart the process to load that version. |
| 27. How is drift detected? | Compare current counts to fixed training reference bins with PSI and require a minimum window size. |
| 28. What happens when labels arrive? | The API records labels by prediction ID and calculates observed metrics on labeled rows at the original model threshold. |
| 29. What does the fairness audit measure? | It compares held-out recall, false-positive rate, Brier and prevalence by group. Sampling variation and proxy effects remain. |
| 30. What would you improve first? | Add out-of-time validation, label maturation, confidence intervals, role-based access and model promotion gates based on agreed operational costs. |
