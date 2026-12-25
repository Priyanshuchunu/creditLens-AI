# CreditLens AI

**Explainable Credit Risk Intelligence & Decision Support Platform**

CreditLens AI estimates next-month default for credit card customers using recent repayment, billing and payment history. It combines calibrated probabilities with a configurable review policy, applicant-level explanations and portfolio monitoring. This educational prototype supports human interpretation of model outputs. The target is historical credit card default in Taiwan. The validation does not cover general loan default.

## Architecture

```mermaid
flowchart LR
    UCI["UCI dataset 350"] --> Train["CPU training and evaluation"]
    Train --> MLflow["MLflow experiments and run artifacts"]
    Train --> Bundle["Versioned joblib bundle"]
    Bundle --> API["FastAPI inference and reporting"]
    UI["React dashboard"] <--> API
    API <--> DB["SQLite or PostgreSQL"]
```

Python 3.12, pandas, NumPy, scikit-learn, XGBoost, LightGBM, Optuna, SHAP and MLflow handle training and explanation. FastAPI and SQLAlchemy serve the model. React, Vite, Tailwind CSS and Recharts render the dashboard. Pytest, Docker Compose and GitHub Actions support verification and packaging.

## Dataset and modeling

UCI dataset 350 contains 30,000 credit card client records. The seeded, stratified split uses 18,000 for training, 3,000 for calibration, 3,000 for model selection and threshold selection, and 6,000 for final testing. Training-only EDA is in the evaluation JSON and notebook. The models use 19 financial inputs and six derived variables. Training derives outlier caps and missing-value medians within each fold. ID and demographic fields are excluded from inference.

Optuna tunes four class-weighted classifiers with three-fold stratified cross-validation and average precision. A sigmoid calibrator fits on a separate split. Validation average precision selects the champion, and F1 selects the default manual-review threshold. All classifiers are then evaluated once on the test split. [UCI source](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · [Dataset card](docs/dataset.md) · [Model card](docs/model-card.md)

## Evaluation

The local run is recorded in [reports/evaluation.json](reports/evaluation.json), including all confusion matrices, ROC and calibration curve coordinates, fairness audit, drift-independent evaluation and SHAP summary.

Run `2a424f00e3784281b616236334da06c4` selected **XGBoost** with validation average precision **0.5473**. Its default review threshold is **28%**.

| Model | ROC-AUC | Average precision | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7593 | 0.5137 | 0.5136 | 0.5561 | 0.5340 | 0.1395 |
| Random Forest | 0.7857 | 0.5680 | 0.4747 | 0.6225 | 0.5386 | 0.1332 |
| XGBoost | 0.7908 | 0.5805 | 0.5228 | 0.5870 | 0.5531 | 0.1317 |
| LightGBM | 0.7896 | 0.5766 | 0.5457 | 0.5674 | 0.5563 | 0.1320 |

The table summarizes the independent test set of 6,000 records. Average precision is the reported summary of the precision-recall curve.

## Run locally on Windows

Use Python 3.12 and Node.js 22 from a PowerShell terminal opened in this repository. Invoke the environment's Python directly to avoid activation-policy issues.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
& $python -m src.train --trials 5
& $python -m pytest -q
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
& $python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000) and [Swagger UI](http://127.0.0.1:8000/docs). Start with **Risk assessment → Load example**. Download the synthetic CSV template on Batch prediction for a batch example. Use a second terminal for local experiment tracking with `& .\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000`.

The default app database is SQLite. Supply a `postgresql+psycopg://` database URL to use PostgreSQL. Copy `.env.example` into `.env` to customize app settings. Set `$env:MLFLOW_TRACKING_URI` in the training terminal to use a separate tracking server. Predictions persist only when calling single or batch scoring. Other inference flows are read-only.

## API

| Method and path | Function |
|---|---|
| GET /api/health | Database check and model artifact availability |
| POST /api/predict | Score and persist one credit profile |
| POST /api/batch | Score and persist an array of 1–500 profiles |
| GET /api/explain | Global mean absolute SHAP |
| POST /api/explain | Individual SHAP waterfall data |
| POST /api/what-if | Compare baseline and scenario profiles |
| GET /api/metrics | Test metrics, fairness and global explanations |
| GET /api/portfolio | Current model prediction aggregates |
| GET /api/monitoring | Input and probability drift, plus labeled performance |
| GET /api/history | Recent prediction metadata |
| PUT /api/history/{id}/label | Record an observed binary outcome |
| GET /api/policy | Read current risk policy |
| PUT /api/policy | Update ordered tiers and review/drift thresholds |

## Screenshots

![Dashboard overview](reports/overview.png)

![Individual risk assessment](reports/assessment.png)

![Model comparison](reports/performance.png)

![Mobile risk assessment](reports/mobile.png)

## Docker and AWS

Train first so the active model bundle exists before building the image. Choose an alphanumeric local PostgreSQL password in the terminal before running Compose.

```powershell
$env:POSTGRES_PASSWORD = Read-Host "Local PostgreSQL password"
docker compose up --build
```

The dashboard binds to localhost on port 8000 and PostgreSQL uses a persistent Docker volume. The [AWS deployment runbook](docs/aws.md) describes an ECR, Fargate and RDS deployment. See [verification status](docs/verification.md) for environments tested.

## Responsible use and future work

Historical performance can change across populations and time periods. The dashboard shows associations in model output, and scenario results require human interpretation. The demonstration assumes trusted local users. Public or organizational use would need authentication, role-based authorization, a retention policy, prospective validation, and review by appropriate stakeholders. Future extensions include confidence intervals for subgroup comparisons and threshold selection tied to measured review costs.

## Repository and publication

- `src/` contains features, modeling, evaluation, and explanations.
- `backend/` contains inference, policy, portfolio, monitoring, and database routes.
- `frontend/` contains the ten-screen dashboard.
- `data/`, `models/`, `notebooks/`, and `reports/` hold data instructions, model outputs, EDA and verified results.
- `docs/`, `scripts/`, `tests/`, and `.github/workflows/` contain technical documentation, execution scripts, tests and CI.

To publish, create an empty GitHub repository, then from the project root run:

```powershell
git init -b main
git add .
git status --short
git commit -m "Build CreditLens AI credit risk platform"
git remote add origin https://github.com/YOUR-USERNAME/CreditLens-AI.git
git push -u origin main
```

The ignore file excludes local databases, raw source data, artifacts and secrets. The report and screenshots are versionable. [30 interview questions and answers](docs/interview.md) · [MIT license](LICENSE)
