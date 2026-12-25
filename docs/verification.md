# Verification status

The local CPU run used Windows and Python 3.12.16. It downloaded the official UCI archive, trained all four candidates with five Optuna trials each, saved the selected bundle and persisted the parent and nested experiment runs to SQLite-backed MLflow. The final holdout report and the serving bundle share the same run ID.

- **Python suite** · 5 passed. Includes preprocessing, probability metrics, drift, health and OpenAPI, input validation, policy persistence, scoring, batch, explanations, scenario analysis, history, outcome recording and monitoring.
- **Frontend build** · Vite production build succeeded. Vite reported a 551 kB uncompressed chart chunk.
- **Browser verification** · Playwright Chromium exercised all ten pages, mobile navigation at 390 px, individual and batch scoring, SHAP, simulation, chart rendering, outcome entry, policy updates and downloads. Screenshots use the trained model and an isolated verification database.
- **Local API and SQLite** · Uvicorn started successfully on Windows. Integration tests used a temporary SQLite database and the trained bundle.
- **Docker and PostgreSQL** · Compose and PostgreSQL connection support are implemented. The Windows host did not have the Docker CLI, so the container build and PostgreSQL integration were not exercised locally.
- **GitHub Actions and AWS** · Workflow and deployment configuration are included. They were not executed against a remote repository or AWS account.

The prototype assumes a trusted local user. Input drift uses training quantile bins and the latest 5,000 active-version predictions, with a configurable minimum sample size. Monitoring reports performance for the subset with recorded outcomes.
