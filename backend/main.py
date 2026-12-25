"""CreditLens storage, inference and reporting API."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated
from uuid import uuid4
import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, create_model
from sqlalchemy import JSON, Column, Float, Integer, MetaData, String, Table, create_engine, select, text, update

from src.evaluation import evaluate, histogram, probabilities, psi
from src.explain import explain
from src.features import BILLS, FIELDS, NAMES, PAYMENTS, STATUS, engineer

load_dotenv()
logger = logging.getLogger("uvicorn.error")
root = Path(os.getenv("CREDITLENS_MODELS", "models"))
db = create_engine(os.getenv("DATABASE_URL", "sqlite:///creditlens.db"))
metadata = MetaData()
events = Table("predictions", metadata,
    Column("id", String(36), primary_key=True), Column("created", String(40), nullable=False),
    Column("version", String(64), nullable=False, index=True), Column("probability", Float, nullable=False),
    Column("tier", String(20), nullable=False), Column("review", Integer, nullable=False),
    Column("threshold", Float, nullable=False), Column("bins", JSON, nullable=False),
    Column("label", Integer))
settings = Table("policy", metadata, Column("id", Integer, primary_key=True), Column("values", JSON))
metadata.create_all(db)
app = FastAPI(title="CreditLens AI", summary="Educational decision support for next-month credit card default", version="1.0")
_bundle = None


def get_bundle():
    global _bundle
    if _bundle is not None:
        return _bundle
    pointer = root / "active.txt"
    if not pointer.exists():
        raise HTTPException(503, "Train a model with python -m src.train, then retry.")
    artifact = pointer.read_text(encoding="utf-8").strip()
    if Path(artifact).name != artifact:
        raise HTTPException(503, "Invalid model artifact pointer.")
    _bundle = joblib.load(root / artifact)
    return _bundle


def model_input(field):
    if field in STATUS:
        return int, Field(ge=-2, le=9)
    if field == "LIMIT_BAL":
        return float, Field(gt=0, le=10_000_000, allow_inf_nan=False)
    return float, Field(ge=-10_000_000 if field in BILLS else 0, le=10_000_000, allow_inf_nan=False)


Applicant = create_model("Applicant", __config__=ConfigDict(extra="forbid"),
                         **{field:model_input(field) for field in FIELDS})


class Scenario(BaseModel):
    baseline: Applicant
    scenario: Applicant


class Policy(BaseModel):
    moderate: float = Field(.20, gt=0, lt=1)
    high: float = Field(.40, gt=0, lt=1)
    critical: float = Field(.65, gt=0, lt=1)
    review: float | None = Field(None, gt=0, lt=1)
    drift: float = Field(.20, gt=0, le=5)
    min_monitoring_count: int = Field(50, ge=10, le=5000)


class Outcome(BaseModel):
    defaulted: int = Field(ge=0, le=1)


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": [
        {"field": ".".join(map(str, error["loc"])), "message": error["msg"]}
        for error in exc.errors()
    ]})


def policy():
    with db.connect() as conn:
        stored = conn.execute(select(settings.c["values"]).where(settings.c.id == 1)).scalar()
    return Policy.model_validate(stored) if stored else Policy()


def assessment(p, bundle, rules):
    boundaries = [rules.moderate, rules.high, rules.critical]
    tier = ["Low", "Moderate", "High", "Critical"][int(np.searchsorted(boundaries, p, side="right"))]
    threshold = bundle["threshold"] if rules.review is None else rules.review
    review = p >= threshold
    return dict(probability=float(p), score=round(float(p)*100,1), tier=tier,
                review=bool(review), threshold=threshold, version=bundle["version"],
                summary=f"{tier} estimated risk of next-month credit card default. " +
                        ("Manual review suggested." if review else "Below the current manual-review threshold."))


def predict(items, persist):
    bundle, rules = get_bundle(), policy()
    frame = pd.DataFrame([item.model_dump() for item in items])
    signals = engineer(frame)
    results, writes = [], []
    for index, p in enumerate(probabilities(bundle, frame)):
        result = assessment(p, bundle, rules)
        result["indicators"] = {name:float(signals.iloc[index][name])
                                for name in ("latest_utilization","months_behind","payment_to_bill")}
        if persist:
            result["id"] = str(uuid4())
            bins = {field:int(np.searchsorted(ref["cuts"],frame.iloc[index][field],side="right"))
                    for field,ref in bundle["reference"].items()}
            writes.append(dict(id=result["id"], created=datetime.now(timezone.utc).isoformat(),
                               version=bundle["version"], probability=float(p), tier=result["tier"],
                               review=int(result["review"]), threshold=result["threshold"], bins=bins))
        results.append(result)
    if writes:
        with db.begin() as conn:
            conn.execute(events.insert(), writes)
        logger.info('{"event":"predictions_saved","count":%d,"version":"%s"}',len(writes),bundle["version"])
    return results


@app.get("/api/health")
def health():
    with db.connect() as conn:
        conn.execute(text("SELECT 1"))
    return dict(status="ok", model_ready=_bundle is not None or (root/"active.txt").is_file())


@app.post("/api/predict")
def single(item: Applicant):
    return predict([item], True)[0]


@app.post("/api/batch")
def batch(items: Annotated[list[Applicant], Field(min_length=1,max_length=500)]):
    return predict(items, True)


@app.get("/api/explain")
def global_explanation():
    return get_bundle()["report"]["global_shap"]


@app.post("/api/explain")
def local_explanation(item: Applicant):
    bundle = get_bundle()
    frame = pd.DataFrame([item.model_dump()])
    values, base, units = explain(bundle["pipeline"],bundle["background"],frame,bundle["calibrator"])
    order = np.argsort(-np.abs(values[0]))
    contributors = [dict(feature=NAMES[i], value=float(values[0,i])) for i in order]
    first = contributors[0]
    return dict(base=float(base[0]), output=float(base[0]+values[0].sum()), units=units,
                contributors=contributors, prediction=predict([item],False)[0],
                narrative=f"{first['feature']} had the strongest attribution and moved the model output " +
                          ("higher." if first["value"] > 0 else "lower." if first["value"] < 0 else "by zero.") +
                          " Attributions describe model associations.")


@app.post("/api/what-if")
def what_if(body: Scenario):
    original, modified = predict([body.baseline, body.scenario], False)
    candidates = [body.baseline.model_copy(update={"PAY_AMT1": body.baseline.PAY_AMT1 + additional})
                  for additional in (500,1000,2500,5000) if body.baseline.PAY_AMT1+additional <= 10_000_000]
    alternatives = predict(candidates,False) if candidates else []
    lower = [dict(payment=candidate.PAY_AMT1, probability=score["probability"],
                  crosses_review_threshold=original["review"] and not score["review"])
             for candidate,score in zip(candidates, alternatives) if score["probability"] < original["probability"]]
    return dict(baseline=original, scenario=modified, delta=modified["probability"]-original["probability"],
                alternatives=lower, note="Hypothetical model sensitivity only. Historical fields are held fixed.")


@app.get("/api/metrics")
def metrics():
    return get_bundle()["report"]


@app.get("/api/policy")
def read_policy():
    return policy()


@app.put("/api/policy")
def change_policy(new: Policy):
    if not new.moderate < new.high < new.critical:
        raise HTTPException(422,"Thresholds must increase from Moderate to Critical.")
    from sqlalchemy.dialects.postgresql import insert as postgres_insert
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert
    insert = postgres_insert if db.dialect.name == "postgresql" else sqlite_insert
    values = new.model_dump()
    query = insert(settings).values(id=1,values=values)
    with db.begin() as conn:
        conn.execute(query.on_conflict_do_update(index_elements=["id"],set_={"values":values}))
    return new


@app.get("/api/history")
def history(limit: int = 100):
    limit = max(1,min(limit,1000))
    with db.connect() as conn:
        return [dict(row) for row in conn.execute(select(events).order_by(events.c.created.desc()).limit(limit)).mappings()
                for row in [{k:v for k,v in row.items() if k != "bins"}]]


@app.put("/api/history/{prediction_id}/label")
def assign_label(prediction_id: str, outcome: Outcome):
    with db.begin() as conn:
        result = conn.execute(update(events).where(events.c.id==prediction_id).values(label=outcome.defaulted))
        if result.rowcount == 0:
            raise HTTPException(404,"Prediction ID not found.")
    return outcome


def current_events(bundle):
    with db.connect() as conn:
        return conn.execute(select(events).where(events.c.version==bundle["version"])
                            .order_by(events.c.created.desc()).limit(5000)).mappings().all()


@app.get("/api/portfolio")
def portfolio():
    bundle = get_bundle()
    rows = current_events(bundle)
    p = [row["probability"] for row in rows]
    tiers = Counter(row["tier"] for row in rows)
    return dict(count=len(rows), average_probability=float(np.mean(p)) if p else None,
                review_count=sum(row["review"] for row in rows), distribution=histogram(p),
                tiers={tier:tiers[tier] for tier in ("Low","Moderate","High","Critical")}, window=5000)


@app.get("/api/monitoring")
def monitor():
    bundle, rules = get_bundle(), policy()
    rows = current_events(bundle)
    report = dict(count=len(rows), minimum=rules.min_monitoring_count, threshold=rules.drift,
                  version=bundle["version"], drift=[], probability_psi=None, observed_performance=None)
    if len(rows) >= rules.min_monitoring_count:
        for key, reference in bundle["reference"].items():
            observed = np.bincount([row["bins"][key] for row in rows], minlength=len(reference["counts"]))
            value = psi(reference["counts"], observed)
            report["drift"].append(dict(feature=key,psi=value,alert=value>=rules.drift))
        report["probability_psi"] = psi(bundle["probability_reference"],histogram([r["probability"] for r in rows]))
    labels = [row for row in rows if row["label"] is not None]
    report["label_count"] = len(labels)
    report["performance_threshold"] = bundle["threshold"]
    if labels:
        report["observed_performance"] = evaluate([r["label"] for r in labels],
                         np.array([r["probability"] for r in labels]),bundle["threshold"])
    return report


dist = Path(os.getenv("CREDITLENS_FRONTEND", "frontend/dist"))
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
