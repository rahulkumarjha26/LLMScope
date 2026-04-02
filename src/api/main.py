import os
import json
from typing import Optional
from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

from src.tracer.models import init_db, Trace, QualityEvaluation
from src.metrics.metrics_calculator import MetricsCalculator
from src.alerts.alert_manager import AlertManager

load_dotenv()

app = FastAPI(title="LLMScope API")

db_path = os.getenv("LLMSCOPE_DB_PATH", "llmscope.db")
engine = init_db(db_path)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/metrics/overview")
def get_overview(project: Optional[str] = None, hours: int = 24, db=Depends(get_db)):
    calc = MetricsCalculator(db)
    return calc.get_overview_metrics(project, hours)

@app.get("/metrics/timeseries")
def get_timeseries(project: Optional[str] = None, hours: int = 24, granularity: str = "hour", db=Depends(get_db)):
    calc = MetricsCalculator(db)
    df = calc.get_timeseries_metrics(project, hours, granularity)
    # Convert dates to string for JSON serialization
    if not df.empty:
        df['time_group'] = df['time_group'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    return df.to_dict(orient="records")

@app.get("/metrics/models")
def get_models(project: Optional[str] = None, hours: int = 24, db=Depends(get_db)):
    calc = MetricsCalculator(db)
    df = calc.get_model_comparison(project, hours)
    return df.to_dict(orient="records")

@app.get("/metrics/costs")
def get_costs(project: Optional[str] = None, hours: int = 24, db=Depends(get_db)):
    calc = MetricsCalculator(db)
    return calc.get_cost_breakdown(project, hours)

@app.get("/metrics/quality")
def get_quality(project: Optional[str] = None, hours: int = 24, db=Depends(get_db)):
    calc = MetricsCalculator(db)
    return calc.get_quality_distribution(project, hours)

@app.get("/metrics/errors")
def get_errors(project: Optional[str] = None, hours: int = 24, db=Depends(get_db)):
    calc = MetricsCalculator(db)
    return calc.get_error_analysis(project, hours)

@app.get("/alerts")
def get_alerts(project: Optional[str] = None, severity: Optional[str] = None, limit: int = 50, db=Depends(get_db)):
    am = AlertManager(db)
    return am.get_active_alerts(project, severity, limit)

@app.post("/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: str, db=Depends(get_db)):
    am = AlertManager(db)
    success = am.acknowledge_alert(alert_id)
    if not success:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"status": "acknowledged"}

@app.get("/traces")
def get_traces(project: Optional[str] = None, limit: int = 50, offset: int = 0, model: Optional[str] = None, status: Optional[str] = None, db=Depends(get_db)):
    query = db.query(Trace)
    if project:
        query = query.filter(Trace.project_name == project)
    if model:
        query = query.filter(Trace.model == model)
    if status:
        query = query.filter(Trace.status == status)
        
    query = query.order_by(Trace.timestamp.desc())
    traces = query.offset(offset).limit(limit).all()
    
    result = []
    for t in traces:
        result.append({
            "trace_id": t.trace_id,
            "timestamp": t.timestamp.isoformat(),
            "model": t.model,
            "latency_ms": t.latency_ms,
            "tokens": t.total_tokens,
            "cost_usd": t.cost_usd,
            "status": t.status
        })
    return result

@app.get("/traces/{trace_id}")
def get_trace(trace_id: str, db=Depends(get_db)):
    t = db.query(Trace).filter(Trace.trace_id == trace_id).first()
    if not t:
        raise HTTPException(status_code=404, detail="Trace not found")
        
    eval_row = db.query(QualityEvaluation).filter(QualityEvaluation.trace_id == trace_id).first()
    
    eval_dict = {}
    if eval_row:
        eval_dict = {
            "overall_quality_score": eval_row.overall_quality_score,
            "relevance_score": eval_row.relevance_score,
            "hallucination_score": eval_row.hallucination_score,
            "toxicity_score": eval_row.toxicity_score,
            "coherence_score": eval_row.coherence_score,
            "helpfulness_score": eval_row.helpfulness_score,
            "evaluation_reasoning": eval_row.evaluation_reasoning
        }
        
    return {
        "trace": {
            "trace_id": t.trace_id,
            "timestamp": t.timestamp.isoformat(),
            "model": t.model,
            "input_prompt": t.input_prompt,
            "output_response": t.output_response,
            "latency_ms": t.latency_ms,
            "tokens": t.total_tokens,
            "cost_usd": t.cost_usd,
            "status": t.status,
            "error_message": t.error_message,
        },
        "evaluation": eval_dict
    }
