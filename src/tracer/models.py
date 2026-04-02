import datetime
from sqlalchemy import Column, String, Text, Integer, Float, Boolean, DateTime, Date, JSON, create_engine
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class Trace(Base):
    """
    Table: traces
    """
    __tablename__ = 'traces'

    trace_id = Column(String, primary_key=True)
    project_name = Column(String, index=True)
    span_name = Column(String)
    model = Column(String)
    provider = Column(String)
    input_prompt = Column(Text)
    output_response = Column(Text)
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    total_tokens = Column(Integer)
    cost_usd = Column(Float)
    latency_ms = Column(Float)
    status = Column(String) # success/error
    error_message = Column(Text, nullable=True)
    tags = Column(String) # JSON array of string tags
    metadata_json = Column(Text) # JSON metadata
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    date = Column(Date, index=True)
    hour = Column(Integer)

class QualityEvaluation(Base):
    """
    Table: quality_evaluations
    """
    __tablename__ = 'quality_evaluations'

    eval_id = Column(String, primary_key=True)
    trace_id = Column(String, index=True) # Usually a foreign key, but index is fine for simple ops
    relevance_score = Column(Float, nullable=True)
    hallucination_score = Column(Float, nullable=True)
    toxicity_score = Column(Float, nullable=True)
    coherence_score = Column(Float, nullable=True)
    helpfulness_score = Column(Float, nullable=True)
    overall_quality_score = Column(Float)
    evaluation_reasoning = Column(Text)
    evaluator_model = Column(String)
    evaluation_cost_usd = Column(Float)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

class Alert(Base):
    """
    Table: alerts
    """
    __tablename__ = 'alerts'

    alert_id = Column(String, primary_key=True)
    alert_type = Column(String, index=True)
    severity = Column(String) # warning/critical
    message = Column(Text)
    metric_name = Column(String)
    metric_value = Column(Float)
    threshold = Column(Float)
    trace_id = Column(String, nullable=True)
    acknowledged = Column(Boolean, default=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)

def init_db(db_path: str):
    """Initialize the database and return the engine."""
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    return engine
