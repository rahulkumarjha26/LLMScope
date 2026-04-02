import datetime
import pandas as pd
from typing import List
from sqlalchemy import func
from src.tracer.models import Trace, QualityEvaluation

class MetricsCalculator:
    def __init__(self, db_session):
        self.session = db_session

    def _get_base_query(self, model_class, project_name: str, hours: int, time_col=None):
        if time_col is None:
            time_col = model_class.timestamp
        time_threshold = datetime.datetime.utcnow() - datetime.timedelta(hours=hours)
        query = self.session.query(model_class).filter(time_col >= time_threshold)
        if project_name and project_name != "all" and hasattr(model_class, 'project_name'):
            query = query.filter(model_class.project_name == project_name)
        return query

    def get_overview_metrics(self, project_name: str = None, hours: int = 24) -> dict:
        traces_query = self.session.query(
            Trace.trace_id, Trace.status, Trace.latency_ms, 
            Trace.total_tokens, Trace.cost_usd, Trace.model
        )
        time_threshold = datetime.datetime.utcnow() - datetime.timedelta(hours=hours)
        traces_query = traces_query.filter(Trace.timestamp >= time_threshold)
        
        if project_name and project_name != "all":
            traces_query = traces_query.filter(Trace.project_name == project_name)
            
        df = pd.read_sql(traces_query.statement, self.session.bind)
        
        if df.empty:
            return {
                "total_traces": 0, "success_rate": 0.0, "error_rate": 0.0,
                "avg_latency_ms": 0.0, "p50_latency_ms": 0.0, "p95_latency_ms": 0.0, "p99_latency_ms": 0.0,
                "total_tokens": 0, "total_cost_usd": 0.0, "avg_cost_per_call": 0.0,
                "avg_quality_score": 0.0, "avg_hallucination_score": 0.0,
                "unique_models_used": [], "traces_per_hour": 0.0
            }

        total_traces = len(df)
        successes = len(df[df['status'] == 'success'])
        
        # Get quality
        q_query = self.session.query(QualityEvaluation.overall_quality_score, QualityEvaluation.hallucination_score)
        q_query = q_query.filter(QualityEvaluation.timestamp >= time_threshold)
        # Assuming we can join or just take overall for time window for simplicity
        q_df = pd.read_sql(q_query.statement, self.session.bind)
        
        avg_quality = q_df['overall_quality_score'].mean() if not q_df.empty else 0.0
        avg_hallucination = q_df['hallucination_score'].mean() if not q_df.empty else 0.0

        return {
            "total_traces": total_traces,
            "success_rate": (successes / total_traces) * 100 if total_traces > 0 else 0,
            "error_rate": ((total_traces - successes) / total_traces) * 100 if total_traces > 0 else 0,
            "avg_latency_ms": df['latency_ms'].mean(),
            "p50_latency_ms": df['latency_ms'].quantile(0.50),
            "p95_latency_ms": df['latency_ms'].quantile(0.95),
            "p99_latency_ms": df['latency_ms'].quantile(0.99),
            "total_tokens": int(df['total_tokens'].sum()),
            "total_cost_usd": float(df['cost_usd'].sum()),
            "avg_cost_per_call": float(df['cost_usd'].mean()),
            "avg_quality_score": float(avg_quality),
            "avg_hallucination_score": float(avg_hallucination),
            "unique_models_used": df['model'].unique().tolist(),
            "traces_per_hour": total_traces / hours if hours > 0 else total_traces
        }

    def get_timeseries_metrics(self, project_name: str = None, hours: int = 24, granularity: str = "hour") -> pd.DataFrame:
        query = self._get_base_query(Trace, project_name, hours)
        df = pd.read_sql(query.statement, self.session.bind)
        if df.empty:
            return pd.DataFrame()
            
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        if granularity == "hour":
            df['time_group'] = df['timestamp'].dt.floor('H')
        else:
            df['time_group'] = df['timestamp'].dt.floor('D')
            
        # Error count
        df['is_error'] = df['status'].apply(lambda x: 1 if x == 'error' else 0)
        
        grouped = df.groupby('time_group').agg(
            total_traces=('trace_id', 'count'),
            avg_latency=('latency_ms', 'mean'),
            p95_latency=('latency_ms', lambda x: x.quantile(0.95) if not x.empty else 0),
            total_tokens=('total_tokens', 'sum'),
            total_cost=('cost_usd', 'sum'),
            error_count=('is_error', 'sum')
        ).reset_index()
        
        # Merge quality scores if possible, though grouping by timestamp is tricky if we don't have Trace join
        # Just return trace TS for now
        return grouped

    def get_model_comparison(self, project_name: str = None, hours: int = 24) -> pd.DataFrame:
        query = self._get_base_query(Trace, project_name, hours)
        df = pd.read_sql(query.statement, self.session.bind)
        if df.empty:
            return pd.DataFrame()
            
        df['is_error'] = df['status'].apply(lambda x: 1 if x == 'error' else 0)
        
        grouped = df.groupby('model').agg(
            total_calls=('trace_id', 'count'),
            avg_latency=('latency_ms', 'mean'),
            total_cost=('cost_usd', 'sum'),
            avg_cost=('cost_usd', 'mean'),
            error_count=('is_error', 'sum')
        ).reset_index()
        
        grouped['error_rate'] = (grouped['error_count'] / grouped['total_calls']) * 100
        return grouped

    def get_cost_breakdown(self, project_name: str = None, hours: int = 24) -> dict:
        query = self._get_base_query(Trace, project_name, hours)
        df = pd.read_sql(query.statement, self.session.bind)
        if df.empty:
            return {"total_cost": 0.0, "by_model": {}, "by_day": {}, "projected_monthly": 0.0, "top_expensive_traces": []}
            
        total_cost = float(df['cost_usd'].sum())
        by_model = df.groupby('model')['cost_usd'].sum().to_dict()
        
        df['date_str'] = pd.to_datetime(df['timestamp']).dt.date.astype(str)
        by_day = df.groupby('date_str')['cost_usd'].sum().to_dict()
        
        projected_monthly = total_cost * (720 / hours) if hours > 0 else 0
        
        top_expensive = df.nlargest(10, 'cost_usd')[['trace_id', 'model', 'cost_usd', 'total_tokens', 'timestamp']].to_dict('records')
        
        return {
            "total_cost": total_cost,
            "by_model": by_model,
            "by_day": by_day,
            "projected_monthly": projected_monthly,
            "top_expensive_traces": [
                 {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in row.items()}
                 for row in top_expensive
            ]
        }

    def get_quality_distribution(self, project_name: str = None, hours: int = 24) -> dict:
        time_threshold = datetime.datetime.utcnow() - datetime.timedelta(hours=hours)
        # Ideally join Trace and QualityEvaluation to filter by project, 
        # for simplicity let's pull QualityEvaluation in time window
        q_df = pd.read_sql(self.session.query(QualityEvaluation).filter(QualityEvaluation.timestamp >= time_threshold).statement, self.session.bind)
        
        if q_df.empty:
            return {"overall": [], "hallucination": [], "radar": {}}
            
        radar = {
            "relevance": q_df['relevance_score'].mean(),
            "hallucination": q_df['hallucination_score'].mean(),
            "toxicity": q_df['toxicity_score'].mean(),
            "coherence": q_df['coherence_score'].mean(),
            "helpfulness": q_df['helpfulness_score'].mean()
        }
        
        return {
            "overall": q_df['overall_quality_score'].fillna(0).tolist(),
            "hallucination": q_df['hallucination_score'].fillna(0).tolist(),
            "radar": {k: float(v) if pd.notnull(v) else 0.0 for k, v in radar.items()}
        }

    def get_error_analysis(self, project_name: str = None, hours: int = 24) -> dict:
        query = self._get_base_query(Trace, project_name, hours)
        query = query.filter(Trace.status == 'error')
        df = pd.read_sql(query.statement, self.session.bind)
        
        total_query = self._get_base_query(Trace, project_name, hours)
        total_count = total_query.count()
        
        if df.empty:
            return {"total_errors": 0, "error_rate": 0.0, "by_error_type": {}, "by_model": {}, "recent_errors": []}
            
        total_errors = len(df)
        error_rate = (total_errors / total_count) * 100 if total_count > 0 else 0
        
        # Simple extraction of first word of error as type
        df['error_type'] = df['error_message'].apply(lambda x: x.split(':')[0] if isinstance(x, str) else "Unknown")
        
        by_error_type = df.groupby('error_type').size().to_dict()
        by_model = df.groupby('model').size().to_dict()
        
        recent = df.nlargest(10, 'timestamp')[['trace_id', 'model', 'error_message', 'timestamp']].to_dict('records')
        
        return {
            "total_errors": total_errors,
            "error_rate": error_rate,
            "by_error_type": by_error_type,
            "by_model": by_model,
            "recent_errors": [
                 {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in row.items()}
                 for row in recent
            ]
        }
