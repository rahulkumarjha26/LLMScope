import uuid
import datetime
from sqlalchemy import func
from typing import List
from src.tracer.models import Alert

class AlertManager:
    def __init__(self, db_session):
        """Initialize with database session and default thresholds."""
        self.session = db_session
        self.thresholds = {
            "latency_warning": 5000.0,
            "latency_critical": 15000.0,
            "cost_warning_per_call": 0.10,
            "cost_critical_per_call": 0.50,
            "hallucination_warning": 0.5,
            "hallucination_critical": 0.8,
            "quality_warning": 0.4,
            "error_rate_warning": 0.10, # 10%
            "error_rate_critical": 0.25 # 25%
        }

    def check_and_create_alerts(self, trace_data: dict, evaluation: dict = None) -> List[dict]:
        """Check trace against thresholds and create alerts if needed."""
        created_alerts = []
        
        def _add_alert(alert_type, severity, message, metric_name, metric_value, threshold):
            alert = Alert(
                alert_id=str(uuid.uuid4()),
                alert_type=alert_type,
                severity=severity,
                message=message,
                metric_name=metric_name,
                metric_value=metric_value,
                threshold=threshold,
                trace_id=trace_data.get("trace_id"),
                timestamp=datetime.datetime.utcnow(),
                acknowledged=False
            )
            self.session.add(alert)
            created_alerts.append(alert)

        # 1. Latency Alerts
        latency = trace_data.get("latency_ms", 0)
        if latency >= self.thresholds["latency_critical"]:
            _add_alert("high_latency", "critical", f"Critical latency detected: {latency:.2f}ms", "latency_ms", latency, self.thresholds["latency_critical"])
        elif latency >= self.thresholds["latency_warning"]:
            _add_alert("high_latency", "warning", f"High latency detected: {latency:.2f}ms", "latency_ms", latency, self.thresholds["latency_warning"])

        # 2. Cost Alerts
        cost = trace_data.get("cost_usd", 0)
        if cost >= self.thresholds["cost_critical_per_call"]:
            _add_alert("high_cost", "critical", f"Critical cost detected: ${cost:.4f}", "cost_usd", cost, self.thresholds["cost_critical_per_call"])
        elif cost >= self.thresholds["cost_warning_per_call"]:
            _add_alert("high_cost", "warning", f"High cost detected: ${cost:.4f}", "cost_usd", cost, self.thresholds["cost_warning_per_call"])

        # 3. Quality Alerts
        if evaluation:
            hallucination = evaluation.get("hallucination_score", 0)
            if hallucination >= self.thresholds["hallucination_critical"]:
                _add_alert("hallucination", "critical", f"Critical hallucination risk: {hallucination:.2f}", "hallucination_score", hallucination, self.thresholds["hallucination_critical"])
            elif hallucination >= self.thresholds["hallucination_warning"]:
                _add_alert("hallucination", "warning", f"High hallucination risk: {hallucination:.2f}", "hallucination_score", hallucination, self.thresholds["hallucination_warning"])

            quality = evaluation.get("overall_quality_score", 1.0)
            if quality <= self.thresholds["quality_warning"]:
                _add_alert("low_quality", "warning", f"Low quality response: {quality:.2f}", "overall_quality_score", quality, self.thresholds["quality_warning"])

        # 4. Error Rates (We do a simple rolling check - actually maybe better done by an aggregator, 
        # but we can do a quick check here if needed. For now, just flag single errors as warnings potentially)
        if trace_data.get("status") == "error":
            # Just create a general error alert for this trace to keep it simple, 
            # though true error rate requires aggregated checking.
            _add_alert("error", "warning", f"Error in LLM call: {trace_data.get('error_message')}", "status", 1.0, 0.0)

        if created_alerts:
            self.session.commit()
            
        return [
            {
                "alert_id": a.alert_id, "alert_type": a.alert_type, "severity": a.severity, 
                "message": a.message, "trace_id": a.trace_id
            } for a in created_alerts
        ]

    def get_active_alerts(self, project_name: str = None, severity: str = None, limit: int = 50) -> List[dict]:
        """Fetch active (unacknowledged) alerts."""
        query = self.session.query(Alert).filter(Alert.acknowledged == False)
        
        if severity:
            query = query.filter(Alert.severity == severity)
            
        alerts = query.order_by(Alert.timestamp.desc()).limit(limit).all()
        
        return [{
            "alert_id": a.alert_id,
            "alert_type": a.alert_type,
            "severity": a.severity,
            "message": a.message,
            "metric_name": a.metric_name,
            "metric_value": a.metric_value,
            "threshold": a.threshold,
            "trace_id": a.trace_id,
            "timestamp": a.timestamp.isoformat()
        } for a in alerts]

    def acknowledge_alert(self, alert_id: str) -> bool:
        """Mark alert as acknowledged."""
        alert = self.session.query(Alert).filter(Alert.alert_id == alert_id).first()
        if alert:
            alert.acknowledged = True
            self.session.commit()
            return True
        return False

    def get_alert_summary(self, hours: int = 24) -> dict:
        """Return generic summary of alerts."""
        time_threshold = datetime.datetime.utcnow() - datetime.timedelta(hours=hours)
        
        query = self.session.query(Alert).filter(Alert.timestamp >= time_threshold)
        
        total = query.count()
        critical = query.filter(Alert.severity == "critical").count()
        warning = query.filter(Alert.severity == "warning").count()
        
        # Count by type
        by_type_rows = self.session.query(Alert.alert_type, func.count(Alert.alert_id)).\
            filter(Alert.timestamp >= time_threshold).\
            group_by(Alert.alert_type).all()
            
        by_type = {row[0]: row[1] for row in by_type_rows}
        
        return {
            "total_alerts": total,
            "critical": critical,
            "warning": warning,
            "by_type": by_type,
            "trend": "stable" # simplification
        }
