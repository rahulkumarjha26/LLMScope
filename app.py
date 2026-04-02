import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

from src.tracer.models import init_db, Trace
from src.metrics.metrics_calculator import MetricsCalculator
from src.alerts.alert_manager import AlertManager

load_dotenv()

st.set_page_config(page_title="LLMScope", page_icon="📡", layout="wide")

# Theme settings for Plotly
PLOTLY_THEME = "plotly_dark"

db_path = os.getenv("LLMSCOPE_DB_PATH", "llmscope.db")

@st.cache_resource
def get_engine():
    return init_db(db_path)

engine = get_engine()
SessionLocal = sessionmaker(bind=engine)

def get_session():
    return SessionLocal()

def main():
    st.sidebar.title("📡 LLMScope")
    
    # Project and Time
    project_name = st.sidebar.selectbox("Project", ["all", "default", "demo_project"])
    time_range = st.sidebar.selectbox("Time Range", ["Last 1h", "Last 6h", "Last 24h", "Last 7d", "Last 30d"], index=2)
    
    hours_map = {
        "Last 1h": 1,
        "Last 6h": 6,
        "Last 24h": 24,
        "Last 7d": 24 * 7,
        "Last 30d": 24 * 30
    }
    hours = hours_map[time_range]
    
    page = st.sidebar.radio("Navigation", [
        "📊 Overview", 
        "📈 Performance", 
        "💰 Costs", 
        "🎯 Quality", 
        "🚨 Alerts",
        "🔍 Trace Explorer"
    ])
    
    session = get_session()
    calc = MetricsCalculator(session)
    am = AlertManager(session)
    
    try:
        if page == "📊 Overview":
            render_overview(calc, am, project_name, hours)
        elif page == "📈 Performance":
            render_performance(calc, project_name, hours)
        elif page == "💰 Costs":
            render_costs(calc, project_name, hours)
        elif page == "🎯 Quality":
            render_quality(calc, project_name, hours)
        elif page == "🚨 Alerts":
            render_alerts(am, project_name)
        elif page == "🔍 Trace Explorer":
            render_traces(session, project_name)
            
        # Sidebar Quick Stats
        st.sidebar.markdown("---")
        active_alerts = len(am.get_active_alerts(project_name))
        
        overview = calc.get_overview_metrics(project_name, 24) # Today
        cost_today = overview['total_cost_usd']
        
        alert_text = f"🔴 {active_alerts} Active" if active_alerts > 0 else f"🟢 {active_alerts} Active"
        st.sidebar.metric("Alerts", alert_text)
        st.sidebar.metric("Cost Today", f"${cost_today:.2f}")

    finally:
        session.close()

def render_overview(calc, am, project, hours):
    st.header("📊 Overview")
    metrics = calc.get_overview_metrics(project, hours)
    
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Total Requests", metrics["total_traces"])
    col2.metric("Success Rate", f"{metrics['success_rate']:.1f}%")
    col3.metric("Avg Latency", f"{metrics['avg_latency_ms']:.0f} ms")
    col4.metric("P95 Latency", f"{metrics['p95_latency_ms']:.0f} ms")
    col5.metric("Total Cost", f"${metrics['total_cost_usd']:.2f}")
    col6.metric("Avg Quality", f"{metrics['avg_quality_score']:.2f}")

    ts_df = calc.get_timeseries_metrics(project, hours, "hour")
    
    colA, colB = st.columns(2)
    with colA:
        if not ts_df.empty:
            fig1 = px.area(ts_df, x='time_group', y='total_traces', title="Requests over time", template=PLOTLY_THEME)
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.info("No timeline data")
            
    with colB:
        if not ts_df.empty:
            fig2 = px.line(ts_df, x='time_group', y=['avg_latency', 'p95_latency'], title="Latency over time", template=PLOTLY_THEME)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No latency data")

    b_col1, b_col2 = st.columns(2)
    models_df = calc.get_model_comparison(project, hours)
    with b_col1:
        if not models_df.empty:
            fig3 = px.pie(models_df, values='total_calls', names='model', hole=0.4, title="Requests by Model", template=PLOTLY_THEME)
            st.plotly_chart(fig3, use_container_width=True)
            
    with b_col2:
        if not models_df.empty:
            fig4 = px.bar(models_df, x='total_cost', y='model', orientation='h', title="Cost by Model", template=PLOTLY_THEME)
            st.plotly_chart(fig4, use_container_width=True)

    # Alerts banner
    alerts = am.get_active_alerts(project, limit=5)
    if alerts:
        st.subheader("Recent Active Alerts")
        for a in alerts:
            color = "red" if a['severity'] == "critical" else "orange"
            st.markdown(f"**:{color}[{a['severity'].upper()}]** {a['alert_type']}: {a['message']} (Trace: {a['trace_id']})")

def render_performance(calc, project, hours):
    st.header("📈 Performance Analysis")
    ts_df = calc.get_timeseries_metrics(project, hours, "hour")
    
    # Latency Histogram
    # Note: For demo we just show what we have in models breakdown
    models_df = calc.get_model_comparison(project, hours)
    
    col1, col2 = st.columns(2)
    with col1:
        if not models_df.empty:
            fig = px.bar(models_df, x='model', y='avg_latency', title="Avg Latency by Model", template=PLOTLY_THEME)
            st.plotly_chart(fig, use_container_width=True)
            
    with col2:
        st.subheader("Error Rate")
        if not ts_df.empty and 'error_count' in ts_df.columns:
            fig2 = px.bar(ts_df, x='time_group', y='error_count', title="Errors over time", template=PLOTLY_THEME)
            st.plotly_chart(fig2, use_container_width=True)
            
    errors = calc.get_error_analysis(project, hours)
    if errors["total_errors"] > 0:
        st.subheader("Recent Errors")
        st.dataframe(errors["recent_errors"], use_container_width=True)

def render_costs(calc, project, hours):
    st.header("💰 Costs Analysis")
    costs = calc.get_cost_breakdown(project, hours)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Cost Period", f"${costs['total_cost']:.2f}")
    col2.metric("Projected Monthly", f"${costs['projected_monthly']:.2f}")
    
    # Cost by day
    if costs["by_day"]:
        df = pd.DataFrame(list(costs["by_day"].items()), columns=["Date", "Cost"])
        fig = px.bar(df, x="Date", y="Cost", title="Cost by Day", template=PLOTLY_THEME)
        st.plotly_chart(fig, use_container_width=True)
        
    st.subheader("Top Expensive Traces")
    if costs["top_expensive_traces"]:
        st.dataframe(costs["top_expensive_traces"], use_container_width=True)

def render_quality(calc, project, hours):
    st.header("🎯 Quality Analysis")
    dist = calc.get_quality_distribution(project, hours)
    
    col1, col2 = st.columns(2)
    with col1:
        overall = dist["overall"]
        if overall:
            fig = px.histogram(overall, nbins=20, title="Quality Score Distribution", template=PLOTLY_THEME)
            st.plotly_chart(fig, use_container_width=True)
            
    with col2:
        radar = dist.get("radar", {})
        if radar:
            df = pd.DataFrame(dict(r=list(radar.values()), theta=list(radar.keys())))
            fig2 = px.line_polar(df, r='r', theta='theta', line_close=True, title="Quality Dimensions", template=PLOTLY_THEME)
            fig2.update_traces(fill='toself')
            st.plotly_chart(fig2, use_container_width=True)

def render_alerts(am, project):
    st.header("🚨 Alerts")
    alerts = am.get_active_alerts(project, limit=100)
    
    if alerts:
        st.write(f"Showing {len(alerts)} active alerts.")
        for a in alerts:
            colA, colB = st.columns([4, 1])
            colA.write(f"**{a['severity'].upper()}** - {a['alert_type']}: {a['message']}")
            if colB.button("Ack", key=a['alert_id']):
                am.acknowledge_alert(a['alert_id'])
                st.rerun()
    else:
        st.success("No active alerts!")

def render_traces(session, project):
    st.header("🔍 Trace Explorer")
    
    col1, col2 = st.columns(2)
    status_filter = col1.selectbox("Status", ["All", "success", "error"])
    model_filter = col2.text_input("Filter by model")
    
    query = session.query(Trace)
    if project and project != "all":
        query = query.filter(Trace.project_name == project)
    if status_filter != "All":
        query = query.filter(Trace.status == status_filter)
    if model_filter:
        query = query.filter(Trace.model.like(f"%{model_filter}%"))
        
    query = query.order_by(Trace.timestamp.desc())
    df = pd.read_sql(query.limit(100).statement, session.bind)
    
    if not df.empty:
        st.dataframe(df[['trace_id', 'timestamp', 'model', 'status', 'latency_ms', 'cost_usd', 'total_tokens']], use_container_width=True)
        
        st.subheader("View Trace Details")
        trace_id = st.selectbox("Select Trace to Inspect", df['trace_id'].tolist())
        if trace_id:
            row = df[df['trace_id'] == trace_id].iloc[0]
            st.write(f"**Model:** {row['model']}")
            st.text_area("Prompt", row['input_prompt'], height=150)
            st.text_area("Response", row['output_response'], height=150)
    else:
        st.info("No traces found matching criteria.")

if __name__ == "__main__":
    main()
