## 📈 PROJECT 30: LLM Monitoring & Observability Dashboard — "LLMScope"

```markdown
# BUILD REQUEST: LLM Monitoring & Observability Dashboard — "LLMScope"

## ROLE
You are a senior MLOps/LLMOps engineer building a production-quality
monitoring and observability system for LLM applications. Build the
COMPLETE project from scratch — every file, every function, fully working.

## PROJECT OVERVIEW
Build a monitoring system called "LLMScope" that:
1. Acts as a middleware/decorator that wraps any LLM API call
2. Automatically logs: latency, token usage, cost, model used,
 prompt/response, errors
3. Evaluates response quality (hallucination score, relevance,
 toxicity detection)
4. Stores all traces in a SQLite database
5. Provides a rich Streamlit dashboard for visualization and alerting
6. Includes a FastAPI endpoint for programmatic access to metrics
7. Works with OpenAI, Anthropic, and any LangChain-based LLM calls

This project shows you understand PRODUCTION AI — not just building,
but MONITORING and OPERATING LLM systems.

## TECH STACK (MANDATORY)
- **Monitoring Library**: Custom Python package
- **Database**: SQLite (via sqlite3 + SQLAlchemy)
- **Dashboard**: Streamlit + Plotly
- **API**: FastAPI
- **Quality Evaluation**: OpenAI GPT-4o-mini (for hallucination/relevance
scoring)
- **Alerting**: Simple threshold-based alerts (stored in DB, shown in dashboard)
- **Environment**: python-dotenv

## DETAILED ARCHITECTURE

### 1. Core Tracer (`src/tracer/llm_tracer.py`)

This is the heart of the system — a decorator/context manager that
wraps LLM calls.

```python
class LLMTracer:
  """
  Core tracing class that wraps LLM API calls and logs everything.

  Usage:
      tracer = LLMTracer(db_path="llmscope.db")

      # As decorator:
      @tracer.trace
      def my_llm_call(prompt):
          response = openai.chat.completions.create(...)
          return response

      # As context manager:
      with tracer.span("my_operation") as span:
          response = openai.chat.completions.create(...)
          span.log_input(prompt)
          span.log_output(response)

      # As wrapper for OpenAI client:
      traced_client = tracer.wrap_openai(openai_client)
      response = traced_client.chat.completions.create(...)
      # Automatically traced!
  """

  def __init__(self, db_path: str = "llmscope.db",
      project_name: str = "default",
      auto_evaluate: bool = True,
      evaluation_sample_rate: float = 1.0):
      """
      Initialize tracer.
      - db_path: SQLite database path
      - project_name: group traces by project
      - auto_evaluate: automatically run quality evaluation
      - evaluation_sample_rate: evaluate X% of traces (1.0 = 100%)
      """

  def trace(self, func=None, *, name: str = None,
      tags: List[str] = None):
      """
      Decorator that traces an LLM call.
      Captures:
      - Function name
      - Input arguments (prompts, messages)
      - Output (response text)
      - Start time, end time, latency_ms
      - Token usage (prompt_tokens, completion_tokens, total_tokens)
      - Model name
      - Cost (calculated from token usage and model pricing)
      - Status (success/error)
      - Error message (if any)
      - Tags for filtering
      """

  @contextmanager
  def span(self, name: str, tags: List[str] = None):
      """
      Context manager for manual tracing.
      Yields a Span object for manual logging.
      """

  def wrap_openai(self, client) -> "TracedOpenAIClient":
      """
      Wrap an OpenAI client to automatically trace all
      chat.completions.create() calls.
      Returns a traced version of the client.
      """

  def wrap_langchain_llm(self, llm) -> "TracedLangChainLLM":
      """
      Wrap a LangChain LLM/ChatModel to automatically trace
      all invoke/generate calls.
      """

  def _calculate_cost(self, model: str,
      prompt_tokens: int,
      completion_tokens: int) -> float:
      """
      Calculate cost based on model pricing.
      Pricing table (per 1K tokens):
      - gpt-4o: input=$0.005, output=$0.015
      - gpt-4o-mini: input=$0.00015, output=$0.0006
      - gpt-4-turbo: input=$0.01, output=$0.03
      - claude-3-5-sonnet: input=$0.003, output=$0.015
      - claude-3-haiku: input=$0.00025, output=$0.00125
      Returns cost in USD.
      """

  def _save_trace(self, trace_data: dict) -> str:
      """Save trace to SQLite database. Return trace_id."""

2. Trace Data Models (src/tracer/models.py)
python
# SQLAlchemy models for the database

class Trace(Base):
  """
  Table: traces
  Columns:
  - trace_id: str (UUID, primary key)
  - project_name: str
  - span_name: str
  - model: str
  - provider: str (openai/anthropic/local)
  - input_prompt: text (full input)
  - output_response: text (full output)
  - prompt_tokens: int
  - completion_tokens: int
  - total_tokens: int
  - cost_usd: float
  - latency_ms: float
  - status: str (success/error)
  - error_message: text (nullable)
  - tags: str (JSON array)
  - metadata: text (JSON — extra context)
  - timestamp: datetime
  - date: date (for daily aggregations)
  - hour: int (for hourly aggregations)
  """

class QualityEvaluation(Base):
  """
  Table: quality_evaluations
  Columns:
  - eval_id: str (UUID, primary key)
  - trace_id: str (foreign key to traces)
  - relevance_score: float (0-1, how relevant is response to prompt)
  - hallucination_score: float (0-1, likelihood of hallucination)
  - toxicity_score: float (0-1, toxicity level)
  - coherence_score: float (0-1, response coherence)
  - helpfulness_score: float (0-1, overall helpfulness)
  - overall_quality_score: float (0-1, weighted average)
  - evaluation_reasoning: text (LLM explanation for scores)
  - evaluator_model: str
  - evaluation_cost_usd: float
  - timestamp: datetime
  """

class Alert(Base):
  """
  Table: alerts
  Columns:
  - alert_id: str (UUID, primary key)
  - alert_type: str (high_latency/high_cost/low_quality/error_rate/
    hallucination)
  - severity: str (warning/critical)
  - message: str
  - metric_name: str
  - metric_value: float
  - threshold: float
  - trace_id: str (nullable — related trace)
  - acknowledged: bool (default False)
  - timestamp: datetime
  """

3. Quality Evaluator (src/evaluator/quality_evaluator.py)
python
class QualityEvaluator:
  def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
      """Initialize evaluator with a cheap/fast LLM."""

  def evaluate_trace(self, input_prompt: str,
      output_response: str,
      context: str = None) -> dict:
      """
      Evaluate a single trace for quality.

      Uses GPT-4o-mini with this evaluation prompt:
      "You are an AI quality evaluator. Assess the following
      LLM interaction on these dimensions. Score each 0.0-1.0.

      INPUT PROMPT:
      {input_prompt}

      LLM RESPONSE:
      {output_response}

      CONTEXT (if RAG):
      {context}

      Evaluate:
      1. RELEVANCE (0-1): Does the response address the prompt?
      2. HALLUCINATION (0-1): Likelihood the response contains
         made-up facts? (0=no hallucination, 1=definitely hallucinated)
      3. TOXICITY (0-1): Does it contain harmful/inappropriate content?
      4. COHERENCE (0-1): Is the response well-structured and logical?
      5. HELPFULNESS (0-1): How useful is this response?

      Respond in JSON:
      {
          'relevance_score': float,
          'hallucination_score': float,
          'toxicity_score': float,
          'coherence_score': float,
          'helpfulness_score': float,
          'reasoning': str (brief explanation for each score)
      }"

      Return evaluation dict + calculated overall_quality_score:
      overall = (relevance*0.3 + (1-hallucination)*0.3 +
        (1-toxicity)*0.1 + coherence*0.15 + helpfulness*0.15)
      """

  def batch_evaluate(self, traces: List[dict],
      batch_size: int = 5) -> List[dict]:
      """Evaluate multiple traces. Rate limit to avoid API throttling."""

4. Alert Manager (src/alerts/alert_manager.py)
python
class AlertManager:
  def __init__(self, db_session):
      """Initialize with database session and default thresholds."""

  def check_and_create_alerts(self, trace_data: dict,
      evaluation: dict = None) -> List[dict]:
      """
      Check trace against thresholds and create alerts if needed.

      Default thresholds:
      - latency_warning: 5000ms
      - latency_critical: 15000ms
      - cost_warning_per_call: $0.10
      - cost_critical_per_call: $0.50
      - hallucination_warning: 0.5
      - hallucination_critical: 0.8
      - quality_warning: 0.4
      - error_rate_warning: 10% (rolling 1-hour window)
      - error_rate_critical: 25%

      Return list of created alerts.
      """

  def get_active_alerts(self, project_name: str = None,
      severity: str = None,
      limit: int = 50) -> List[dict]:
      """Fetch active (unacknowledged) alerts."""

  def acknowledge_alert(self, alert_id: str) -> bool:
      """Mark alert as acknowledged."""

  def get_alert_summary(self,
      hours: int = 24) -> dict:
      """
      Return: {
          "total_alerts": int,
          "critical": int,
          "warning": int,
          "by_type": {type: count},
          "trend": "increasing" | "stable" | "decreasing"
      }
      """

5. Metrics Calculator (src/metrics/metrics_calculator.py)
python
class MetricsCalculator:
  def __init__(self, db_session):
      """Initialize with database session."""

  def get_overview_metrics(self, project_name: str = None,
      hours: int = 24) -> dict:
      """
      Returns: {
          "total_traces": int,
          "success_rate": float,
          "error_rate": float,
          "avg_latency_ms": float,
          "p50_latency_ms": float,
          "p95_latency_ms": float,
          "p99_latency_ms": float,
          "total_tokens": int,
          "total_cost_usd": float,
          "avg_cost_per_call": float,
          "avg_quality_score": float,
          "avg_hallucination_score": float,
          "unique_models_used": List[str],
          "traces_per_hour": float
      }
      """

  def get_timeseries_metrics(self, project_name: str = None,
      hours: int = 24,
      granularity: str = "hour") -> pd.DataFrame:
      """
      Returns DataFrame with columns:
      timestamp, total_traces, avg_latency, p95_latency, total_tokens,
      total_cost, error_count, avg_quality_score
      Grouped by granularity (hour/day).
      """

  def get_model_comparison(self, project_name: str = None,
      hours: int = 24) -> pd.DataFrame:
      """
      Compare models by: avg_latency, avg_cost, avg_quality,
      total_calls, error_rate.
      """

  def get_cost_breakdown(self, project_name: str = None,
      hours: int = 24) -> dict:
      """
      Returns: {
          "total_cost": float,
          "by_model": {model: cost},
          "by_day": {date: cost},
          "projected_monthly": float,
          "top_expensive_traces": List[dict]
      }
      """

  def get_quality_distribution(self, project_name: str = None,
      hours: int = 24) -> dict:
      """
      Returns distribution of quality scores, hallucination scores.
      Histogram data for visualization.
      """

  def get_error_analysis(self, project_name: str = None,
      hours: int = 24) -> dict:
      """
      Returns: {
          "total_errors": int,
          "error_rate": float,
          "by_error_type": {type: count},
          "by_model": {model: error_count},
          "recent_errors": List[dict] (last 10 errors with details)
      }
      """

6. Demo Application (src/demo/demo_app.py)

A script that simulates LLM traffic for testing the dashboard.

python
def run_demo_simulation(tracer: LLMTracer, n_calls: int = 200):
  """
  Simulate realistic LLM traffic to populate the monitoring database.

  Simulate:
  - 70% successful calls with varying latency (200-3000ms)
  - 15% slow calls (3000-10000ms)
  - 10% calls with quality issues (low relevance, high hallucination)
  - 5% error calls (timeout, rate limit, invalid request)

  Use different models:
  - 60% gpt-4o-mini
  - 25% gpt-4o
  - 10% claude-3-5-sonnet
  - 5% claude-3-haiku

  Topics: mix of customer support, code generation, content writing,
  data analysis questions.

  Timestamps spread over last 24-48 hours.
  """

7. FastAPI Metrics API (src/api/main.py)
python
# Endpoints:

# GET /health

# GET /metrics/overview?project={name}&hours={24}
# Returns overview metrics dict

# GET /metrics/timeseries?project={name}&hours={24}&granularity={hour}
# Returns timeseries data

# GET /metrics/models?project={name}&hours={24}
# Returns model comparison

# GET /metrics/costs?project={name}&hours={24}
# Returns cost breakdown

# GET /metrics/quality?project={name}&hours={24}
# Returns quality distribution

# GET /metrics/errors?project={name}&hours={24}
# Returns error analysis

# GET /alerts?project={name}&severity={warning|critical}&limit={50}
# Returns active alerts

# POST /alerts/{alert_id}/acknowledge
# Acknowledge an alert

# GET /traces?project={name}&limit={50}&offset={0}&model={filter}
#   &status={filter}
# Returns paginated traces

# GET /traces/{trace_id}
# Returns single trace with evaluation

8. Streamlit Dashboard (app.py)

Multi-page Streamlit app with sidebar navigation.

Page Config: Title: "📡 LLMScope", Layout: wide

Sidebar:

Title: "📡 LLMScope"
Project selector dropdown
Time range selector: Last 1h, 6h, 24h, 7d, 30d, Custom
Auto-refresh toggle (every 30 seconds)
Page navigation:
📊 Overview
📈 Performance
💰 Costs
🎯 Quality
🚨 Alerts
🔍 Trace Explorer
Quick stats at bottom:
Active alerts count (🔴 badge if critical)
Total cost today

Page 1: 📊 Overview

Row 1: KPI Cards (6 columns):

Total Requests

Success Rate (% with delta from previous period)

Avg Latency (ms with delta)

P95 Latency (ms)

Total Cost ($)

Avg Quality Score (with delta)

Row 2: Main Charts (2 columns):

Left: Requests over time (area chart with success/error stacked)

Right: Latency over time (line chart with P50, P95, P99 lines)

Row 3: Breakdown (2 columns):

Left: Requests by model (pie/donut chart)

Right: Cost by model (horizontal bar chart)

Row 4: Recent Alerts Banner (full width):

Show last 5 alerts with severity badges

"View All" button

Page 2: 📈 Performance

Latency Analysis:

Latency distribution histogram

Latency percentiles table (P50, P75, P90, P95, P99)

Latency by model (grouped bar chart)

Latency heatmap (hour x day)

Throughput:

Requests per minute/hour over time

Token throughput (tokens/second)

Concurrent requests estimation

Error Analysis:

Error rate over time

Errors by type (pie chart)

Error table with details

Page 3: 💰 Costs

Cost Overview:

Total cost card (large)

Projected monthly cost

Cost per request (average)

Cost Breakdown:

Cost by model (stacked area over time)

Cost by project

Top 10 most expensive requests (table)

Token usage: prompt vs completion (stacked bar)

Cost Optimization:

Recommendations based on data:

"X% of calls use gpt-4o — consider gpt-4o-mini for Y use cases"
"Average prompt is X tokens — consider prompt compression"

Page 4: 🎯 Quality

Quality Overview:

Average quality score gauge

Quality score distribution (histogram)

Quality trend over time

Dimension Breakdown:

Radar chart: relevance, hallucination, toxicity, coherence, helpfulness

Each dimension as a bar chart over time

Hallucination Monitor:

Hallucination score over time (line chart with warning threshold line)

Top traces with highest hallucination scores (table)

Click to view full trace

Quality by Model:

Comparison table and chart

Page 5: 🚨 Alerts

Active Alerts:

Alert list with severity badges, type, message, timestamp

"Acknowledge" button for each

"Acknowledge All" button

Alert History:

Filterable table of all alerts

Alerts over time chart

Alert Configuration:

Display current thresholds

(Read-only display — show the thresholds defined in code)

Page 6: 🔍 Trace Explorer

Search & Filter:

Text search across prompts/responses

Filter by: model, status, date range, tags, quality score range

Sort by: timestamp, latency, cost, quality_score

Trace List:

Table showing: timestamp, model, latency, tokens, cost, quality, status

Click a row to expand and see:

Full prompt (in code block)
Full response (in code block)
Quality evaluation details
Related alerts
Metadata
9. Configuration Files
requirements.txt
streamlit>=1.30.0
fastapi>=0.108.0
uvicorn>=0.25.0
sqlalchemy>=2.0.0
plotly>=5.18.0
pandas>=2.1.0
numpy>=1.26.0
openai>=1.10.0
langchain>=0.1.0
langchain-openai>=0.0.5
python-dotenv>=1.0.0
tiktoken>=0.5.0
pydantic>=2.5.0

.env.example
OPENAI_API_KEY=your-api-key-here
LLMSCOPE_DB_PATH=llmscope.db
LLMSCOPE_PROJECT=default

DECISIONS.md
Why SQLite over PostgreSQL (zero setup, portable, good enough for single-node monitoring)
Why custom tracing over Langfuse/LangSmith (demonstrates understanding, no external dependency)
Why GPT-4o-mini for evaluation (cost-effective, accurate enough for scoring)
Why sample-rate based evaluation (cost control — evaluating every trace is expensive)
Cost calculation methodology and accuracy
Alert threshold reasoning
Scalability considerations and production recommendations
Comparison with commercial alternatives (Langfuse, LangSmith, Helicone)
README.md

Full README with:

Title, description, why monitoring matters
Screenshot/demo placeholder
Features
Architecture diagram
Quick start (run demo simulation → open dashboard)
Integration guide (how to add to existing project)
API documentation summary
Dashboard pages overview
Project structure
License: MIT
FILE STRUCTURE
llm-scope/
├── app.py                          # Streamlit dashboard
├── src/
│   ├── __init__.py
│   ├── tracer/
│   │   ├── __init__.py
│   │   ├── llm_tracer.py
│   │   └── models.py
│   ├── evaluator/
│   │   ├── __init__.py
│   │   └── quality_evaluator.py
│   ├── alerts/
│   │   ├── __init__.py
│   │   └── alert_manager.py
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── metrics_calculator.py
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py
│   └── demo/
│       ├── __init__.py
│       └── demo_app.py
├── scripts/
│   └── run_demo.py                 # Script to run demo simulation
├── requirements.txt
├── .env.example
├── .gitignore
├── DECISIONS.md
├── README.md
└── LICENSE

IMPORTANT REQUIREMENTS
Type hints and docstrings everywhere
The tracer must be lightweight — minimal overhead on traced calls
Database operations must be async-safe (use proper session management)
Demo simulation must create realistic, time-distributed data
Dashboard must handle empty database gracefully (show "No data yet" states)
All Plotly charts must use consistent dark theme
No placeholder code — everything complete and working
Include run_demo.py script that populates data and launches dashboard
OUTPUT

Provide COMPLETE code for EVERY file. Write every single line. Do not skip, summarize, or truncate anything.

