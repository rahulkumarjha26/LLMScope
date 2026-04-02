# Architectural Decisions

### 1. Model Switching to Groq
The project originally outlined the usage of OpenAI APIs explicitly. Muting the `gpt-4o-mini` evaluation to `llama-3.1-8b-instant` through **Groq** enables much faster and dramatically cheaper evaluation loops, making `LLM-as-a-Judge` implementations significantly more viable in real-world scenarios due to reduced Latency & TCO.

### 2. SQLite Backend Architecture
We used **SQLite** because:
- **Zero Config**: It serves adequately as a locally-stored trace database.
- **Durability**: Using explicit `SessionLocal` factories combined with threading limits database lock concerns while giving high developer velocity. For a production deployment processing > 100 QPS, migrating to PostgreSQL with PgBouncer is heavily recommended.

### 3. Asynchronous Evaluations using standard Threading
Instead of relying on heavy worker processes like Celery or RQ, `LLMTracer` spawns basic python background `threading.Thread` instances. We don't want telemetry logic directly blocking or slowing down the execution payload of the user's synchronous function call. Background threads solve this nicely.

### 4. Direct UI-To-Database Queries using Pandas
Instead of forcing Streamlit to talk to FastAPI natively, Streamlit initiates `MetricsCalculator` passing direct SQL sessions allowing pandas to generate visual grouping and timeline data dramatically faster. The `FastAPI` instance remains purely for 3rd party extensibility. 

### 5. Evaluation Data Simulation
In `run_demo.py`, we natively inject mocked database rows rather than triggering 200 concurrent real queries to Groq/OpenAI. This prevents severe Rate Limit exceptions and API key expenditure on dummy data while allowing us to see realistic variance of LLM observability graphs.
