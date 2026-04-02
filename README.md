# 📡 LLMScope

LLMScope is a production-quality monitoring and observability system for Large Language Model applications. 
It helps AI engineers track latency, cost, token usage, hallucination scores, and toxicity from any LLM application, seamlessly.

## 🚀 Features

- **Automatic Tracing**: Wraps LangChain and OpenAI python-sdk calls to automatically extract metrics.
- **Cost & Token Tracking**: Compute accurate pricing for various models including Groq-hosted open-source models.
- **LLM-as-a-Judge Evaluation**: Automatically evaluates AI outputs for relevance, helpfulness, and hallucinations using a lightweight model in the background.
- **Alerting**: Rule-based alerts for High Cost, Latency Spikes, and Low Quality.
- **Streamlit Dashboard**: A gorgeous, dark-themed dashboard to visualize tracing metrics.
- **FastAPI**: Endpoints for programmatic access to metrics and traces.

## ⚙️ Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Setup environment variables:**
   Copy `.env.example` to `.env` and fill in your API keys (like `GROQ_API_KEY`).
   
3. **Run Demo Simulation:**
   ```bash
   python scripts/run_demo.py
   ```
   This will synthesize realist traffic traces directly to your `llmscope.db`.
   
4. **Launch Dashboard:**
   ```bash
   streamlit run app.py
   ```

## 🛠 Integration Guide

To integrate into your own AI application, simply wrap your client initialization:

```python
from src.tracer.llm_tracer import LLMTracer
from openai import OpenAI

tracer = LLMTracer(db_path="llmscope.db", project_name="my_app")

# For OpenAI:
client = OpenAI(...)
traced_client = tracer.wrap_openai(client)

# Now just use traced_client as usual!
response = traced_client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

## 📂 Project Structure

- `src/tracer/`: Core instrumentation logic (wrapping calls, SQLAlchemy logic).
- `src/evaluator/`: Asynchronous LLM-as-a-Judge evaluation triggering.
- `src/alerts/`: Threat monitoring based on specific threshold violations.
- `src/metrics/`: Data aggregations heavily dependent on Pandas.
- `src/api/`: Reusable FastAPI structure offering JSON formatted insights.
- `src/demo/`: Tools to test out the Streamlit application using fake data.
- `app.py`: Streamlit Application.

## 📄 License
MIT License
