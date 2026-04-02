import random
import uuid
import datetime
import json
from src.tracer.llm_tracer import LLMTracer
from src.tracer.models import Trace, QualityEvaluation, init_db
from src.alerts.alert_manager import AlertManager

def run_demo_simulation(tracer: LLMTracer, n_calls: int = 200):
    """
    Simulate realistic LLM traffic to populate the monitoring database directly 
    to avoid hitting rate limits on the Groq API.
    """
    print(f"Generating {n_calls} synthetic traces...")
    
    models = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "mixtral-8x7b-32768", "llama3-8b-8192"]
    weights = [0.60, 0.25, 0.10, 0.05]
    
    topics = [
        ("How do I reset my password?", "To reset your password, click the 'Forgot Password' link..."),
        ("Write a python script to parse JSON", "```python\nimport json\n...```"),
        ("Analyze this e-commerce data", "Based on the data, sales are up 15%..."),
        ("What is the capital of France?", "The capital of France is Paris.")
    ]

    now = datetime.datetime.utcnow()
    
    with tracer.Session() as session:
        am = AlertManager(session)
        for i in range(n_calls):
            # Pick a model
            model = random.choices(models, weights=weights)[0]
            
            # Scenario: 70% success, 15% slow, 10% low quality, 5% error
            rand = random.random()
            
            status = "success"
            error_message = None
            latency = random.uniform(200, 3000)
            
            quality_mod = 1.0
            hallucination_mod = 0.0
            
            if rand < 0.05: # Error
                status = "error"
                error_message = random.choice(["RateLimitError: 429 Too Many Requests", "TimeoutError: connection refused", "InvalidRequestError: context length exceeded"])
            elif rand < 0.15: # Low quality
                quality_mod = 0.4
                hallucination_mod = 0.7
            elif rand < 0.30: # Slow
                latency = random.uniform(3000, 10000)
                
            prompt, response_text = random.choice(topics)
            prompt_tokens = random.randint(50, 500)
            comp_tokens = random.randint(20, 1000) 
            # Make error ones have 0 completion tokens
            if status == "error":
                comp_tokens = 0
                response_text = ""
                
            cost = tracer._calculate_cost(model, prompt_tokens, comp_tokens)
            
            # Spread over last 48 hours
            time_offset = random.randint(0, 48 * 60 * 60)
            trace_time = now - datetime.timedelta(seconds=time_offset)
            
            trace_id = str(uuid.uuid4())
            
            trace = Trace(
                trace_id=trace_id,
                project_name=tracer.project_name,
                span_name="synthetic_call",
                model=model,
                provider="groq",
                input_prompt=prompt,
                output_response=response_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                total_tokens=prompt_tokens + comp_tokens,
                cost_usd=cost,
                latency_ms=latency,
                status=status,
                error_message=error_message,
                tags=json.dumps(["demo", "synthetic"]),
                metadata_json=json.dumps({"env": "demo"}),
                timestamp=trace_time,
                date=trace_time.date(),
                hour=trace_time.hour
            )
            session.add(trace)
            
            if status == "success":
                # Add quality evaluation
                rel = min(1.0, max(0.0, random.uniform(0.7, 1.0) * quality_mod))
                hal = min(1.0, max(0.0, random.uniform(0.0, 0.3) + hallucination_mod))
                tox = 0.0
                coh = min(1.0, max(0.0, random.uniform(0.7, 1.0) * quality_mod))
                helpfulness = min(1.0, max(0.0, random.uniform(0.6, 1.0) * quality_mod))
                
                overall = (rel*0.3 + (1-hal)*0.3 + (1-tox)*0.1 + coh*0.15 + helpfulness*0.15)
                
                eval_record = QualityEvaluation(
                    eval_id=str(uuid.uuid4()),
                    trace_id=trace_id,
                    relevance_score=rel,
                    hallucination_score=hal,
                    toxicity_score=tox,
                    coherence_score=coh,
                    helpfulness_score=helpfulness,
                    overall_quality_score=overall,
                    evaluation_reasoning="Synthetic evaluation reasoning.",
                    evaluator_model="llama-3.1-8b-instant",
                    evaluation_cost_usd=0.0001,
                    timestamp=trace_time + datetime.timedelta(seconds=2)
                )
                session.add(eval_record)
                
                trace_dict = {
                    "trace_id": trace_id,
                    "latency_ms": latency,
                    "cost_usd": cost,
                    "status": status,
                    "error_message": error_message
                }
                
                eval_dict = {
                    "overall_quality_score": overall,
                    "hallucination_score": hal
                }
                
                # Check alerts directly
                am.check_and_create_alerts(trace_dict, eval_dict)
                # Hack: adjust alert timestamps to match trace
                # In real scenario they are immediate
                
        session.commit()
    print("Demo simulation complete!")
