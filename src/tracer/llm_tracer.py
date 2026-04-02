import os
import time
import json
import uuid
import datetime
import threading
from functools import wraps
from contextlib import contextmanager
from typing import List, Optional, Any, Callable

from sqlalchemy.orm import sessionmaker
from src.tracer.models import Trace, init_db

class Span:
    def __init__(self, tracer, span_name: str, tags: List[str] = None):
        self.tracer = tracer
        self.trace_id = str(uuid.uuid4())
        self.span_name = span_name
        self.tags = tags or []
        self.start_time = time.time()
        
        self.input_prompt = ""
        self.output_response = ""
        self.model = "unknown"
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.provider = "unknown"
        self.status = "success"
        self.error_message = None
        self.metadata = {}

    def log_input(self, prompt: str):
        self.input_prompt = prompt

    def log_output(self, response: str):
        self.output_response = response

    def set_tokens(self, prompt_tokens: int, completion_tokens: int):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens

    def set_model(self, model: str):
        self.model = model

    def set_provider(self, provider: str):
        self.provider = provider
        
    def add_metadata(self, key: str, value: Any):
        self.metadata[key] = value

    def finish(self, status: str = "success", error_message: str = None):
        end_time = time.time()
        latency_ms = (end_time - self.start_time) * 1000.0
        self.status = status
        self.error_message = error_message
        
        cost = self.tracer._calculate_cost(self.model, self.prompt_tokens, self.completion_tokens)
        
        timestamp_now = datetime.datetime.utcnow()
        trace_data = {
            "trace_id": self.trace_id,
            "project_name": self.tracer.project_name,
            "span_name": self.span_name,
            "model": self.model,
            "provider": self.provider,
            "input_prompt": self.input_prompt,
            "output_response": self.output_response,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": cost,
            "latency_ms": latency_ms,
            "status": self.status,
            "error_message": self.error_message,
            "tags": json.dumps(self.tags),
            "metadata_json": json.dumps(self.metadata),
            "timestamp": timestamp_now,
            "date": timestamp_now.date(),
            "hour": timestamp_now.hour
        }
        self.tracer._save_trace(trace_data)

class LLMTracer:
    def __init__(self, db_path: str = "llmscope.db", 
                 project_name: str = "default", 
                 auto_evaluate: bool = True, 
                 evaluation_sample_rate: float = 1.0):
        self.db_path = db_path
        self.project_name = project_name
        self.auto_evaluate = auto_evaluate
        self.evaluation_sample_rate = evaluation_sample_rate
        
        self.engine = init_db(db_path)
        self.Session = sessionmaker(bind=self.engine)

    def trace(self, func=None, *, name: str = None, tags: List[str] = None):
        if func is None:
            return lambda f: self.trace(f, name=name, tags=tags)
        
        span_name = name or func.__name__
        @wraps(func)
        def wrapper(*args, **kwargs):
            with self.span(span_name, tags) as span:
                try:
                    span.log_input(json.dumps({"args": args, "kwargs": kwargs}))
                    result = func(*args, **kwargs)
                    span.log_output(str(result))
                    return result
                except Exception as e:
                    span.finish(status="error", error_message=str(e))
                    raise
        return wrapper

    @contextmanager
    def span(self, name: str, tags: List[str] = None):
        span_obj = Span(self, name, tags)
        try:
            yield span_obj
            span_obj.finish()
        except Exception as e:
            span_obj.finish(status="error", error_message=str(e))
            raise

    def wrap_openai(self, client):
        original_create = client.chat.completions.create
        
        def wrapped_create(*args, **kwargs):
            span_name = "openai.chat.completions.create"
            model = kwargs.get("model", "unknown")
            messages = kwargs.get("messages", [])
            
            with self.span(span_name) as span:
                span.set_provider("openai")
                span.set_model(model)
                span.log_input(json.dumps(messages))
                try:
                    response = original_create(*args, **kwargs)
                    
                    if hasattr(response, 'choices') and len(response.choices) > 0:
                        span.log_output(response.choices[0].message.content or "")
                    
                    if hasattr(response, 'usage') and response.usage:
                        span.set_tokens(
                            prompt_tokens=response.usage.prompt_tokens,
                            completion_tokens=response.usage.completion_tokens
                        )
                    return response
                except Exception as e:
                    raise e
                    
        client.chat.completions.create = wrapped_create
        return client

    def wrap_langchain_llm(self, llm):
        if hasattr(llm, "invoke"):
            original_invoke = llm.invoke
            def wrapped_invoke(*args, **kwargs):
                span_name = f"langchain.{llm.__class__.__name__}.invoke"
                model_name = getattr(llm, "model_name", "unknown")
                with self.span(span_name) as span:
                    span.set_provider("langchain")
                    span.set_model(model_name)
                    if len(args) > 0:
                        span.log_input(str(args[0]))
                    response = original_invoke(*args, **kwargs)
                    span.log_output(str(response))
                    return response
            llm.invoke = wrapped_invoke
        return llm

    def _calculate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        pricing = {
            "gpt-4o": {"in": 0.005, "out": 0.015},
            "gpt-4o-mini": {"in": 0.00015, "out": 0.0006},
            "gpt-4-turbo": {"in": 0.01, "out": 0.03},
            "claude-3-5-sonnet": {"in": 0.003, "out": 0.015},
            "claude-3-haiku": {"in": 0.00025, "out": 0.00125},
            # Dummy logic for groq models
            "llama3-8b-8192": {"in": 0.00005, "out": 0.00008},
            "llama-3.1-8b-instant": {"in": 0.00005, "out": 0.00008},
            "llama-3.3-70b-versatile": {"in": 0.00059, "out": 0.00079},
            "mixtral-8x7b-32768": {"in": 0.00024, "out": 0.00024}
        }
        
        rates = pricing.get(model, {"in": 0.0, "out": 0.0})
        cost = (prompt_tokens / 1000.0) * rates["in"] + (completion_tokens / 1000.0) * rates["out"]
        return cost

    def _save_trace(self, trace_data: dict) -> str:
        with self.Session() as session:
            trace = Trace(**trace_data)
            session.add(trace)
            session.commit()
            
        if self.auto_evaluate:
            import random
            if random.random() <= self.evaluation_sample_rate:
                self._trigger_background_evaluation(trace_data)
                
        return trace_data["trace_id"]
        
    def _trigger_background_evaluation(self, trace_data: dict):
        if trace_data["status"] != "success":
            return
            
        def eval_task():
            try:
                from src.evaluator.quality_evaluator import QualityEvaluator
                from src.alerts.alert_manager import AlertManager
                import os
                
                api_key = os.getenv("GROQ_API_KEY", "")
                if not api_key:
                    return
                    
                evaluator = QualityEvaluator(api_key=api_key)
                eval_result = evaluator.evaluate_trace(
                    input_prompt=trace_data["input_prompt"],
                    output_response=trace_data["output_response"]
                )
                
                eval_result["trace_id"] = trace_data["trace_id"]
                eval_id = str(uuid.uuid4())
                eval_result["eval_id"] = eval_id
                
                with self.Session() as session:
                    from src.tracer.models import QualityEvaluation
                    eval_record = QualityEvaluation(**eval_result)
                    session.add(eval_record)
                    session.commit()
                    
                    # We also want to check alerts, so we do it here synchronously internally
                    am = AlertManager(session)
                    am.check_and_create_alerts(trace_data, eval_result)
                    
            except Exception as e:
                # Silently fail background evals or log them
                pass
                
        t = threading.Thread(target=eval_task)
        t.start()
