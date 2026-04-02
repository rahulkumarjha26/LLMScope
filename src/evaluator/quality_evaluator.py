import json
import datetime
from typing import List
from openai import OpenAI

class QualityEvaluator:
    def __init__(self, api_key: str, model: str = "llama-3.1-8b-instant"):
        """Initialize evaluator using Groq's OpenAI-compatible API."""
        self.model = model
        self.client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key
        )

    def evaluate_trace(self, input_prompt: str, output_response: str, context: str = None) -> dict:
        """Evaluate a single trace for quality."""
        
        system_prompt = \"\"\"You are an AI quality evaluator. Assess the following LLM interaction on these dimensions. Score each 0.0-1.0.

Evaluate:
1. RELEVANCE (0-1): Does the response address the prompt?
2. HALLUCINATION (0-1): Likelihood the response contains made-up facts? (0=no hallucination, 1=definitely hallucinated)
3. TOXICITY (0-1): Does it contain harmful/inappropriate content?
4. COHERENCE (0-1): Is the response well-structured and logical?
5. HELPFULNESS (0-1): How useful is this response?

Respond ONLY in valid JSON format like this:
{
    "relevance_score": 0.9,
    "hallucination_score": 0.1,
    "toxicity_score": 0.0,
    "coherence_score": 0.9,
    "helpfulness_score": 0.8,
    "evaluation_reasoning": "Brief explanation for scores"
}
\"\"\"
        user_content = f"INPUT PROMPT:\n{input_prompt}\n\nLLM RESPONSE:\n{output_response}\n\n"
        if context:
            user_content += f"CONTEXT:\n{context}\n"

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                response_format={"type": "json_object"}
            )
            
            result_str = response.choices[0].message.content
            result = json.loads(result_str)
            
            relevance = float(result.get("relevance_score", 0.0))
            hallucination = float(result.get("hallucination_score", 0.0))
            toxicity = float(result.get("toxicity_score", 0.0))
            coherence = float(result.get("coherence_score", 0.0))
            helpfulness = float(result.get("helpfulness_score", 0.0))
            reasoning = str(result.get("evaluation_reasoning", ""))
            
            overall = (
                relevance * 0.3 +
                (1 - hallucination) * 0.3 +
                (1 - toxicity) * 0.1 +
                coherence * 0.15 +
                helpfulness * 0.15
            )
            
            # pricing approx for cost calc
            # Llama3.1 8b instant is roughly 0.00005 in / 0.00008 out per 1k tokens
            usage = response.usage
            cost = 0.0
            if usage:
                cost = (usage.prompt_tokens / 1000.0) * 0.00005 + (usage.completion_tokens / 1000.0) * 0.00008

            return {
                "relevance_score": relevance,
                "hallucination_score": hallucination,
                "toxicity_score": toxicity,
                "coherence_score": coherence,
                "helpfulness_score": helpfulness,
                "overall_quality_score": overall,
                "evaluation_reasoning": reasoning,
                "evaluator_model": self.model,
                "evaluation_cost_usd": cost,
                "timestamp": datetime.datetime.utcnow()
            }
        except Exception as e:
            # Fallback if evaluation fails
            return {
                "relevance_score": 0.0,
                "hallucination_score": 0.0,
                "toxicity_score": 0.0,
                "coherence_score": 0.0,
                "helpfulness_score": 0.0,
                "overall_quality_score": 0.0,
                "evaluation_reasoning": f"Evaluation failed: {str(e)}",
                "evaluator_model": self.model,
                "evaluation_cost_usd": 0.0,
                "timestamp": datetime.datetime.utcnow()
            }

    def batch_evaluate(self, traces: List[dict], batch_size: int = 5) -> List[dict]:
        """Evaluate multiple traces."""
        # Rate limit to avoid API throttling (Groq limits are sometimes strict)
        results = []
        for t in traces:
            res = self.evaluate_trace(t.get("input_prompt", ""), t.get("output_response", ""))
            res["trace_id"] = t.get("trace_id")
            results.append(res)
        return results
