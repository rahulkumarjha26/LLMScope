import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dotenv import load_dotenv

def main():
    load_dotenv()
    
    # Optional: override DB path for demo
    db_path = os.getenv("LLMSCOPE_DB_PATH", "llmscope.db")
    
    # Remove old DB for a fresh start if desired, but we will just append
    if not os.path.exists(db_path):
        print(f"Database {db_path} not found, initializing fresh.")
        
    from src.tracer.llm_tracer import LLMTracer
    from src.demo.demo_app import run_demo_simulation
    
    tracer = LLMTracer(db_path=db_path, project_name="demo_project", auto_evaluate=False)
    
    # Populate data
    run_demo_simulation(tracer, n_calls=250)
    
    print("Data populated. Use 'streamlit run app.py' to view the dashboard.")
    print("Use 'uvicorn src.api.main:app --reload' to start the API.")

if __name__ == "__main__":
    main()
