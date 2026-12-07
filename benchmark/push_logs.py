# benchmark/push_logs.py
"""After a run stopped with an error: commits and pushes benchmark/logs and benchmark/results for review.

    python benchmark/push_logs.py
"""
from pipeline import Pipeline

if __name__ == "__main__":
    p = Pipeline("push_logs", [])
    p.status["note"] = "logs sent for review after a stop"
    p.save_status("push-logs")
    p.out("[PUSH]   sending benchmark/logs and benchmark/results to GitHub")
    p.push(f"benchmark logs for review ({p.run_id})")
