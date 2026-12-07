# benchmark/run1_data_classical.py
"""RUN 1 of 5: data snapshot + locked split, then the classical ML baselines (CPU).
Starts with the preflight check and a smoke test of the whole pipeline.

    python benchmark/run1_data_classical.py

Options: --no-smoke (skip the smoke test), --no-push (keep results local).
On an error the run stops; send the logs with:  python benchmark/push_logs.py
"""
from pipeline import Pipeline, usage_and_flags

if __name__ == "__main__":
    no_smoke, no_push = usage_and_flags(__doc__)
    Pipeline("run1", ["s1", "s2"], requires=[], need_lumerical=False, no_smoke=no_smoke, no_push=no_push).run()
