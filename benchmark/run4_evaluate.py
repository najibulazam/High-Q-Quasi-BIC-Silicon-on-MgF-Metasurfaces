# benchmark/run4_evaluate.py
"""RUN 4 of 5: test-set evaluation, data-efficiency study, report. Needs run3.

    python benchmark/run4_evaluate.py

Options: --no-smoke (skip the smoke test), --no-push (keep results local).
On an error the run stops; send the logs with:  python benchmark/push_logs.py
"""
from pipeline import Pipeline, usage_and_flags

if __name__ == "__main__":
    no_smoke, no_push = usage_and_flags(__doc__)
    Pipeline("run4", ["s5", "s6", "s7"], requires=["s4"], need_lumerical=False, no_smoke=no_smoke, no_push=no_push).run()
