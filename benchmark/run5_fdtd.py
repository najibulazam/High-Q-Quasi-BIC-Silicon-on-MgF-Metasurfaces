# benchmark/run5_fdtd.py
"""RUN 5 of 5: Lumerical FDTD verification of the inverse designs, then the final report. Needs run4.
Run it only when run_sweep.py is not using Lumerical.

    python benchmark/run5_fdtd.py

Options: --no-smoke (skip the smoke test), --no-push (keep results local).
On an error the run stops; send the logs with:  python benchmark/push_logs.py
"""
from pipeline import Pipeline, usage_and_flags

if __name__ == "__main__":
    no_smoke, no_push = usage_and_flags(__doc__)
    Pipeline("run5", ["s8", "s7"], requires=["s5"], need_lumerical=True, no_smoke=no_smoke, no_push=no_push).run()
