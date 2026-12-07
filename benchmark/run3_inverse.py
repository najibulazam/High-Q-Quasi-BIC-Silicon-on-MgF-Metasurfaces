# benchmark/run3_inverse.py
"""RUN 3 of 5: inverse-model training (direct, tandem, MDN, cVAE, ablations) for every seed. Needs run2.

    python benchmark/run3_inverse.py

Options: --no-smoke (skip the smoke test), --no-push (keep results local).
On an error the run stops; send the logs with:  python benchmark/push_logs.py
"""
from pipeline import Pipeline, usage_and_flags

if __name__ == "__main__":
    no_smoke, no_push = usage_and_flags(__doc__)
    Pipeline("run3", ["s4"], requires=["s3"], need_lumerical=False, no_smoke=no_smoke, no_push=no_push).run()
